package main

import (
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	_ "modernc.org/sqlite"
)

type api struct {
	db           *sql.DB
	client       *http.Client
	auditorURL   string
	demoDir      string
	dataDir      string
	maxUpload    int64
	auditTimeout time.Duration
	jobs         chan auditJob
	runContext   context.Context
	worker       sync.WaitGroup
}

type apiError struct {
	Code      string `json:"code"`
	Message   string `json:"message"`
	RequestID string `json:"request_id,omitempty"`
}

type requestIDKey struct{}

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	auditorURL, err := url.Parse(environment("AUDITOR_URL", "http://localhost:8000"))
	if err != nil || (auditorURL.Scheme != "http" && auditorURL.Scheme != "https") || auditorURL.Host == "" {
		return errors.New("AUDITOR_URL must be an HTTP or HTTPS URL")
	}
	port, err := integerEnv("API_PORT", 8080, 1, 65535)
	if err != nil {
		return err
	}
	maxUpload, err := integerEnv("MAX_UPLOAD_MB", 10, 1, 10)
	if err != nil {
		return err
	}
	auditTimeout, err := integerEnv("AUDIT_TIMEOUT_SECONDS", 120, 1, 600)
	if err != nil {
		return err
	}

	dataDir := environment("DATA_DIR", "./storage")
	if err := os.MkdirAll(filepath.Join(dataDir, "uploads"), 0700); err != nil {
		return err
	}
	db, err := openDB(dataDir)
	if err != nil {
		return err
	}
	defer db.Close()

	serverAPI := &api{
		db: db,
		client: &http.Client{CheckRedirect: func(_ *http.Request, _ []*http.Request) error {
			return http.ErrUseLastResponse
		}},
		auditorURL: strings.TrimRight(auditorURL.String(), "/"),
		demoDir:    environment("DEMO_DIR", "./demo"), dataDir: dataDir, maxUpload: int64(maxUpload) * 1024 * 1024,
		auditTimeout: time.Duration(auditTimeout) * time.Second,
		jobs:         make(chan auditJob, 4), runContext: ctx,
	}
	serverAPI.worker.Add(1)
	go serverAPI.work()
	defer func() {
		stop()
		serverAPI.worker.Wait()
	}()

	server := &http.Server{
		Addr:              fmt.Sprintf("%s:%d", environment("API_BIND", "127.0.0.1"), port),
		Handler:           serverAPI.routes(),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       30 * time.Second,
		WriteTimeout:      45 * time.Second,
		IdleTimeout:       60 * time.Second,
	}
	serverErrors := make(chan error, 1)
	go func() { serverErrors <- server.ListenAndServe() }()
	log.Printf("API listening on %s", server.Addr)

	select {
	case <-ctx.Done():
		shutdownContext, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		return server.Shutdown(shutdownContext)
	case err := <-serverErrors:
		return err
	}
}

func openDB(dataDir string) (*sql.DB, error) {
	path := filepath.Join(dataDir, "audit.sqlite")
	file, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return nil, err
	}
	if err := file.Close(); err != nil {
		return nil, err
	}
	db, err := sql.Open("sqlite", path)
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(1)
	if _, err := db.Exec(`
		CREATE TABLE IF NOT EXISTS audits (
			id TEXT PRIMARY KEY,
			status TEXT NOT NULL,
			progress INTEGER NOT NULL,
			results TEXT,
			error TEXT
		);
	`); err != nil {
		db.Close()
		return nil, err
	}
	if _, err := db.Exec(`
		UPDATE audits SET status = 'failed', progress = 100, error = ?
		WHERE status IN ('queued', 'running')
	`, `{"code":"interrupted","message":"The API restarted before this audit finished. Please run it again."}`); err != nil {
		db.Close()
		return nil, err
	}
	return db, nil
}

func (s *api) routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", s.health)
	mux.HandleFunc("GET /api/v1/health", s.health)
	mux.HandleFunc("POST /api/v1/datasets", s.uploadDataset)
	mux.HandleFunc("POST /api/v1/models", s.uploadModel)
	mux.HandleFunc("GET /api/v1/demo-scenarios", s.demoScenarios)
	mux.HandleFunc("POST /api/v1/audits", s.startAudit)
	mux.HandleFunc("GET /api/v1/audits/{id}", s.getAudit)
	mux.HandleFunc("GET /api/v1/audits/{id}/report", s.getReport)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		id := newID()
		r = r.WithContext(context.WithValue(r.Context(), requestIDKey{}, id))
		w.Header().Set("X-Request-ID", id)
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Cache-Control", "no-store")
		if !isLoopbackHost(r.Host) {
			writeError(w, r, http.StatusForbidden, "invalid_host", "Open the local application on localhost.")
			return
		}
		if origin := r.Header.Get("Origin"); r.Method == http.MethodPost && origin != "" {
			source, err := url.Parse(origin)
			if err != nil || (source.Scheme != "http" && source.Scheme != "https") || !strings.EqualFold(source.Host, r.Host) {
				writeError(w, r, http.StatusForbidden, "invalid_origin", "Use the application page to submit audit inputs.")
				return
			}
		}
		mux.ServeHTTP(w, r)
	})
}

func isLoopbackHost(host string) bool {
	if name, _, err := net.SplitHostPort(host); err == nil {
		host = name
	}
	if strings.EqualFold(strings.TrimSuffix(host, "."), "localhost") {
		return true
	}
	return net.ParseIP(strings.Trim(host, "[]")).IsLoopback()
}

func (s *api) health(w http.ResponseWriter, r *http.Request) {
	if err := s.db.PingContext(r.Context()); err != nil {
		writeError(w, r, http.StatusServiceUnavailable, "storage_unavailable", "The audit database is unavailable.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func environment(name, defaultValue string) string {
	if value := os.Getenv(name); value != "" {
		return value
	}
	return defaultValue
}

func integerEnv(name string, defaultValue, minValue, maxValue int) (int, error) {
	value, err := strconv.Atoi(environment(name, strconv.Itoa(defaultValue)))
	if err != nil || value < minValue || value > maxValue {
		return 0, fmt.Errorf("%s must be an integer from %d to %d", name, minValue, maxValue)
	}
	return value, nil
}

func newID() string {
	var bytes [16]byte
	if _, err := rand.Read(bytes[:]); err != nil {
		panic(err)
	}
	return hex.EncodeToString(bytes[:])
}

func validID(id string) bool {
	if len(id) != 32 {
		return false
	}
	_, err := hex.DecodeString(id)
	return err == nil
}

func requestID(r *http.Request) string {
	id, _ := r.Context().Value(requestIDKey{}).(string)
	return id
}

func writeJSON(w http.ResponseWriter, status int, body any) {
	encoded, err := json.Marshal(body)
	if err != nil {
		log.Printf("encode response: %v", err)
		http.Error(w, "Could not encode response.", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(append(encoded, '\n'))
}

func writeError(w http.ResponseWriter, r *http.Request, status int, code, message string) {
	writeJSON(w, status, map[string]apiError{"error": {Code: code, Message: message, RequestID: requestID(r)}})
}

func (s *api) storageError(w http.ResponseWriter, r *http.Request, err error) {
	log.Printf("request %s: storage operation failed: %v", requestID(r), err)
	writeError(w, r, http.StatusInternalServerError, "storage_error", "Could not access local storage.")
}
