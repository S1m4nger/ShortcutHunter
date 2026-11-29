package httpapi

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"strings"

	"shortcuthunter/api/internal/audits"
	"shortcuthunter/api/internal/domain/audit"
)

type AuditReader interface {
	Ping(context.Context) error
	Find(context.Context, string) (audit.Result, error)
}

type ModelInspector interface {
	Inspect(context.Context, io.Reader, string) (audits.ModelSignature, int, *audit.Problem)
}

type Settings struct {
	DemoDir   string
	DataDir   string
	MaxUpload int64
}

type api struct {
	store     AuditReader
	audits    *audits.Service
	inspector ModelInspector
	demoDir   string
	dataDir   string
	maxUpload int64
}

type requestIDKey struct{}

func New(store AuditReader, service *audits.Service, inspector ModelInspector, settings Settings) http.Handler {
	handler := &api{
		store: store, audits: service, inspector: inspector,
		demoDir: settings.DemoDir, dataDir: settings.DataDir, maxUpload: settings.MaxUpload,
	}
	return handler.routes()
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
	if err := s.store.Ping(r.Context()); err != nil {
		writeError(w, r, http.StatusServiceUnavailable, "storage_unavailable", "The audit database is unavailable.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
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
	writeJSON(w, status, map[string]audit.Problem{"error": {Code: code, Message: message, RequestID: requestID(r)}})
}

func (s *api) storageError(w http.ResponseWriter, r *http.Request, err error) {
	log.Printf("request %s: storage operation failed: %v", requestID(r), err)
	writeError(w, r, http.StatusInternalServerError, "storage_error", "Could not access local storage.")
}
