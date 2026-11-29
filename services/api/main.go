package main

import (
	"context"
	"errors"
	"fmt"
	"log"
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

	"shortcuthunter/api/internal/adapters/auditor"
	"shortcuthunter/api/internal/adapters/sqlite"
	"shortcuthunter/api/internal/audits"
	"shortcuthunter/api/internal/transport/httpapi"
)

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
	db, err := sqlite.Open(dataDir)
	if err != nil {
		return err
	}
	defer db.Close()

	auditorClient := auditor.New(strings.TrimRight(auditorURL.String(), "/"))
	auditService := audits.New(db, auditorClient, time.Duration(auditTimeout)*time.Second)
	var worker sync.WaitGroup
	worker.Add(1)
	go func() {
		defer worker.Done()
		auditService.Work(ctx)
	}()
	defer func() {
		stop()
		worker.Wait()
	}()

	handler := httpapi.New(db, auditService, auditorClient, httpapi.Settings{
		DemoDir:   environment("DEMO_DIR", "./demo"),
		DataDir:   dataDir,
		MaxUpload: int64(maxUpload) * 1024 * 1024,
	})

	server := &http.Server{
		Addr:              fmt.Sprintf("%s:%d", environment("API_BIND", "127.0.0.1"), port),
		Handler:           handler,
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
