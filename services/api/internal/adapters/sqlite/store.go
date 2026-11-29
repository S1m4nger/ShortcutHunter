package sqlite

import (
	"context"
	"database/sql"
	"errors"
	"os"
	"path/filepath"

	_ "modernc.org/sqlite"

	"shortcuthunter/api/internal/audits"
	"shortcuthunter/api/internal/domain/audit"
)

type Store struct {
	db *sql.DB
}

func Open(dataDir string) (*Store, error) {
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
	return &Store{db: db}, nil
}

func (s *Store) Close() error {
	return s.db.Close()
}

func (s *Store) Ping(ctx context.Context) error {
	return s.db.PingContext(ctx)
}

func (s *Store) Create(ctx context.Context, id string) error {
	_, err := s.db.ExecContext(ctx, "INSERT INTO audits (id, status, progress) VALUES (?, 'queued', 0)", id)
	return err
}

func (s *Store) Delete(id string) error {
	_, err := s.db.Exec("DELETE FROM audits WHERE id = ?", id)
	return err
}

func (s *Store) Save(result audit.Result) error {
	var results, problem any
	if result.Results != nil {
		results = string(result.Results)
	}
	if result.Error != nil {
		problem = string(result.Error)
	}
	_, err := s.db.Exec(
		"UPDATE audits SET status = ?, progress = ?, results = ?, error = ? WHERE id = ?",
		result.Status, result.Progress, results, problem, result.ID,
	)
	return err
}

func (s *Store) Find(ctx context.Context, id string) (audit.Result, error) {
	result := audit.Result{ID: id}
	var results, failure []byte
	err := s.db.QueryRowContext(ctx, "SELECT status, progress, results, error FROM audits WHERE id = ?", id).
		Scan(&result.Status, &result.Progress, &results, &failure)
	if errors.Is(err, sql.ErrNoRows) {
		return result, audits.ErrNotFound
	}
	if err != nil {
		return result, err
	}
	result.Results = results
	result.Error = failure
	return result, nil
}
