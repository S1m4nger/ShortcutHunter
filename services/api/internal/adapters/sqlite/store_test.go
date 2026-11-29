package sqlite

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	"shortcuthunter/api/internal/audits"
	"shortcuthunter/api/internal/domain/audit"
)

func TestOpenRecoversPendingAuditsAndPreservesReports(t *testing.T) {
	dir := t.TempDir()
	ctx := context.Background()
	report := json.RawMessage(`{"checks":{}}`)

	store, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })

	if err := store.Create(ctx, "queued"); err != nil {
		t.Fatal(err)
	}
	if _, err := store.db.Exec("INSERT INTO audits (id, status, progress) VALUES ('running', 'running', 20)"); err != nil {
		t.Fatal(err)
	}
	if _, err := store.db.Exec("INSERT INTO audits (id, status, progress, results) VALUES ('done', 'completed', 100, ?)", string(report)); err != nil {
		t.Fatal(err)
	}
	if err := store.Close(); err != nil {
		t.Fatal(err)
	}

	reopened, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}

	t.Cleanup(func() { _ = reopened.Close() })

	for _, id := range []string{"queued", "running"} {
		result, err := reopened.Find(ctx, id)
		if err != nil {
			t.Fatal(err)
		}
		var problem audit.Problem
		if err := json.Unmarshal(result.Error, &problem); err != nil {
			t.Fatal(err)
		}
		if result.Status != "failed" || result.Progress != 100 || result.Results != nil || problem.Code != "interrupted" {
			t.Errorf("audit %s after restart = %+v, problem = %+v", id, result, problem)
		}
	}

	result, err := reopened.Find(ctx, "done")
	if err != nil {
		t.Fatal(err)
	}
	if result.Status != "completed" || result.Progress != 100 || string(result.Results) != string(report) || result.Error != nil {
		t.Errorf("completed audit after restart = %+v", result)
	}
	if _, err := reopened.Find(ctx, "missing"); !errors.Is(err, audits.ErrNotFound) {
		t.Errorf("find missing audit returned %v", err)
	}
}
