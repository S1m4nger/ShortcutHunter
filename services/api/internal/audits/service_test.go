package audits

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"testing"
	"time"

	"shortcuthunter/api/internal/domain/audit"
)

type recordingStore struct {
	created []string
	deleted []string
	saved   []audit.Result
}

func (s *recordingStore) Create(_ context.Context, id string) error {
	s.created = append(s.created, id)
	return nil
}

func (s *recordingStore) Delete(id string) error {
	s.deleted = append(s.deleted, id)
	return nil
}

func (s *recordingStore) Save(result audit.Result) error {
	s.saved = append(s.saved, result)
	return nil
}

type recordingRunner struct {
	job Job
}

func (r *recordingRunner) Run(_ context.Context, job Job) ([]byte, *audit.Problem, bool) {
	r.job = job
	return nil, &audit.Problem{Code: "audit_timeout", Message: "The audit exceeded its time limit."}, true
}

func TestSubmitValidatesAndRollsBackWhenQueueIsFull(t *testing.T) {
	ctx := context.Background()
	store := &recordingStore{}
	service := New(store, nil, time.Second)
	var invalid *InvalidConfig
	if _, err := service.Submit(ctx, Job{ID: "invalid"}, audit.Config{}); !errors.As(err, &invalid) {
		t.Fatalf("invalid configuration error = %v", err)
	}

	config := audit.Config{Target: "label", FeatureColumns: []string{"feature"}, LabelOutput: "prediction"}
	for _, id := range []string{"one", "two", "three", "four"} {
		result, err := service.Submit(ctx, Job{ID: id}, config)
		if err != nil || result.ID != id || result.Status != audit.Queued || result.Progress != 0 {
			t.Fatalf("submit %s result = %+v, error = %v", id, result, err)
		}
	}
	if _, err := service.Submit(ctx, Job{ID: "overflow"}, config); !errors.Is(err, ErrQueueFull) {
		t.Fatalf("queue overflow error = %v", err)
	}
	if !reflect.DeepEqual(store.created, []string{"one", "two", "three", "four", "overflow"}) ||
		!reflect.DeepEqual(store.deleted, []string{"overflow"}) {
		t.Fatalf("created = %v, deleted = %v", store.created, store.deleted)
	}
}

func TestRunPersistsTimedOutResultWithRequestID(t *testing.T) {
	store := &recordingStore{}
	runner := &recordingRunner{}
	service := New(store, runner, time.Second)
	config := audit.Config{Target: "label", FeatureColumns: []string{"feature"}, LabelOutput: "prediction"}
	if _, err := service.Submit(context.Background(), Job{ID: "audit", RequestID: "request"}, config); err != nil {
		t.Fatal(err)
	}
	service.run(context.Background(), <-service.queue)
	var passedConfig audit.Config
	if err := json.Unmarshal(runner.job.ConfigJSON, &passedConfig); err != nil {
		t.Fatal(err)
	}
	if passedConfig.Seed == nil || *passedConfig.Seed != 42 || passedConfig.EvaluationProvenance != "unknown" {
		t.Fatalf("configuration defaults = %+v", passedConfig)
	}
	if len(store.saved) != 2 || store.saved[0].Status != audit.Running || store.saved[0].Progress != 20 {
		t.Fatalf("saved results = %+v", store.saved)
	}
	result := store.saved[1]
	var problem audit.Problem
	if err := json.Unmarshal(result.Error, &problem); err != nil {
		t.Fatal(err)
	}
	if result.ID != "audit" || result.Status != audit.TimedOut || result.Progress != 100 ||
		problem.Code != "audit_timeout" || problem.RequestID != "request" {
		t.Fatalf("final result = %+v and problem = %+v", result, problem)
	}
}
