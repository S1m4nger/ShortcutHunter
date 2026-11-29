package audits

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"time"

	"shortcuthunter/api/internal/domain/audit"
)

var (
	ErrNotFound       = errors.New("audit not found")
	ErrQueueFull      = errors.New("audit queue is full")
	ErrConfigTooLarge = errors.New("audit configuration is too large")
)

const MaxConfigBytes = 16 * 1024

type InvalidConfig struct {
	cause error
}

func (e *InvalidConfig) Error() string {
	return e.cause.Error()
}

type Job struct {
	ID         string
	RequestID  string
	Model      string
	Evaluation string
	Shifted    string
	ConfigJSON []byte
}

type Store interface {
	Create(context.Context, string) error
	Delete(string) error
	Save(audit.Result) error
}

type Runner interface {
	Run(context.Context, Job) ([]byte, *audit.Problem, bool)
}

type Service struct {
	store   Store
	runner  Runner
	timeout time.Duration
	queue   chan Job
}

func New(store Store, runner Runner, timeout time.Duration) *Service {
	return &Service{store: store, runner: runner, timeout: timeout, queue: make(chan Job, 4)}
}

func (s *Service) Submit(ctx context.Context, job Job, config audit.Config) (audit.Result, error) {
	if err := config.Validate(); err != nil {
		return audit.Result{}, &InvalidConfig{cause: err}
	}
	encoded, err := json.Marshal(config)
	if err != nil {
		return audit.Result{}, fmt.Errorf("encode audit configuration: %w", err)
	}
	if len(encoded) > MaxConfigBytes {
		return audit.Result{}, ErrConfigTooLarge
	}
	job.ConfigJSON = encoded
	if err := s.store.Create(ctx, job.ID); err != nil {
		return audit.Result{}, err
	}
	select {
	case s.queue <- job:
		return audit.Result{ID: job.ID, Status: audit.Queued}, nil
	default:
		if err := s.store.Delete(job.ID); err != nil {
			log.Printf("request %s: clear unqueued job: %v", job.RequestID, err)
		}
		return audit.Result{}, ErrQueueFull
	}
}

func (s *Service) Work(ctx context.Context) {
	for {
		select {
		case <-ctx.Done():
			return
		case job := <-s.queue:
			if ctx.Err() != nil {
				return
			}
			s.run(ctx, job)
		}
	}
}

func (s *Service) run(ctx context.Context, job Job) {
	if err := s.store.Save(audit.Result{ID: job.ID, Status: audit.Running, Progress: 20}); err != nil {
		log.Printf("request %s: start audit: %v", job.RequestID, err)
		return
	}
	ctx, cancel := context.WithTimeout(ctx, s.timeout)
	defer cancel()

	results, problem, timedOut := s.runner.Run(ctx, job)
	final := audit.Result{ID: job.ID, Status: audit.Completed, Progress: 100, Results: results}
	if problem != nil {
		problem.RequestID = job.RequestID
		final.Status = audit.Failed
		if timedOut {
			final.Status = audit.TimedOut
		}
		// Problem contains only strings, so marshaling it cannot fail.
		final.Error, _ = json.Marshal(problem)
	}
	if err := s.store.Save(final); err != nil {
		log.Printf("request %s: finish audit: %v", job.RequestID, err)
	}
}
