package audit

import "encoding/json"

type Status string

const (
	Queued    Status = "queued"
	Running   Status = "running"
	Completed Status = "completed"
	Failed    Status = "failed"
	TimedOut  Status = "timed_out"
)

type Result struct {
	ID       string          `json:"audit_id"`
	Status   Status          `json:"status"`
	Progress int             `json:"progress"`
	Results  json.RawMessage `json:"results,omitempty"`
	Error    json.RawMessage `json:"error,omitempty"`
}

type Problem struct {
	Code      string `json:"code"`
	Message   string `json:"message"`
	RequestID string `json:"request_id,omitempty"`
}
