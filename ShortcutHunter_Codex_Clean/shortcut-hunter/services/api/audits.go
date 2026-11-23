package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"mime"
	"mime/multipart"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

const maxAuditConfig = 16 * 1024

type auditInput struct {
	ScenarioID          string `json:"scenario_id,omitempty"`
	ModelID             string `json:"model_id,omitempty"`
	EvaluationDatasetID string `json:"evaluation_dataset_id,omitempty"`
	ShiftedDatasetID    string `json:"shifted_dataset_id,omitempty"`
	auditConfig
}

type auditConfig struct {
	Target                  string   `json:"target"`
	FeatureColumns          []string `json:"feature_columns"`
	LabelOutput             string   `json:"label_output"`
	GroupColumns            []string `json:"group_columns,omitempty"`
	UnavailableAtPrediction []string `json:"unavailable_at_prediction,omitempty"`
	EvaluationProvenance    string   `json:"evaluation_provenance,omitempty"`
	Seed                    *int64   `json:"seed,omitempty"`
}

type auditJob struct {
	id         string
	requestID  string
	model      string
	eval       string
	shifted    string
	config     auditConfig
	configJSON []byte
}

type auditResult struct {
	ID       string          `json:"audit_id"`
	Status   string          `json:"status"`
	Progress int             `json:"progress"`
	Results  json.RawMessage `json:"results,omitempty"`
	Error    json.RawMessage `json:"error,omitempty"`
}

type demoScenario struct {
	ID          string `json:"id"`
	Title       string `json:"title"`
	Description string `json:"description"`
	folder      string
}

var demoCatalog = []demoScenario{
	{
		ID: "returns", Title: "Retail returns",
		Description: "Audit a trained return predictor on reference and shifted cohorts.",
	},
	{
		ID: "control", Title: "Stable reference",
		Description: "Audit a control model against two evaluation cohorts drawn from similar conditions.",
		folder:      "control",
	},
}

func (s *api) demoScenarios(w http.ResponseWriter, r *http.Request) {
	available := make([]demoScenario, 0, len(demoCatalog))
	for _, scenario := range demoCatalog {
		path := filepath.Join(s.demoDir, scenario.folder)
		if regularFiles(filepath.Join(path, "config.json"), filepath.Join(path, "model.onnx"), filepath.Join(path, "evaluation.csv"), filepath.Join(path, "shifted.csv")) {
			available = append(available, scenario)
		}
	}
	writeJSON(w, http.StatusOK, available)
}

func (s *api) startAudit(w http.ResponseWriter, r *http.Request) {
	mediaType, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || mediaType != "application/json" {
		writeError(w, r, http.StatusUnsupportedMediaType, "unsupported_content_type", "Send an application/json request.")
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxAuditConfig)
	var input auditInput
	if err := decodeInput(r.Body, &input); err != nil {
		var sizeError *http.MaxBytesError
		if errors.As(err, &sizeError) {
			writeError(w, r, http.StatusRequestEntityTooLarge, "request_too_large", "The audit request is too large.")
		} else {
			writeError(w, r, http.StatusBadRequest, "invalid_request", "Send one JSON audit request with the documented fields.")
		}
		return
	}

	job := auditJob{id: newID(), requestID: requestID(r), config: input.auditConfig}
	if input.ScenarioID != "" {
		if input.ModelID != "" || input.EvaluationDatasetID != "" || input.ShiftedDatasetID != "" || input.Target != "" || input.LabelOutput != "" || len(input.FeatureColumns) > 0 || len(input.GroupColumns) > 0 || len(input.UnavailableAtPrediction) > 0 || input.EvaluationProvenance != "" || input.Seed != nil {
			writeError(w, r, http.StatusUnprocessableEntity, "invalid_demo_request", "Send only scenario_id to start a bundled demo.")
			return
		}
		var err error
		job, err = s.loadDemo(job, input.ScenarioID)
		if errors.Is(err, os.ErrNotExist) {
			writeError(w, r, http.StatusNotFound, "demo_not_found", "The requested demo is unavailable.")
			return
		}
		if err != nil {
			s.storageError(w, r, err)
			return
		}
	} else {
		if !validID(input.ModelID) || !validID(input.EvaluationDatasetID) || (input.ShiftedDatasetID != "" && !validID(input.ShiftedDatasetID)) {
			writeError(w, r, http.StatusUnprocessableEntity, "invalid_asset_id", "Select a valid model and evaluation dataset.")
			return
		}
		job.model = s.assetPath(input.ModelID, ".onnx")
		job.eval = s.assetPath(input.EvaluationDatasetID, ".csv")
		if input.ShiftedDatasetID != "" {
			job.shifted = s.assetPath(input.ShiftedDatasetID, ".csv")
		}
		if !regularFiles(job.model, job.eval, job.shifted) {
			writeError(w, r, http.StatusNotFound, "asset_not_found", "The selected model or dataset is unavailable.")
			return
		}
	}
	if err := validateAudit(&job.config); err != nil {
		writeError(w, r, http.StatusUnprocessableEntity, "invalid_audit_config", err.Error())
		return
	}
	job.configJSON, err = json.Marshal(job.config)
	if err != nil {
		s.storageError(w, r, err)
		return
	}
	if len(job.configJSON) > maxAuditConfig {
		writeError(w, r, http.StatusRequestEntityTooLarge, "request_too_large", "The audit configuration is too large.")
		return
	}
	if _, err := s.db.ExecContext(r.Context(), "INSERT INTO audits (id, status, progress) VALUES (?, 'queued', 0)", job.id); err != nil {
		s.storageError(w, r, err)
		return
	}
	select {
	case s.jobs <- job:
		writeJSON(w, http.StatusAccepted, auditResult{ID: job.id, Status: "queued", Progress: 0})
	default:
		if _, err := s.db.Exec("DELETE FROM audits WHERE id = ?", job.id); err != nil {
			log.Printf("request %s: clear unqueued job: %v", job.requestID, err)
		}
		w.Header().Set("Retry-After", "2")
		writeError(w, r, http.StatusServiceUnavailable, "queue_full", "The audit queue is full. Please try again in a moment.")
	}
}

func decodeInput(reader io.Reader, input *auditInput) error {
	decoder := json.NewDecoder(reader)
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(input); err != nil {
		return err
	}
	if err := decoder.Decode(new(any)); err != io.EOF {
		if err == nil {
			return errors.New("extra JSON value")
		}
		return err
	}
	return nil
}

func validateAudit(input *auditConfig) error {
	if strings.TrimSpace(input.Target) == "" || strings.TrimSpace(input.LabelOutput) == "" {
		return errors.New("Choose a target column and a model label output.")
	}
	if len(input.FeatureColumns) == 0 || len(input.FeatureColumns) > 64 || len(input.GroupColumns) > 8 {
		return errors.New("Select 1–64 ordered feature columns and up to eight group columns.")
	}
	if !uniqueNames(input.FeatureColumns) || !uniqueNames(input.GroupColumns) || !uniqueNames(input.UnavailableAtPrediction) {
		return errors.New("Each column selection must contain unique, nonempty names.")
	}
	if slices.Contains(input.FeatureColumns, input.Target) || slices.Contains(input.GroupColumns, input.Target) {
		return errors.New("The target cannot be used as a model input or a group column.")
	}
	for _, column := range input.UnavailableAtPrediction {
		if !slices.Contains(input.FeatureColumns, column) {
			return errors.New("Post-prediction columns must be part of the feature mapping.")
		}
	}
	switch input.EvaluationProvenance {
	case "":
		input.EvaluationProvenance = "unknown"
	case "held_out", "seen_in_training", "unknown":
	default:
		return errors.New("Choose a supported evaluation provenance.")
	}
	if input.Seed == nil {
		defaultSeed := int64(42)
		input.Seed = &defaultSeed
	}
	if *input.Seed < 0 || *input.Seed > 4294967295 {
		return errors.New("The seed must be between 0 and 4294967295.")
	}
	return nil
}

func uniqueNames(names []string) bool {
	seen := make(map[string]bool, len(names))
	for _, name := range names {
		if strings.TrimSpace(name) == "" || seen[name] {
			return false
		}
		seen[name] = true
	}
	return true
}

func regularFiles(paths ...string) bool {
	for _, path := range paths {
		if path == "" {
			continue
		}
		info, err := os.Stat(path)
		if err != nil || !info.Mode().IsRegular() {
			return false
		}
	}
	return true
}

func (s *api) loadDemo(job auditJob, id string) (auditJob, error) {
	for _, scenario := range demoCatalog {
		if scenario.ID != id {
			continue
		}
		path := filepath.Join(s.demoDir, scenario.folder)
		job.model = filepath.Join(path, "model.onnx")
		job.eval = filepath.Join(path, "evaluation.csv")
		job.shifted = filepath.Join(path, "shifted.csv")
		configPath := filepath.Join(path, "config.json")
		if !regularFiles(job.model, job.eval, job.shifted, configPath) {
			return auditJob{}, os.ErrNotExist
		}
		file, err := os.Open(configPath)
		if err != nil {
			return auditJob{}, err
		}
		defer file.Close()
		var config auditInput
		if err := decodeInput(io.LimitReader(file, maxAuditConfig), &config); err != nil {
			return auditJob{}, fmt.Errorf("read demo configuration: %w", err)
		}
		job.config = config.auditConfig
		return job, nil
	}
	return auditJob{}, os.ErrNotExist
}

func (s *api) work() {
	defer s.worker.Done()
	for {
		select {
		case <-s.runContext.Done():
			return
		case job := <-s.jobs:
			if s.runContext.Err() != nil {
				return
			}
			s.runAudit(job)
		}
	}
}

func (s *api) runAudit(job auditJob) {
	if err := s.updateAudit(job.id, "running", 20, nil, nil); err != nil {
		log.Printf("request %s: start audit: %v", job.requestID, err)
		return
	}
	ctx, cancel := context.WithTimeout(s.runContext, s.auditTimeout)
	defer cancel()
	results, problem, timedOut := s.audit(ctx, job)
	status := "completed"
	if problem != nil {
		problem.RequestID = job.requestID
		status = "failed"
		if timedOut {
			status = "timed_out"
		}
	}
	if err := s.updateAudit(job.id, status, 100, results, problem); err != nil {
		log.Printf("request %s: finish audit: %v", job.requestID, err)
	}
}

func (s *api) updateAudit(id, status string, progress int, results []byte, problem *apiError) error {
	var errorJSON any
	if problem != nil {
		raw, err := json.Marshal(problem)
		if err != nil {
			return err
		}
		errorJSON = string(raw)
	}
	var resultJSON any
	if results != nil {
		resultJSON = string(results)
	}
	_, err := s.db.Exec("UPDATE audits SET status = ?, progress = ?, results = ?, error = ? WHERE id = ?", status, progress, resultJSON, errorJSON, id)
	return err
}

func (s *api) audit(ctx context.Context, job auditJob) ([]byte, *apiError, bool) {
	reader, writer := io.Pipe()
	defer reader.Close()
	form := multipart.NewWriter(writer)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.auditorURL+"/audit", reader)
	if err != nil {
		return nil, &apiError{Code: "auditor_unavailable", Message: "Could not start audit."}, false
	}
	req.Header.Set("Content-Type", form.FormDataContentType())
	req.Header.Set("X-Request-ID", job.requestID)
	go func() {
		err := writeAuditForm(form, job)
		if err == nil {
			err = form.Close()
		}
		_ = writer.CloseWithError(err)
	}()

	response, err := s.client.Do(req)
	if err != nil {
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			return nil, &apiError{Code: "audit_timeout", Message: "The audit exceeded its time limit."}, true
		}
		if errors.Is(ctx.Err(), context.Canceled) {
			return nil, &apiError{Code: "interrupted", Message: "The API stopped before the audit finished. Please run it again."}, false
		}
		return nil, &apiError{Code: "auditor_unavailable", Message: "Could not send the audit to the auditor."}, false
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		status, problem := auditorProblem(response)
		return nil, &problem, status == http.StatusGatewayTimeout
	}
	const maxResult = 8 * 1024 * 1024
	results, err := io.ReadAll(io.LimitReader(response.Body, maxResult+1))
	if errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return nil, &apiError{Code: "audit_timeout", Message: "The audit exceeded its time limit."}, true
	}
	trimmed := strings.TrimSpace(string(results))
	if err != nil || len(results) > maxResult || !strings.HasPrefix(trimmed, "{") || !json.Valid(results) {
		return nil, &apiError{Code: "invalid_auditor_response", Message: "The auditor returned an invalid result."}, false
	}
	return results, nil, false
}

func writeAuditForm(form *multipart.Writer, job auditJob) error {
	if err := form.WriteField("config", string(job.configJSON)); err != nil {
		return err
	}
	for _, item := range []struct{ field, name, path string }{
		{"model", "model.onnx", job.model},
		{"evaluation", "evaluation.csv", job.eval},
		{"shifted", "shifted.csv", job.shifted},
	} {
		if item.path != "" {
			if err := writeAuditFile(form, item.field, item.name, item.path); err != nil {
				return err
			}
		}
	}
	return nil
}

func writeAuditFile(form *multipart.Writer, field, filename, path string) error {
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	defer file.Close()
	part, err := form.CreateFormFile(field, filename)
	if err != nil {
		return err
	}
	_, err = io.Copy(part, file)
	return err
}

func auditorProblem(response *http.Response) (int, apiError) {
	status := response.StatusCode
	switch status {
	case http.StatusBadRequest, http.StatusRequestEntityTooLarge, http.StatusUnsupportedMediaType, http.StatusUnprocessableEntity, http.StatusServiceUnavailable, http.StatusGatewayTimeout:
	default:
		status = http.StatusBadGateway
	}
	var payload struct {
		Error apiError `json:"error"`
	}
	if err := json.NewDecoder(io.LimitReader(response.Body, 16*1024)).Decode(&payload); err == nil && payload.Error.Code != "" && payload.Error.Message != "" {
		return status, payload.Error
	}
	return status, apiError{Code: "auditor_error", Message: "The auditor could not complete the request."}
}

func (s *api) getAudit(w http.ResponseWriter, r *http.Request) {
	result, ok := s.readAudit(w, r)
	if ok {
		writeJSON(w, http.StatusOK, result)
	}
}

func (s *api) getReport(w http.ResponseWriter, r *http.Request) {
	result, ok := s.readAudit(w, r)
	if !ok {
		return
	}
	if result.Status != "completed" {
		writeError(w, r, http.StatusConflict, "audit_incomplete", "A report is available after the audit completes.")
		return
	}
	w.Header().Set("Content-Disposition", fmt.Sprintf("attachment; filename=shortcuthunter-%s.json", result.ID))
	writeJSON(w, http.StatusOK, struct {
		SchemaVersion int             `json:"schema_version"`
		ID            string          `json:"audit_id"`
		Results       json.RawMessage `json:"results"`
	}{SchemaVersion: 1, ID: result.ID, Results: result.Results})
}

func (s *api) readAudit(w http.ResponseWriter, r *http.Request) (auditResult, bool) {
	id := r.PathValue("id")
	result := auditResult{ID: id}
	if !validID(id) {
		writeError(w, r, http.StatusNotFound, "audit_not_found", "The audit could not be found.")
		return result, false
	}
	var results, failure []byte
	err := s.db.QueryRowContext(r.Context(), "SELECT status, progress, results, error FROM audits WHERE id = ?", id).Scan(&result.Status, &result.Progress, &results, &failure)
	if errors.Is(err, sql.ErrNoRows) {
		writeError(w, r, http.StatusNotFound, "audit_not_found", "The audit could not be found.")
		return result, false
	}
	if err != nil {
		s.storageError(w, r, err)
		return result, false
	}
	result.Results = results
	result.Error = failure
	return result, true
}
