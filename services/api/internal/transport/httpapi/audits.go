package httpapi

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"os"
	"path/filepath"

	"shortcuthunter/api/internal/audits"
	"shortcuthunter/api/internal/domain/audit"
)

type auditInput struct {
	ScenarioID          string `json:"scenario_id,omitempty"`
	ModelID             string `json:"model_id,omitempty"`
	EvaluationDatasetID string `json:"evaluation_dataset_id,omitempty"`
	ShiftedDatasetID    string `json:"shifted_dataset_id,omitempty"`
	audit.Config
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
	r.Body = http.MaxBytesReader(w, r.Body, audits.MaxConfigBytes)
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

	job := audits.Job{ID: newID(), RequestID: requestID(r)}
	config := input.Config
	if input.ScenarioID != "" {
		if input.ModelID != "" || input.EvaluationDatasetID != "" || input.ShiftedDatasetID != "" || input.Target != "" || input.LabelOutput != "" || len(input.FeatureColumns) > 0 || len(input.GroupColumns) > 0 || len(input.UnavailableAtPrediction) > 0 || input.EvaluationProvenance != "" || input.Seed != nil {
			writeError(w, r, http.StatusUnprocessableEntity, "invalid_demo_request", "Send only scenario_id to start a bundled demo.")
			return
		}
		var err error
		config, err = s.loadDemo(&job, input.ScenarioID)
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
		job.Model = s.assetPath(input.ModelID, ".onnx")
		job.Evaluation = s.assetPath(input.EvaluationDatasetID, ".csv")
		if input.ShiftedDatasetID != "" {
			job.Shifted = s.assetPath(input.ShiftedDatasetID, ".csv")
		}
		if !regularFiles(job.Model, job.Evaluation, job.Shifted) {
			writeError(w, r, http.StatusNotFound, "asset_not_found", "The selected model or dataset is unavailable.")
			return
		}
	}
	result, err := s.audits.Submit(r.Context(), job, config)
	switch {
	case err == nil:
		writeJSON(w, http.StatusAccepted, result)
	case errors.Is(err, audits.ErrQueueFull):
		w.Header().Set("Retry-After", "2")
		writeError(w, r, http.StatusServiceUnavailable, "queue_full", "The audit queue is full. Please try again in a moment.")
	case errors.Is(err, audits.ErrConfigTooLarge):
		writeError(w, r, http.StatusRequestEntityTooLarge, "request_too_large", "The audit configuration is too large.")
	default:
		var invalid *audits.InvalidConfig
		if errors.As(err, &invalid) {
			writeError(w, r, http.StatusUnprocessableEntity, "invalid_audit_config", invalid.Error())
		} else {
			s.storageError(w, r, err)
		}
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

func (s *api) loadDemo(job *audits.Job, id string) (audit.Config, error) {
	for _, scenario := range demoCatalog {
		if scenario.ID != id {
			continue
		}
		path := filepath.Join(s.demoDir, scenario.folder)
		job.Model = filepath.Join(path, "model.onnx")
		job.Evaluation = filepath.Join(path, "evaluation.csv")
		job.Shifted = filepath.Join(path, "shifted.csv")
		configPath := filepath.Join(path, "config.json")
		if !regularFiles(job.Model, job.Evaluation, job.Shifted, configPath) {
			return audit.Config{}, os.ErrNotExist
		}
		file, err := os.Open(configPath)
		if err != nil {
			return audit.Config{}, err
		}
		defer file.Close()
		var config auditInput
		if err := decodeInput(io.LimitReader(file, audits.MaxConfigBytes), &config); err != nil {
			return audit.Config{}, fmt.Errorf("read demo configuration: %w", err)
		}
		return config.Config, nil
	}
	return audit.Config{}, os.ErrNotExist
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
	if result.Status != audit.Completed {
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

func (s *api) readAudit(w http.ResponseWriter, r *http.Request) (audit.Result, bool) {
	id := r.PathValue("id")
	result := audit.Result{ID: id}
	if !validID(id) {
		writeError(w, r, http.StatusNotFound, "audit_not_found", "The audit could not be found.")
		return result, false
	}
	result, err := s.store.Find(r.Context(), id)
	if errors.Is(err, audits.ErrNotFound) {
		writeError(w, r, http.StatusNotFound, "audit_not_found", "The audit could not be found.")
		return result, false
	}
	if err != nil {
		s.storageError(w, r, err)
		return result, false
	}
	return result, true
}
