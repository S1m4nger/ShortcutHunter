package auditor

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"mime/multipart"
	"net/http"
	"os"
	"strings"

	"shortcuthunter/api/internal/audits"
	"shortcuthunter/api/internal/domain/audit"
)

type Client struct {
	baseURL string
	http    *http.Client
}

func New(baseURL string) *Client {
	return &Client{
		baseURL: strings.TrimRight(baseURL, "/"),
		http: &http.Client{
			CheckRedirect: func(_ *http.Request, _ []*http.Request) error {
				return http.ErrUseLastResponse
			},
		},
	}
}

func (c *Client) Inspect(ctx context.Context, model io.Reader, requestID string) (audits.ModelSignature, int, *audit.Problem) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/inspect", model)
	if err != nil {
		return audits.ModelSignature{}, http.StatusBadGateway, &audit.Problem{Code: "auditor_unavailable", Message: "Could not start model inspection."}
	}
	req.Header.Set("Content-Type", "application/octet-stream")
	req.Header.Set("X-Request-ID", requestID)
	response, err := c.http.Do(req)
	if err != nil {
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			return audits.ModelSignature{}, http.StatusGatewayTimeout, &audit.Problem{Code: "inspection_timeout", Message: "Model inspection timed out."}
		}
		return audits.ModelSignature{}, http.StatusBadGateway, &audit.Problem{Code: "auditor_unavailable", Message: "Could not reach the auditor."}
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		status, problem := auditorProblem(response)
		return audits.ModelSignature{}, status, &problem
	}
	var signature audits.ModelSignature
	if err := json.NewDecoder(io.LimitReader(response.Body, 1024*1024)).Decode(&signature); err != nil || len(signature.Inputs) == 0 || len(signature.Outputs) == 0 {
		return audits.ModelSignature{}, http.StatusBadGateway, &audit.Problem{Code: "invalid_auditor_response", Message: "The auditor returned an invalid model signature."}
	}
	return signature, http.StatusOK, nil
}

func (c *Client) Run(ctx context.Context, job audits.Job) ([]byte, *audit.Problem, bool) {
	reader, writer := io.Pipe()
	defer reader.Close()
	form := multipart.NewWriter(writer)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/audit", reader)
	if err != nil {
		return nil, &audit.Problem{Code: "auditor_unavailable", Message: "Could not start audit."}, false
	}
	req.Header.Set("Content-Type", form.FormDataContentType())
	req.Header.Set("X-Request-ID", job.RequestID)
	go func() {
		err := writeAuditForm(form, job)
		if err == nil {
			err = form.Close()
		}
		_ = writer.CloseWithError(err)
	}()

	response, err := c.http.Do(req)
	if err != nil {
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			return nil, &audit.Problem{Code: "audit_timeout", Message: "The audit exceeded its time limit."}, true
		}
		if errors.Is(ctx.Err(), context.Canceled) {
			return nil, &audit.Problem{Code: "interrupted", Message: "The API stopped before the audit finished. Please run it again."}, false
		}
		return nil, &audit.Problem{Code: "auditor_unavailable", Message: "Could not send the audit to the auditor."}, false
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		status, problem := auditorProblem(response)
		return nil, &problem, status == http.StatusGatewayTimeout
	}
	const maxResult = 8 * 1024 * 1024
	results, err := io.ReadAll(io.LimitReader(response.Body, maxResult+1))
	if errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return nil, &audit.Problem{Code: "audit_timeout", Message: "The audit exceeded its time limit."}, true
	}
	trimmed := strings.TrimSpace(string(results))
	if err != nil || len(results) > maxResult || !strings.HasPrefix(trimmed, "{") || !json.Valid(results) {
		return nil, &audit.Problem{Code: "invalid_auditor_response", Message: "The auditor returned an invalid result."}, false
	}
	return results, nil, false
}

func writeAuditForm(form *multipart.Writer, job audits.Job) error {
	if err := form.WriteField("config", string(job.ConfigJSON)); err != nil {
		return err
	}
	for _, item := range []struct{ field, name, path string }{
		{"model", "model.onnx", job.Model},
		{"evaluation", "evaluation.csv", job.Evaluation},
		{"shifted", "shifted.csv", job.Shifted},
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

func auditorProblem(response *http.Response) (int, audit.Problem) {
	status := response.StatusCode
	switch status {
	case http.StatusBadRequest, http.StatusRequestEntityTooLarge, http.StatusUnsupportedMediaType, http.StatusUnprocessableEntity, http.StatusServiceUnavailable, http.StatusGatewayTimeout:
	default:
		status = http.StatusBadGateway
	}
	var payload struct {
		Error audit.Problem `json:"error"`
	}
	if err := json.NewDecoder(io.LimitReader(response.Body, 16*1024)).Decode(&payload); err == nil && payload.Error.Code != "" && payload.Error.Message != "" {
		return status, payload.Error
	}
	return status, audit.Problem{Code: "auditor_error", Message: "The auditor could not complete the request."}
}
