package auditor

import (
	"context"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"shortcuthunter/api/internal/audits"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(request *http.Request) (*http.Response, error) {
	return f(request)
}

func TestRunSendsAuditInput(t *testing.T) {
	path := filepath.Join(t.TempDir(), "input")
	if err := os.WriteFile(path, []byte("fixture"), 0600); err != nil {
		t.Fatal(err)
	}
	job := audits.Job{
		RequestID: "request-123",
		Model:     path, Evaluation: path,
		ConfigJSON: []byte(`{"target":"returned"}`),
	}
	client := New("http://auditor.test/")
	client.http.Transport = roundTripFunc(func(request *http.Request) (*http.Response, error) {
		defer request.Body.Close()
		if request.Method != http.MethodPost || request.URL.String() != "http://auditor.test/audit" || request.Header.Get("X-Request-ID") != job.RequestID {
			t.Fatalf("unexpected request: %s %s, headers = %v", request.Method, request.URL, request.Header)
		}
		contentType, params, err := mime.ParseMediaType(request.Header.Get("Content-Type"))
		if err != nil || contentType != "multipart/form-data" || params["boundary"] == "" {
			t.Fatalf("unexpected content type %s: %v", contentType, err)
		}
		files := multipart.NewReader(request.Body, params["boundary"])
		for _, expected := range []struct{ field, name, content string }{
			{"config", "", string(job.ConfigJSON)},
			{"model", "model.onnx", "fixture"},
			{"evaluation", "evaluation.csv", "fixture"},
		} {
			part, err := files.NextPart()
			if err != nil {
				t.Fatal(err)
			}
			content, err := io.ReadAll(part)
			if err != nil {
				t.Fatal(err)
			}
			if part.FormName() != expected.field || part.FileName() != expected.name || string(content) != expected.content {
				t.Fatalf("unexpected part %q, filename %q, content %q", part.FormName(), part.FileName(), content)
			}
		}
		if _, err := files.NextPart(); err != io.EOF {
			t.Fatalf("expected no optional shifted dataset, got %v", err)
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Body:       io.NopCloser(strings.NewReader(`{"checks":{}}`)),
		}, nil
	})

	results, problem, timedOut := client.Run(context.Background(), job)
	if problem != nil || timedOut || string(results) != `{"checks":{}}` {
		t.Fatalf("Run returned %s, %+v, timedOut=%t", results, problem, timedOut)
	}
}
