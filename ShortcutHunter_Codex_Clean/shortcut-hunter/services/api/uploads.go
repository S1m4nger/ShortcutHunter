package main

import (
	"bufio"
	"context"
	"encoding/csv"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

var (
	errUploadSize  = errors.New("The uploaded file exceeds the configured size limit.")
	errUploadForm  = errors.New("Send one file in the multipart field named file.")
	errUploadType  = errors.New("The uploaded file extension does not match the expected format.")
	errUploadEmpty = errors.New("The uploaded file is empty.")
)

type column struct {
	Name        string  `json:"name"`
	Type        string  `json:"dtype"`
	MissingRate float64 `json:"missing_rate"`
}

type datasetInfo struct {
	ID       string     `json:"dataset_id"`
	Filename string     `json:"filename"`
	Rows     int        `json:"rows"`
	Columns  []column   `json:"columns"`
	Preview  [][]string `json:"preview"`
}

type modelInfo struct {
	ID       string          `json:"model_id"`
	Filename string          `json:"filename"`
	Inputs   json.RawMessage `json:"inputs"`
	Outputs  json.RawMessage `json:"outputs"`
}

type modelSignature struct {
	Inputs  json.RawMessage `json:"inputs"`
	Outputs json.RawMessage `json:"outputs"`
}

func (s *api) receiveUpload(w http.ResponseWriter, r *http.Request, extension string) (string, string, error) {
	const multipartOverhead = 64 * 1024
	r.Body = http.MaxBytesReader(w, r.Body, s.maxUpload+multipartOverhead)
	form, err := r.MultipartReader()
	if err != nil {
		return "", "", errUploadForm
	}
	part, err := form.NextPart()
	if err != nil {
		return "", "", multipartError(err)
	}
	if part.FormName() != "file" || part.FileName() == "" {
		return "", "", errUploadForm
	}
	filename := sanitizeFilename(part.FileName())
	if !strings.EqualFold(filepath.Ext(filename), extension) {
		return "", "", errUploadType
	}
	file, err := os.CreateTemp(filepath.Join(s.dataDir, "uploads"), ".receiving-*")
	if err != nil {
		return "", "", err
	}
	size, copyErr := io.Copy(file, io.LimitReader(part, s.maxUpload+1))
	closeErr := file.Close()
	path := file.Name()
	switch {
	case size > s.maxUpload:
		err = errUploadSize
	case copyErr != nil:
		var pathErr *os.PathError
		if errors.As(copyErr, &pathErr) {
			err = copyErr
		} else {
			err = multipartError(copyErr)
		}
	case closeErr != nil:
		err = closeErr
	case size == 0:
		err = errUploadEmpty
	default:
		if _, nextErr := form.NextPart(); nextErr != io.EOF {
			err = multipartError(nextErr)
		}
	}
	if err != nil {
		_ = os.Remove(path)
		return "", "", err
	}
	return path, filename, nil
}

func sanitizeFilename(filename string) string {
	filename = filepath.Base(strings.ReplaceAll(filename, "\\", "/"))
	filename = strings.Map(func(value rune) rune {
		if unicode.IsControl(value) || unicode.Is(unicode.Cf, value) {
			return -1
		}
		return value
	}, filename)
	if utf8.RuneCountInString(filename) > 160 {
		filename = "upload" + filepath.Ext(filename)
	}
	return filename
}

func multipartError(err error) error {
	var sizeError *http.MaxBytesError
	if errors.As(err, &sizeError) {
		return errUploadSize
	}
	return errUploadForm
}

func (s *api) uploadError(w http.ResponseWriter, r *http.Request, err error) {
	switch err {
	case errUploadSize:
		writeError(w, r, http.StatusRequestEntityTooLarge, "upload_too_large", err.Error())
	case errUploadType:
		writeError(w, r, http.StatusUnsupportedMediaType, "unsupported_file_type", err.Error())
	case errUploadForm, errUploadEmpty:
		writeError(w, r, http.StatusBadRequest, "invalid_upload", err.Error())
	default:
		s.storageError(w, r, err)
	}
}

func (s *api) assetPath(id, extension string) string {
	return filepath.Join(s.dataDir, "uploads", id+extension)
}

func (s *api) uploadDataset(w http.ResponseWriter, r *http.Request) {
	path, filename, err := s.receiveUpload(w, r, ".csv")
	if err != nil {
		s.uploadError(w, r, err)
		return
	}
	defer os.Remove(path)
	info, err := inspectCSV(path)
	if err != nil {
		var pathErr *os.PathError
		if errors.As(err, &pathErr) {
			s.storageError(w, r, err)
		} else {
			writeError(w, r, http.StatusUnprocessableEntity, "invalid_csv", err.Error())
		}
		return
	}
	info.ID = newID()
	info.Filename = filename
	if err := os.Rename(path, s.assetPath(info.ID, ".csv")); err != nil {
		s.storageError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, info)
}

func inspectCSV(path string) (datasetInfo, error) {
	file, err := os.Open(path)
	if err != nil {
		return datasetInfo{}, err
	}
	defer file.Close()
	buffer := bufio.NewReader(file)
	if bom, err := buffer.Peek(3); err == nil && string(bom) == "\uFEFF" {
		_, _ = buffer.Discard(3)
	}
	reader := csv.NewReader(buffer)
	header, err := reader.Read()
	if err != nil || len(header) == 0 {
		return datasetInfo{}, errors.New("The CSV needs a valid header row.")
	}
	if len(header) > 256 {
		return datasetInfo{}, errors.New("The CSV can contain at most 256 columns.")
	}
	names := make(map[string]bool, len(header))
	info := datasetInfo{Columns: make([]column, len(header)), Preview: make([][]string, 0, 5)}
	missing := make([]int, len(header))
	for index, name := range header {
		if strings.TrimSpace(name) == "" || names[name] || !validCSVValue(name) || utf8.RuneCountInString(name) > 100 {
			return datasetInfo{}, errors.New("The CSV needs unique, nonempty UTF-8 column names of up to 100 characters.")
		}
		names[name] = true
		info.Columns[index] = column{Name: name, Type: "number"}
	}
	for {
		record, err := reader.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return datasetInfo{}, errors.New("Every CSV row must match the header width and use valid CSV quoting.")
		}
		for index, value := range record {
			if !validCSVValue(value) {
				return datasetInfo{}, errors.New("The CSV contains a non-UTF-8 or invalid field.")
			}
			trimmed := strings.TrimSpace(value)
			if trimmed == "" {
				missing[index]++
			} else if info.Columns[index].Type == "number" {
				number, err := strconv.ParseFloat(trimmed, 32)
				if err != nil || math.IsNaN(number) || math.IsInf(number, 0) {
					info.Columns[index].Type = "string"
				}
			}
		}
		info.Rows++
		if info.Rows > 30_000 {
			return datasetInfo{}, errors.New("The CSV can contain at most 30,000 data rows.")
		}
		if len(info.Preview) < cap(info.Preview) {
			preview := make([]string, len(record))
			for i, value := range record {
				preview[i] = previewValue(value)
			}
			info.Preview = append(info.Preview, preview)
		}
	}
	if info.Rows == 0 {
		return datasetInfo{}, errors.New("The CSV needs at least one data row.")
	}
	for index := range info.Columns {
		if missing[index] == info.Rows {
			info.Columns[index].Type = "string"
		}
		info.Columns[index].MissingRate = float64(missing[index]) / float64(info.Rows)
	}
	return info, nil
}

func previewValue(value string) string {
	const maxPreviewRunes = 160
	count := 0
	for index := range value {
		if count == maxPreviewRunes {
			return value[:index] + "…"
		}
		count++
	}
	return value
}

func validCSVValue(value string) bool {
	return utf8.ValidString(value) && !strings.ContainsRune(value, '\x00')
}

func (s *api) uploadModel(w http.ResponseWriter, r *http.Request) {
	path, filename, err := s.receiveUpload(w, r, ".onnx")
	if err != nil {
		s.uploadError(w, r, err)
		return
	}
	defer os.Remove(path)

	ctx, cancel := context.WithTimeout(r.Context(), 20*time.Second)
	defer cancel()
	model, err := os.Open(path)
	if err != nil {
		s.storageError(w, r, err)
		return
	}
	defer model.Close()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.auditorURL+"/inspect", model)
	if err != nil {
		writeError(w, r, http.StatusBadGateway, "auditor_unavailable", "Could not start model inspection.")
		return
	}
	req.Header.Set("Content-Type", "application/octet-stream")
	req.Header.Set("X-Request-ID", requestID(r))
	response, err := s.client.Do(req)
	if err != nil {
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			writeError(w, r, http.StatusGatewayTimeout, "inspection_timeout", "Model inspection timed out.")
		} else {
			writeError(w, r, http.StatusBadGateway, "auditor_unavailable", "Could not reach the auditor.")
		}
		return
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		status, problem := auditorProblem(response)
		writeError(w, r, status, problem.Code, problem.Message)
		return
	}
	var signature modelSignature
	if err := json.NewDecoder(io.LimitReader(response.Body, 1024*1024)).Decode(&signature); err != nil || len(signature.Inputs) == 0 || len(signature.Outputs) == 0 {
		writeError(w, r, http.StatusBadGateway, "invalid_auditor_response", "The auditor returned an invalid model signature.")
		return
	}
	id := newID()
	if err := os.Rename(path, s.assetPath(id, ".onnx")); err != nil {
		s.storageError(w, r, err)
		return
	}
	writeJSON(w, http.StatusCreated, modelInfo{ID: id, Filename: filename, Inputs: signature.Inputs, Outputs: signature.Outputs})
}
