package audits

import "encoding/json"

type ModelSignature struct {
	Inputs  json.RawMessage `json:"inputs"`
	Outputs json.RawMessage `json:"outputs"`
}
