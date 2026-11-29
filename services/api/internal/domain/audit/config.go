package audit

import (
	"errors"
	"slices"
	"strings"
)

type Config struct {
	Target                  string   `json:"target"`
	FeatureColumns          []string `json:"feature_columns"`
	LabelOutput             string   `json:"label_output"`
	GroupColumns            []string `json:"group_columns,omitempty"`
	UnavailableAtPrediction []string `json:"unavailable_at_prediction,omitempty"`
	EvaluationProvenance    string   `json:"evaluation_provenance,omitempty"`
	Seed                    *int64   `json:"seed,omitempty"`
}

func (input *Config) Validate() error {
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
