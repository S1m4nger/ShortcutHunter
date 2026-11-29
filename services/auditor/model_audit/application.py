"""Run the audit on a trained model and the submitted evaluation cohorts."""

import hashlib

import numpy as np

from .domain import (
    THRESHOLDS,
    InvalidInput,
    audit_config,
    feature_checks,
    permutation_scores,
    provenance_limitations,
    score,
    shift_check,
    subgroup_check,
)


def run_audit(model_bytes, evaluation, shifted_data, config, *, load_classifier, read_cohort):
    classifier = load_classifier(model_bytes)
    mapping = audit_config(config, classifier.feature_width, classifier.label_outputs)

    def predict_labels(values):
        return classifier.predict(mapping["label_output"], values)

    values, labels, groups = read_cohort(evaluation, mapping, "Reference", include_groups=True)
    classes = np.unique(labels).tolist()
    if len(classes) != 2:
        raise InvalidInput("The reference target must contain exactly two classes.")
    predicted, baseline = score(predict_labels, values, labels, classes)
    shifted = None
    if shifted_data is not None:
        other_values, other_labels, _ = read_cohort(shifted_data, mapping, "Shifted", include_groups=False)
        if not set(np.unique(other_labels)).issubset(classes):
            raise InvalidInput("The shifted target contains a class absent from the reference target.")
        _, comparison = score(predict_labels, other_values, other_labels, classes)
        shifted = other_values, other_labels, comparison

    limitations = provenance_limitations(mapping["evaluation_provenance"])
    effects = permutation_scores(predict_labels, mapping, values, labels, classes, baseline, shifted)
    leakage, shortcuts = feature_checks(mapping, values, labels, classes, baseline, effects)
    checks = {"data_leakage": leakage, "shortcut_learning": shortcuts,
              "distribution_shift": shift_check(mapping, values, baseline, shifted),
              "hidden_failures": subgroup_check(groups, labels, predicted, classes)}
    result = {
        "model": {"sha256": hashlib.sha256(model_bytes).hexdigest()},
        "input_mapping": mapping,
        "baseline": baseline,
        "checks": checks,
        "limitations": limitations,
        "thresholds": THRESHOLDS,
    }
    if shifted is not None:
        result["shifted"] = shifted[2]
    return result
