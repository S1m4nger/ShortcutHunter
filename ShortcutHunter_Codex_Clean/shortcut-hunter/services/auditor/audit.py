"""Measure reliability of one frozen classifier across data and perturbations."""

import csv
import hashlib
import io
import re
from collections import Counter

import numpy as np
from numpy.random import default_rng

from model import MAX_FEATURES, InvalidInput, is_label_output, load_session, predict

MAX_ROWS = 30_000
MAX_COLUMNS = 256
MAX_GROUP_COLUMNS = 8
MAX_COLUMN_NAME_LENGTH = 100
MIN_GROUP_ROWS = 30
MIN_GROUP_CLASS_ROWS = 5
PERMUTATION_RUNS = 3
THRESHOLDS = {
    "shortcut_drop_pp": 6,
    "shortcut_reliance_weakened_pp": 6,
    "shift_drop_pp": 8,
    "shift_feature_ks": 0.20,
    "shift_class_prevalence_pp": 10,
    "subgroup_gap_pp": 10,
    "subgroup_min_rows": MIN_GROUP_ROWS,
    "subgroup_min_class_rows": MIN_GROUP_CLASS_ROWS,
    "near_target_abs_correlation": 0.95,
    "permutation_runs": PERMUTATION_RUNS,
}
LEAK_NAME = re.compile(r"(^|_)(target|label|outcome|ground_truth|post_outcome|refund_processed)(_|$)", re.I)


def columns(config, name, maximum):
    value = config.get(name, [])
    if not isinstance(value, list) or len(value) > maximum:
        raise InvalidInput(f"{name} must be a list of up to {maximum} columns.")
    if (any(not isinstance(column, str) or not 1 <= len(column) <= MAX_COLUMN_NAME_LENGTH
            for column in value) or len(set(value)) != len(value)):
        raise InvalidInput(f"{name} needs unique names of 1–{MAX_COLUMN_NAME_LENGTH} characters.")
    return value


def audit_config(config, session):
    if not isinstance(config, dict):
        raise InvalidInput("The audit configuration must be a JSON object.")
    target = config.get("target")
    label_output = config.get("label_output")
    features = columns(config, "feature_columns", MAX_FEATURES)
    groups = columns(config, "group_columns", MAX_GROUP_COLUMNS)
    unavailable = columns(config, "unavailable_at_prediction", MAX_FEATURES)
    seed = config.get("seed", 42)
    provenance = config.get("evaluation_provenance") or "unknown"
    if (not isinstance(target, str) or not 1 <= len(target) <= MAX_COLUMN_NAME_LENGTH
            or target in features or target in groups):
        raise InvalidInput("Select a target that is separate from model features and subgroup columns.")
    if len(features) != session.get_inputs()[0].shape[1]:
        raise InvalidInput("Feature column count must match the model input width.")
    if not set(unavailable).issubset(features):
        raise InvalidInput("Unavailable columns must be mapped model features.")
    if not any(output.name == label_output and is_label_output(output) for output in session.get_outputs()):
        raise InvalidInput("Choose a model output with a single class label per row.")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise InvalidInput("Seed must be a nonnegative 32-bit integer.")
    if provenance not in ("held_out", "seen_in_training", "unknown"):
        raise InvalidInput("Evaluation provenance must be held_out, seen_in_training or unknown.")
    return {
        "target": target,
        "label_output": label_output,
        "feature_columns": features,
        "group_columns": groups,
        "unavailable_at_prediction": unavailable,
        "evaluation_provenance": provenance,
        "seed": seed,
    }


def read_dataset(data, mapping, cohort, include_groups):
    labels = []
    features = mapping["feature_columns"]
    group_names = mapping["group_columns"] if include_groups else []
    groups = {name: [] for name in group_names}
    values = np.empty((MAX_ROWS, len(features)), dtype=np.float32)
    try:
        with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, [])
            if (not header or len(header) > MAX_COLUMNS or len(set(header)) != len(header)
                    or any(not 1 <= len(name) <= MAX_COLUMN_NAME_LENGTH for name in header)):
                raise InvalidInput(f"{cohort} CSV needs 1–{MAX_COLUMNS} unique names of up to {MAX_COLUMN_NAME_LENGTH} characters.")
            positions = {name: index for index, name in enumerate(header)}
            required = list(dict.fromkeys([mapping["target"], *features, *group_names]))
            missing = [name for name in required if name not in positions]
            if missing:
                raise InvalidInput(f"{cohort} CSV is missing required columns: {', '.join(missing)}.")
            indices = [positions[name] for name in features]
            target = positions[mapping["target"]]
            for row in reader:
                if not row:
                    continue
                index = len(labels)
                if index == MAX_ROWS:
                    raise InvalidInput(f"{cohort} CSV exceeds {MAX_ROWS:,} records.")
                if len(row) != len(header):
                    raise InvalidInput(f"{cohort} CSV record {reader.line_num} has the wrong number of fields.")
                label = row[target]
                if not label or len(label) > 100:
                    raise InvalidInput(f"{cohort} CSV record {reader.line_num} has an empty or long label.")
                try:
                    values[index] = [float(row[position]) for position in indices]
                except (ValueError, OverflowError) as error:
                    raise InvalidInput(f"{cohort} CSV record {reader.line_num} has nonnumeric model input.") from error
                labels.append(label)
                for name in group_names:
                    value = row[positions[name]]
                    if len(value) > 100:
                        raise InvalidInput(f"{cohort} CSV subgroup values cannot exceed 100 characters.")
                    groups[name].append(value)
    except (csv.Error, UnicodeError) as error:
        raise InvalidInput(f"{cohort} dataset is not valid UTF-8 CSV.") from error
    if not labels:
        raise InvalidInput(f"{cohort} CSV needs at least one data row.")
    if not np.isfinite(values[:len(labels)]).all():
        raise InvalidInput(f"{cohort} CSV model inputs must be finite float32 values.")
    return values[:len(labels)], np.asarray(labels), groups


def metrics(labels, predicted, classes):
    matrix = np.array([
        [np.count_nonzero((labels == actual) & (predicted == prediction)) for prediction in classes]
        for actual in classes
    ])
    support = matrix.sum(axis=1)
    true_positive = matrix.diagonal()
    if (support > 0).all():
        balanced = float(np.mean(true_positive / support))
        macro_f1 = float(np.mean(2 * true_positive / (support + matrix.sum(axis=0))))
    else:
        balanced = None
        macro_f1 = None
    return {
        "rows": len(labels),
        "accuracy": float(np.trace(matrix) / len(labels)),
        "balanced_accuracy": balanced,
        "f1_macro": macro_f1,
        "class_counts": {label: int(count) for label, count in zip(classes, support, strict=True)},
        "confusion_matrix": matrix.tolist(),
        "labels": classes,
    }


def score(session, mapping, values, labels, classes):
    predictions = predict(session, mapping["label_output"], values)
    if not set(np.unique(predictions)).issubset(classes):
        raise InvalidInput("Model predictions contain a class label absent from the reference target column.")
    return predictions, metrics(labels, predictions, classes)


def pp(baseline, comparison, metric="balanced_accuracy"):
    if baseline[metric] is None or comparison[metric] is None:
        return None
    return round((comparison[metric] - baseline[metric]) * 100, 2)


def finding(title, severity, experiment, caveats, **evidence):
    return {"title": title, "severity": severity, "experiment": experiment,
            "caveats": caveats, **evidence}


def assessed(findings, **details):
    return {"status": "assessed", "findings": findings, **details}


def not_assessed(reason):
    return {"status": "not_assessed", "findings": [], "reason": reason}


def permutation_scores(session, mapping, values, labels, classes, baseline, shifted):
    payload = []
    rng = default_rng(mapping["seed"])
    changed = values.copy()
    for index, name in enumerate(mapping["feature_columns"]):
        if np.min(values[:, index]) == np.max(values[:, index]):
            continue
        comparisons = shuffled_scores(session, mapping, values, labels, classes, changed, index, rng)
        changed[:, index] = values[:, index]
        comparison = comparisons[PERMUTATION_RUNS // 2]
        effect = {
            "feature": name, "baseline": baseline, "comparison": comparison,
            "delta_pp": pp(baseline, comparison),
            "permutation_deltas_pp": [pp(baseline, result) for result in comparisons],
        }
        if shifted is not None:
            shifted_values, shifted_labels, shifted_baseline = shifted
            if shifted_baseline["balanced_accuracy"] is not None:
                shifted_scores = shuffled_scores(
                    session, mapping, shifted_values, shifted_labels, classes,
                    shifted_values.copy(), index, rng,
                )
                effect["shifted_delta_pp"] = pp(shifted_baseline, shifted_scores[PERMUTATION_RUNS // 2])
        payload.append(effect)
    return payload


def shuffled_scores(session, mapping, values, labels, classes, changed, index, rng):
    comparisons = []
    for _ in range(PERMUTATION_RUNS):
        changed[:, index] = rng.permutation(values[:, index])
        _, comparison = score(session, mapping, changed, labels, classes)
        comparisons.append(comparison)
    return sorted(comparisons, key=lambda result: result["balanced_accuracy"])


def feature_checks(mapping, values, labels, classes, baseline, effects):
    leakage = []
    shortcuts = []
    effect_by_name = {effect["feature"]: effect for effect in effects}
    positive = (labels == classes[1]).astype(np.float64)
    heuristic_caveats = ["Feature names, correlation and permutation cannot independently establish when a feature became available."]
    for index, name in enumerate(mapping["feature_columns"]):
        effect = effect_by_name.get(name, {"feature": name, "baseline": baseline})
        channel = values[:, index].astype(np.float64)
        correlation = float(np.corrcoef(channel, positive)[0, 1]) if name in effect_by_name else 0
        experiment_suffix = " and same-model input permutation" if name in effect_by_name else ""
        constant_caveat = [] if name in effect_by_name else ["This feature is constant in the reference data, so it could not be perturbed."]
        if name in mapping["unavailable_at_prediction"]:
            leakage.append(finding(
                f"{name} is unavailable at prediction time", "high",
                "User-declared feature availability" + experiment_suffix,
                ["Availability comes from the configuration supplied for this audit.", *constant_caveat], **effect,
            ))
        elif LEAK_NAME.search(name) or abs(correlation) >= THRESHOLDS["near_target_abs_correlation"]:
            leakage.append(finding(
                f"Review whether {name} leaks target information", "medium",
                ("Feature name screening and target correlation" + experiment_suffix
                 if name in effect_by_name else "Feature name screening"),
                [*heuristic_caveats, *constant_caveat],
                association=round(correlation, 3) if name in effect_by_name else None, **effect,
            ))
        reference_delta = effect.get("delta_pp", 0)
        shifted_delta = effect.get("shifted_delta_pp")
        if (name not in mapping["unavailable_at_prediction"]
                and reference_delta <= -THRESHOLDS["shortcut_drop_pp"]
                and shifted_delta is not None
                and shifted_delta - reference_delta >= THRESHOLDS["shortcut_reliance_weakened_pp"]):
            shortcuts.append(finding(
                f"Reliance on {name} weakens in the shifted dataset", "medium",
                "Compare the same model's median balanced-accuracy change across three seeded shuffles in each cohort",
                ["A shuffle can create unrealistic combinations. The change is evidence of cohort-dependent reliance and does not establish causality."],
                **effect,
            ))
    shortcuts.sort(key=lambda item: item["delta_pp"])
    if not effects:
        return assessed(leakage), not_assessed("No nonconstant model feature was available to perturb.")
    sensitivities = [
        {key: effect[key] for key in ("feature", "delta_pp", "shifted_delta_pp") if key in effect}
        for effect in sorted(effects, key=lambda item: item["delta_pp"])
    ]
    if not any("shifted_delta_pp" in effect for effect in effects):
        shortcut_check = not_assessed("Feature sensitivity was measured on the reference data. A second cohort with both classes is required to assess stability.")
        shortcut_check["sensitivities"] = sensitivities
    else:
        shortcut_check = assessed(shortcuts, tested_features=len(effects), sensitivities=sensitivities)
    return assessed(leakage), shortcut_check


def ks_distance(reference, shifted):
    left = np.sort(reference)
    right = np.sort(shifted)
    points = np.unique(np.concatenate((left, right)))
    return float(np.max(np.abs(
        np.searchsorted(left, points, side="right") / len(left)
        - np.searchsorted(right, points, side="right") / len(right)
    )))


def shift_check(mapping, values, baseline, shifted):
    if shifted is None:
        return not_assessed("Provide a second labeled CSV from a different population or time period.")
    other, _, comparison = shifted
    feature_shifts = [
        {"feature": name, "ks_distance": round(distance, 4)}
        for index, name in enumerate(mapping["feature_columns"])
        if (distance := ks_distance(values[:, index], other[:, index])) >= THRESHOLDS["shift_feature_ks"]
    ]
    feature_shifts.sort(key=lambda item: item["ks_distance"], reverse=True)
    prevalence = {
        label: round(100 * (comparison["class_counts"][label] / comparison["rows"]
                            - baseline["class_counts"][label] / baseline["rows"]), 2)
        for label in baseline["labels"]
    }
    delta = pp(baseline, comparison)
    result = []
    evidence = "Observed differences describe these cohorts. Cohort composition and label collection can also affect scores."
    if delta is not None and delta <= -THRESHOLDS["shift_drop_pp"]:
        result.append(finding(
            "Quality drops on the shifted dataset", "high", "Balanced accuracy on the two labeled cohorts",
            [evidence], baseline=baseline, comparison=comparison, delta_pp=delta, cohort="Shifted dataset",
        ))
    if feature_shifts or any(abs(change) >= THRESHOLDS["shift_class_prevalence_pp"] for change in prevalence.values()):
        result.append(finding(
            "The supplied datasets have different distributions", "medium",
            "Feature empirical distribution distance and label prevalence",
            [evidence], baseline=baseline, comparison=comparison, delta_pp=delta, cohort="Shifted dataset",
        ))
    details = {"feature_shifts": feature_shifts, "class_prevalence_delta_pp": prevalence}
    if delta is None:
        details["reason"] = "Feature and class distributions were compared. The shifted CSV lacks both classes for balanced accuracy."
    return assessed(result, **details)


def subgroup_check(groups, labels, predictions, classes):
    if not groups:
        return not_assessed("Select at least one subgroup column to assess hidden failures.")
    findings = []
    tested = 0
    skipped = 0
    for name, values in groups.items():
        group_values = np.asarray(values)
        for value, count in Counter(values).items():
            if not value or min(count, len(values) - count) < MIN_GROUP_ROWS:
                skipped += 1
                continue
            mask = group_values == value
            group = metrics(labels[mask], predictions[mask], classes)
            if min(group["class_counts"].values()) < MIN_GROUP_CLASS_ROWS:
                skipped += 1
                continue
            complement = metrics(labels[~mask], predictions[~mask], classes)
            if min(complement["class_counts"].values()) < MIN_GROUP_CLASS_ROWS:
                skipped += 1
                continue
            tested += 1
            delta = pp(complement, group)
            if delta <= -THRESHOLDS["subgroup_gap_pp"]:
                findings.append(finding(
                    f"Lower quality for {name} = {value}", "high",
                    "Group balanced accuracy compared with all remaining reference rows",
                    ["The gap describes the observed reference data. Group membership is not a demonstrated cause."],
                    cohort=f"{name} = {value}", baseline=complement, comparison=group, delta_pp=delta,
                ))
    findings.sort(key=lambda item: item["delta_pp"])
    if not tested:
        return not_assessed("No group and complement both met the minimum row and per-class counts.")
    return assessed(findings[:30], tested_groups=tested, excluded_groups=skipped,
                    total_flagged_groups=len(findings))


def run_audit(model_bytes, evaluation, shifted_data, config):
    session = load_session(model_bytes)
    mapping = audit_config(config, session)
    values, labels, groups = read_dataset(evaluation, mapping, "Reference", include_groups=True)
    classes = np.unique(labels).tolist()
    if len(classes) != 2:
        raise InvalidInput("The reference target must contain exactly two classes.")
    predicted, baseline = score(session, mapping, values, labels, classes)
    shifted = None
    if shifted_data is not None:
        other_values, other_labels, _ = read_dataset(shifted_data, mapping, "Shifted", include_groups=False)
        if not set(np.unique(other_labels)).issubset(classes):
            raise InvalidInput("The shifted target contains a class absent from the reference target.")
        _, comparison = score(session, mapping, other_values, other_labels, classes)
        shifted = other_values, other_labels, comparison

    limitations = ["This audit describes the supplied evaluation data and the observed model responses."]
    if mapping["evaluation_provenance"] != "held_out":
        reason = ("The reference evaluation rows were marked as used in training."
                  if mapping["evaluation_provenance"] == "seen_in_training"
                  else "Whether the reference evaluation rows were held out is unknown.")
        limitations.append(f"{reason} Baseline performance may be optimistic.")
    effects = permutation_scores(session, mapping, values, labels, classes, baseline, shifted)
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
