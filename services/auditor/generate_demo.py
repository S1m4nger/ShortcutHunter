"""Generate two reproducible held-out scenarios and verify their ONNX exports."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from model_audit.adapters.onnx_classifier import load_session, predict

FEATURES = ["purchase_signal", "refund_processed", "campaign_code"]
LABEL = "returned"
GROUP = "channel"
OUTPUT = "label"
SEED = 20261123


def example(rng, rows, *, shifted=False, clean=False):
    labels = rng.integers(0, 2, rows)
    signed_label = labels * 2 - 1
    partner = rng.random(rows) < 0.18
    if clean:
        stable = 1.05 * signed_label + rng.normal(0, 0.8, rows)
        leaked_signal = rng.normal(0, 1, rows)
        proxy = rng.normal(0, 1, rows)
    else:
        stable = np.where(partner, 0.2, 0.48) * signed_label + rng.normal(0, 0.92, rows)
        leaked_signal = signed_label * np.where(rng.random(rows) < 0.80, 1, -1)
        proxy_agreement = np.full(rows, 0.50) if shifted else np.where(partner, 0.20, 0.96)
        proxy = signed_label * np.where(rng.random(rows) < proxy_agreement, 1, -1)
        proxy = proxy + rng.normal(0, 0.10, rows) + (0.72 if shifted else 0)
    values = np.stack([stable, leaked_signal, proxy], axis=1).astype(np.float32)
    groups = np.where(partner, "partner", "direct")
    return values, labels, groups


def build_model(values, labels):
    # Fit a ridge classifier on the synthetic training split by solving the
    # regularized least-squares system once. The exported graph only scores rows.
    training = np.column_stack([values, np.ones(len(values))])
    regularizer = np.eye(training.shape[1]) * 0.5
    regularizer[-1, -1] = 0
    weights = np.linalg.solve(training.T @ training + regularizer, training.T @ (labels * 2 - 1))
    coefficients = np.stack([-weights[:-1], weights[:-1]], axis=1).astype(np.float32)
    intercepts = np.asarray([-weights[-1], weights[-1]], dtype=np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Gemm", ["features", "weights", "intercepts"], ["scores"]),
            helper.make_node("ArgMax", ["scores"], [OUTPUT], axis=1, keepdims=0),
        ],
        "ShortcutHunterDemo",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["rows", len(FEATURES)])],
        [helper.make_tensor_value_info(OUTPUT, TensorProto.INT64, ["rows"])],
        [numpy_helper.from_array(coefficients, name="weights"),
         numpy_helper.from_array(intercepts, name="intercepts")],
    )
    model = helper.make_model(
        graph, producer_name="ShortcutHunter", ir_version=9,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    onnx.checker.check_model(model)
    return model.SerializeToString(), coefficients, intercepts


def write_csv(path, values, labels, groups):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([*FEATURES, LABEL, GROUP])
        for row, label, group in zip(values, labels, groups, strict=True):
            writer.writerow([*(format(value, ".9g") for value in row), label, group])


def generate(path, *, clean):
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + int(clean))
    train_values, train_labels, _ = example(rng, 8000, clean=clean)
    model_bytes, coefficients, intercepts = build_model(train_values, train_labels)
    session = load_session(model_bytes)
    for name, shifted in (("evaluation.csv", False), ("shifted.csv", True)):
        values, labels, groups = example(rng, 2000, clean=clean, shifted=shifted)
        expected = (values @ coefficients + intercepts).argmax(axis=1).astype(str)
        if not np.array_equal(expected, predict(session, OUTPUT, values)):
            raise RuntimeError("The ONNX export differs from its fitted classifier.")
        write_csv(path / name, values, labels, groups)
    (path / "model.onnx").write_bytes(model_bytes)
    config = {
        "target": LABEL, "feature_columns": FEATURES, "label_output": OUTPUT,
        "group_columns": [GROUP], "unavailable_at_prediction": [] if clean else ["refund_processed"],
        "evaluation_provenance": "held_out", "seed": 42,
    }
    if clean:
        # A neutral feature name keeps the negative control free of planted leakage cues.
        config["feature_columns"] = ["customer_noise" if name == "refund_processed" else name for name in FEATURES]
        for name in ("evaluation.csv", "shifted.csv"):
            csv_path = path / name
            csv_path.write_text(csv_path.read_text(encoding="utf-8").replace("refund_processed", "customer_noise", 1), encoding="utf-8")
    (path / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    generate(args.destination, clean=False)
    generate(args.destination / "control", clean=True)
