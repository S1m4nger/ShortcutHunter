# ShortcutHunter AI

ShortcutHunter audits a trained tabular classifier against labeled evaluation
data. It measures feature dependence, evidence of data leakage, performance on
shifted data and errors hidden within subgroups.

## Run locally

From the repository root, start the stack with Docker Compose.

```sh
docker compose up --build --wait
```

Open http://localhost:5173/ and choose **Try live demo** for a reproducible audit, or
start a new audit with your own model. Stop the services with `docker compose down`.
Uploads and reports persist in a Docker volume.

## Prepare your inputs

1. Export your trained binary classifier as a self-contained ONNX file. The
   supported profile uses one float32 input matrix shaped `[rows, features]` and
   a named output with one predicted class label per row. Use a dynamic batch
   dimension, 1–64 numeric features, ONNX IR 3–10 and default opset 9–21.
   The runtime checks the graph against a restricted operator profile.
2. Prepare an evaluation CSV with headers, the true labels and finite numeric
   model-ready features. Apply any preprocessing your model expects. Add subgroup
   columns if you want to compare groups, and use an independent labeled dataset
   when available. Each upload is limited to 10 MiB by default, and each CSV
   can contain up to 30,000 data rows and 256 columns.
3. Select the target, model label output and exact input feature order. You can
   also identify known post-prediction features and supply a second labeled CSV
   from a different period or environment.
4. Run the audit, open the evidence for each check and export the JSON or print
   the results. The report records skipped checks and explains their limitations.

The same artifact makes all predictions. The demo model is trained during image
build and runs through the same audit as user uploads. A feature perturbation
measures dependence under the chosen experiment. An observed shift or subgroup
gap describes the supplied data.

## Architecture

- `apps/web` renders the audit and proxies user requests to the Go API.
- `services/api/internal/domain/audit` defines audit configuration and lifecycle states.
- `services/api/internal/audits` accepts audit requests, queues jobs and records results. The HTTP handlers translate requests and results, SQLite persists audit state, and the auditor client sends inference jobs.
- `services/auditor/model_audit` contains the audit rules and use case. CSV and ONNX adapters provide evaluation data and predictions to the restricted worker.
- [OpenAPI contract](contracts/openapi.yaml) documents the browser-facing API.

Compose binds the frontend to the local machine. The auditor runs on an internal
network. See `.env.example` for the local port, upload limit and audit deadline.
