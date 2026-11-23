export interface Tensor {
  name: string
  type: string
  shape: (string | number | null)[]
}

export interface Model {
  model_id: string
  filename: string
  inputs: Tensor[]
  outputs: Tensor[]
}

export interface Column {
  name: string
  dtype: 'number' | 'string'
  missing_rate: number
}

export interface Dataset {
  dataset_id: string
  filename: string
  rows: number
  columns: Column[]
  preview: string[][]
}

export interface Scenario {
  id: string
  title: string
  description: string
}

export type Provenance = 'held_out' | 'seen_in_training' | 'unknown'

export interface AuditInput {
  model_id: string
  evaluation_dataset_id: string
  shifted_dataset_id?: string
  target: string
  feature_columns: string[]
  label_output: string
  group_columns: string[]
  unavailable_at_prediction: string[]
  evaluation_provenance: Provenance
  seed?: number
}

export type CheckId = 'data_leakage' | 'shortcut_learning' | 'distribution_shift' | 'hidden_failures'

export interface Metrics {
  rows: number
  accuracy: number
  balanced_accuracy: number | null
  f1_macro: number | null
  class_counts: Record<string, number>
  confusion_matrix: number[][]
  labels: string[]
}

export interface Finding {
  title: string
  severity: 'high' | 'medium' | 'low'
  experiment: string
  feature?: string
  cohort?: string
  baseline?: Metrics
  comparison?: Metrics
  delta_pp?: number
  shifted_delta_pp?: number
  caveats: string[]
}

export interface Check {
  status: 'assessed' | 'not_assessed'
  reason?: string
  findings: Finding[]
  sensitivities?: { feature: string; delta_pp: number; shifted_delta_pp?: number }[]
  feature_shifts?: { feature: string; ks_distance: number }[]
  class_prevalence_delta_pp?: Record<string, number>
}

export interface Results {
  model: { sha256: string }
  input_mapping: Omit<AuditInput, 'model_id' | 'evaluation_dataset_id' | 'shifted_dataset_id'>
  baseline: Metrics
  shifted?: Metrics
  checks: Record<CheckId, Check>
  limitations: string[]
  thresholds: Record<string, number>
}

export interface ApiError {
  code: string
  message: string
  request_id?: string
}

export interface Audit {
  audit_id: string
  status: 'queued' | 'running' | 'completed' | 'failed' | 'timed_out'
  progress: number
  results?: Results
  error?: ApiError
}

const base = '/api/v1'
const auditPath = (id: string) => `${base}/audits/${encodeURIComponent(id)}`

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, init)
  } catch (error) {
    if (init?.signal?.aborted) throw error
    throw new Error('Could not connect to the audit service. Try again.')
  }

  if (!response.ok) {
    const envelope = await response.json().catch(() => null) as { error?: ApiError } | null
    const message = envelope?.error?.message || `Request failed (${response.status}).`
    const id = envelope?.error?.request_id
    throw new Error(id ? `${message} Request ID: ${id}` : message)
  }

  return response.json() as Promise<T>
}

function upload<T>(type: 'models' | 'datasets', file: File) {
  const body = new FormData()
  body.append('file', file)
  return request<T>(`${base}/${type}`, { method: 'POST', body })
}

export const api = {
  scenarios: (signal: AbortSignal) => request<Scenario[]>(`${base}/demo-scenarios`, { signal }),
  model: (file: File) => upload<Model>('models', file),
  dataset: (file: File) => upload<Dataset>('datasets', file),
  start: (input: AuditInput | { scenario_id: string }) =>
    request<Pick<Audit, 'audit_id' | 'status'>>(`${base}/audits`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(input),
    }),
  audit: (id: string, signal: AbortSignal) => request<Audit>(auditPath(id), { signal }),
  report: (id: string) => `${auditPath(id)}/report`,
}
