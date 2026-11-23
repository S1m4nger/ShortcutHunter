import { useId, useState, type FormEvent } from 'react'
import { api, type AuditInput, type Dataset, type Model, type Provenance, type Tensor } from './api'
import './setup.css'

interface UploadCardProps {
  label: string
  description: string
  extension: '.onnx' | '.csv'
  name?: string
  detail?: string
  disabled: boolean
  upload: (file: File) => Promise<void>
  remove?: () => void
}

function UploadCard({ label, description, extension, name, detail, disabled, upload, remove }: UploadCardProps) {
  const inputId = useId()
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')

  async function accept(file: File) {
    setPending(true)
    setError('')
    try {
      await upload(file)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Upload failed.')
    } finally {
      setPending(false)
    }
  }

  return (
    <div className="setup-upload" data-uploaded={name !== undefined}>
      <div className="setup-upload-type">
        <span className="setup-file-tag">{extension.slice(1).toUpperCase()}</span>
        {remove && <span>Optional</span>}
      </div>
      <h3>{label}</h3>
      <p id={`${inputId}-description`}>{description}</p>
      <div className="setup-file-status" role="status">
        {pending ? <p>Uploading and validating…</p> : name && (
          <div className="setup-uploaded">
            <span aria-hidden="true">✓</span>
            <div><strong>{name}</strong>{detail && <small>{detail}</small>}</div>
          </div>
        )}
      </div>
      <div className="setup-upload-actions">
        <input className="sr-only setup-file-input" id={inputId} type="file"
          aria-label={label} aria-describedby={`${inputId}-description`} accept={extension}
          disabled={pending || disabled} onChange={(event) => {
            const file = event.currentTarget.files?.[0]
            event.currentTarget.value = ''
            if (file) void accept(file)
          }} />
        <label className="setup-file-select" htmlFor={inputId}>
          {name ? 'Replace file' : 'Choose file'} <span aria-hidden="true">↑</span>
        </label>
        {name && remove && <button className="text-button" type="button" onClick={() => {
          setError('')
          remove()
        }} disabled={pending || disabled}>Remove shifted CSV</button>}
      </div>
      {error && <p className="inline-error" role="alert">{error}</p>}
    </div>
  )
}

function DatasetPreview({ dataset }: { dataset: Dataset }) {
  return (
    <details className="preview">
      <summary>Preview reference CSV <span>{dataset.rows.toLocaleString()} rows · {dataset.columns.length} columns</span></summary>
      <div className="table-scroll" tabIndex={0} aria-label="Reference dataset preview" role="region">
        <table>
          <caption className="sr-only">First rows of {dataset.filename}</caption>
          <thead><tr>{dataset.columns.map((column) => <th scope="col" key={column.name}>{column.name}</th>)}</tr></thead>
          <tbody>{dataset.preview.map((row, index) => (
            <tr key={index}>{dataset.columns.map((column, columnIndex) => <td key={column.name}>{row[columnIndex] ?? ''}</td>)}</tr>
          ))}</tbody>
        </table>
      </div>
    </details>
  )
}

interface SetupProps {
  start: (input: AuditInput) => Promise<void>
  busy: boolean
  active: boolean
}

const labelOutput = (tensor: Tensor) => tensor.shape.length === 1 &&
  ['tensor(int64)', 'tensor(int32)', 'tensor(string)', 'tensor(bool)'].includes(tensor.type)

const toggle = (items: string[], name: string) => items.includes(name)
  ? items.filter((item) => item !== name)
  : [...items, name]

export function Setup({ start, busy, active }: SetupProps) {
  const [model, setModel] = useState<Model>()
  const [evaluation, setEvaluation] = useState<Dataset>()
  const [shifted, setShifted] = useState<Dataset>()
  const [target, setTarget] = useState('')
  const [features, setFeatures] = useState<string[]>([])
  const [output, setOutput] = useState('')
  const [groups, setGroups] = useState<string[]>([])
  const [unavailable, setUnavailable] = useState<string[]>([])
  const [provenance, setProvenance] = useState<Provenance>('unknown')
  const [uploads, setUploads] = useState(0)

  const width = model?.inputs[0]?.shape[1]
  const slots = typeof width === 'number' && Number.isInteger(width) && width > 0 ? width : 0
  const numericColumns = evaluation?.columns.filter((column) => column.dtype === 'number' && column.name !== target) ?? []
  const selectedFeatures = features.filter(Boolean)
  const groupsCompatible = groups.filter((group) => group !== target)
  const outputs = model?.outputs.filter(labelOutput) ?? []
  const shiftedColumns = new Set(shifted?.columns.map(({ name }) => name))
  const shiftedCompatible = !shifted || [target, ...selectedFeatures].every((column) => !column || shiftedColumns.has(column))
  const completedMapping = slots > 0 && selectedFeatures.length === slots && new Set(selectedFeatures).size === slots
  const ready = model && evaluation && target && completedMapping && outputs.some((tensor) => tensor.name === output) && shiftedCompatible

  let footerMessage = 'Choose the trained model and its reference dataset.'
  if (uploads > 0) {
    footerMessage = 'Validating files…'
  } else if (ready) {
    footerMessage = 'The inputs are ready for audit.'
  } else if (model && evaluation) {
    footerMessage = shiftedCompatible ? 'Complete the input mapping to run the audit.' : 'Check the shifted dataset columns.'
  }

  async function trackUpload(action: () => Promise<void>) {
    setUploads((count) => count + 1)
    try {
      await action()
    } finally {
      setUploads((count) => count - 1)
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    if (!ready || !model || !evaluation || busy || uploads) return
    void start({
      model_id: model.model_id,
      evaluation_dataset_id: evaluation.dataset_id,
      shifted_dataset_id: shifted?.dataset_id,
      target,
      feature_columns: selectedFeatures,
      label_output: output,
      group_columns: groupsCompatible,
      unavailable_at_prediction: unavailable.filter((feature) => selectedFeatures.includes(feature)),
      evaluation_provenance: provenance,
    })
  }

  return (
    <section className="setup-page" hidden={!active}>
      <div className="page-heading"><h1>New audit</h1><p>Upload a trained ONNX classifier and the labeled CSV you want to evaluate.</p></div>
      <form onSubmit={submit} className="setup-form">
        <section className="panel setup-inputs">
          <div className="section-heading"><h2>Audit inputs</h2><p>Use numeric, model-ready features. Target and group columns may contain text.</p></div>
          <div className="upload-grid">
            <UploadCard label="Trained model" description="Self-contained ONNX binary classifier." extension=".onnx" name={model?.filename}
              detail={model ? `${slots} input ${slots === 1 ? 'feature' : 'features'}` : undefined} disabled={busy}
              upload={(file) => trackUpload(async () => {
                const uploaded = await api.model(file)
                setModel(uploaded)
                setOutput(uploaded.outputs.find(labelOutput)?.name ?? '')
                setFeatures([])
                setUnavailable([])
              })} />
            <UploadCard label="Reference dataset" description="Labeled CSV for baseline evaluation." extension=".csv" name={evaluation?.filename}
              detail={evaluation ? `${evaluation.rows.toLocaleString()} rows` : undefined} disabled={busy}
              upload={(file) => trackUpload(async () => {
                const uploaded = await api.dataset(file)
                setEvaluation(uploaded)
                setTarget('')
                setFeatures([])
                setGroups([])
                setUnavailable([])
                setProvenance('unknown')
              })} />
            <UploadCard label="Shifted dataset" description="Labeled CSV from another period or environment." extension=".csv" name={shifted?.filename}
              detail={shifted ? `${shifted.rows.toLocaleString()} rows` : undefined} disabled={busy}
              upload={(file) => trackUpload(async () => setShifted(await api.dataset(file)))}
              remove={() => setShifted(undefined)} />
          </div>
          {evaluation && <DatasetPreview dataset={evaluation} />}
        </section>

        {model && evaluation && (
          <section className="panel setup-mapping">
            <div className="section-heading"><h2>Input mapping</h2><p>Match the CSV to the feature order your model expects.</p></div>
            <div className="field-grid setup-model-fields">
              <label>Target column
                <select required value={target} onChange={(event) => {
                  const name = event.currentTarget.value
                  setTarget(name)
                  setFeatures((values) => values.map((value) => value === name ? '' : value))
                }}>
                  <option value="">Choose target</option>
                  {evaluation.columns.map(({ name }) => <option key={name}>{name}</option>)}
                </select>
              </label>
              <label>Predicted label output
                <select required value={output} onChange={(event) => setOutput(event.currentTarget.value)}>
                  <option value="">Choose a label output</option>
                  {outputs.map(({ name }) => <option key={name}>{name}</option>)}
                </select>
              </label>
              <label>Reference data provenance
                <select value={provenance} onChange={(event) => setProvenance(event.currentTarget.value as Provenance)}>
                  <option value="unknown">Unknown</option>
                  <option value="held_out">Held out from training</option>
                  <option value="seen_in_training">Seen during training</option>
                </select>
              </label>
            </div>
            <fieldset className="setup-feature-fields">
              <legend>Model features in order</legend>
              <div className="setup-mapping-status">
                <p className="muted">{selectedFeatures.length} of {slots} mapped</p>
                {numericColumns.length === slots && slots > 0 && target && (
                  <button className="button secondary" type="button" onClick={() => setFeatures(numericColumns.map(({ name }) => name))}>Use CSV column order</button>
                )}
              </div>
              <div className="field-grid">
                {Array.from({ length: slots }, (_, index) => (
                  <label key={index}>Input {index + 1}
                    <select required value={features[index] ?? ''} onChange={(event) => {
                      const selected = event.currentTarget.value
                      setFeatures((values) => Array.from({ length: slots }, (_, position) =>
                        position === index ? selected : values[position] ?? ''))
                    }}>
                      <option value="">Choose feature</option>
                      {numericColumns.map(({ name }) => (
                        <option value={name} key={name} disabled={features.includes(name) && features[index] !== name}>{name}</option>
                      ))}
                    </select>
                  </label>
                ))}
              </div>
            </fieldset>
            {!shiftedCompatible && <p className="inline-error" role="alert">The shifted dataset must contain the target and all mapped feature columns.</p>}
            <details className="preview setup-optional">
              <summary>Optional checks</summary>
              <div className="optional-grid">
                <fieldset>
                  <legend>Group columns</legend>
                  <p className="muted">Compare performance across groups such as regions or customer segments.</p>
                  <div className="setup-check-options">
                    {evaluation.columns.filter(({ name }) => name !== target).map(({ name }) => (
                      <label className="check-field" key={name}><input type="checkbox" checked={groups.includes(name)} onChange={() => setGroups((values) => toggle(values, name))} />{name}</label>
                    ))}
                  </div>
                </fieldset>
                <fieldset>
                  <legend>Features unavailable at prediction time</legend>
                  <p className="muted">Flag inputs that become known after the model makes its prediction. For a prediction made before a call, select the call duration.</p>
                  {selectedFeatures.length === 0 && <p className="muted">Map at least one feature to enable this selection.</p>}
                  <div className="setup-check-options">
                    {selectedFeatures.map((name) => (
                      <label className="check-field" key={name}><input type="checkbox" checked={unavailable.includes(name)} onChange={() => setUnavailable((values) => toggle(values, name))} />{name}</label>
                    ))}
                  </div>
                </fieldset>
              </div>
            </details>
          </section>
        )}
        <div className="form-footer">
          <p className="muted" role="status">{footerMessage}</p>
          <button className="button primary" type="submit" disabled={!ready || busy || uploads > 0}>Run audit <span aria-hidden="true">→</span></button>
        </div>
      </form>
    </section>
  )
}
