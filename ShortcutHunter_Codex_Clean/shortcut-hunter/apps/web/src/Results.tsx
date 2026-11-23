import { useState } from 'react'
import { api, type Check, type CheckId, type Finding, type Metrics, type Results } from './api'
import './report.css'

export const checks: Record<CheckId, { label: string; description: string; mark: string }> = {
  data_leakage: { label: 'Data leakage', description: 'Look for signals that would be unavailable at prediction time.', mark: '↗' },
  shortcut_learning: { label: 'Shortcut learning', description: 'Measure dependence on features that may be unreliable.', mark: '≈' },
  distribution_shift: { label: 'Distribution shift', description: 'Compare performance across supplied evaluation datasets.', mark: '⇄' },
  hidden_failures: { label: 'Hidden failures', description: 'Inspect errors across groups that aggregate scores can hide.', mark: '⊞' },
}

const checkIds = Object.keys(checks) as CheckId[]

const metricNames = {
  balanced_accuracy: 'Balanced accuracy',
  accuracy: 'Accuracy',
  f1_macro: 'Macro F1',
}

const metricKeys = Object.keys(metricNames) as (keyof typeof metricNames)[]
const percent = (value: number | null | undefined) => value == null ? 'Unavailable' : `${(value * 100).toFixed(1)}%`
const points = (value: number | null | undefined) => value == null ? 'Unavailable' : `${value > 0 ? '+' : ''}${value.toFixed(1)} pp`

function MetricStrip({ metrics }: { metrics: Metrics }) {
  return (
    <dl className="report-metrics">
      {metricKeys.map((key) => (
        <div key={key} className={key === 'balanced_accuracy' ? 'report-metric report-metric-primary' : 'report-metric'}>
          <dt>{metricNames[key]}</dt>
          <dd>{percent(metrics[key])}</dd>
        </div>
      ))}
      <div className="report-metric"><dt>Evaluated rows</dt><dd>{metrics.rows.toLocaleString()}</dd></div>
    </dl>
  )
}

function ShiftSummary({ baseline, shifted }: { baseline: Metrics; shifted: Metrics }) {
  const referenceScore = baseline.balanced_accuracy
  const shiftedScore = shifted.balanced_accuracy
  const delta = referenceScore == null || shiftedScore == null ? null : (shiftedScore - referenceScore) * 100

  return (
    <details className="report-shift">
      <summary>
        <span className="report-shift-title">Compare reference and shifted datasets</span>
        <span className="report-shift-scores">
          <span>Reference <strong>{percent(referenceScore)}</strong></span>
          <span>Shifted <strong>{percent(shiftedScore)}</strong></span>
          {delta != null && (
            <span className={delta < 0 ? 'report-negative' : undefined}>
              Change <strong>{points(delta)}</strong>
            </span>
          )}
        </span>
      </summary>
      <Comparison baseline={baseline} comparison={shifted} labels={['Reference', 'Shifted']} />
    </details>
  )
}

function Comparison({ baseline, comparison, labels }: { baseline: Metrics; comparison: Metrics; labels: [string, string] }) {
  return (
    <div className="comparison">
      {metricKeys.map((key) => (
        <div className="comparison-metric" key={key}>
          <h4>{metricNames[key]}</h4>
          {[baseline, comparison].map((metrics, index) => (
            <div className="comparison-row" key={labels[index]}>
              <span>{labels[index]}</span>
              <div className="bar-track" aria-hidden="true">
                <div className={index === 0 ? 'bar' : 'bar comparison-bar'} style={{ width: percent(metrics[key] ?? 0) }} />
              </div>
              <strong>{percent(metrics[key])}</strong>
            </div>
          ))}
        </div>
      ))}
      <p className="muted">Rows evaluated · {labels[0]} {baseline.rows.toLocaleString()} · {labels[1]} {comparison.rows.toLocaleString()}</p>
    </div>
  )
}

function FindingDetail({ finding, checkId }: { finding: Finding; checkId: CheckId }) {
  const labels: [string, string] = checkId === 'distribution_shift'
    ? ['Reference', 'Shifted']
    : checkId === 'hidden_failures' ? ['Complement', 'Subgroup'] : ['Baseline', 'Perturbed']

  return (
    <div className="finding-body">
      <p>{finding.experiment}</p>
      {(finding.feature || finding.cohort) && (
        <dl className="finding-mapping">
          {finding.feature && <div><dt>Feature</dt><dd><code>{finding.feature}</code></dd></div>}
          {finding.cohort && <div><dt>Cohort</dt><dd>{finding.cohort}</dd></div>}
        </dl>
      )}
      {finding.delta_pp != null && <p className="delta">Balanced accuracy change <strong>{points(finding.delta_pp)}</strong></p>}
      {finding.shifted_delta_pp != null && <p className="delta">Perturbation change on shifted data <strong>{points(finding.shifted_delta_pp)}</strong></p>}
      {finding.baseline && finding.comparison && <Comparison baseline={finding.baseline} comparison={finding.comparison} labels={labels} />}
      {finding.caveats.length > 0 && (
        <div className="caveats"><h4>Interpretation</h4><ul>{finding.caveats.map((caveat) => <li key={caveat}>{caveat}</li>)}</ul></div>
      )}
    </div>
  )
}

function CheckEvidence({ check }: { check: Check }) {
  const prevalence = Object.entries(check.class_prevalence_delta_pp ?? {})
  return (
    <>
      {check.sensitivities && check.sensitivities.length > 0 && (
        <details className="preview">
          <summary>Feature sensitivity</summary>
          <div className="table-scroll" tabIndex={0} aria-label="Feature sensitivity" role="region">
            <table>
              <caption>Change in balanced accuracy after permuting each feature</caption>
              <thead><tr><th scope="col">Feature</th><th scope="col">Reference</th><th scope="col">Shifted</th></tr></thead>
              <tbody>{check.sensitivities.map((item) => (
                <tr key={item.feature}><th scope="row">{item.feature}</th><td>{points(item.delta_pp)}</td><td>{points(item.shifted_delta_pp)}</td></tr>
              ))}</tbody>
            </table>
          </div>
        </details>
      )}
      {(check.feature_shifts || prevalence.length > 0) && (
        <details className="preview">
          <summary>Distribution evidence</summary>
          {check.feature_shifts && check.feature_shifts.length > 0 ? (
            <div className="table-scroll" tabIndex={0} aria-label="Feature distribution differences" role="region">
              <table>
                <caption>Features exceeding the distribution distance threshold</caption>
                <thead><tr><th scope="col">Feature</th><th scope="col">KS distance</th></tr></thead>
                <tbody>{check.feature_shifts.map((item) => (
                  <tr key={item.feature}><th scope="row">{item.feature}</th><td>{item.ks_distance.toFixed(3)}</td></tr>
                ))}</tbody>
              </table>
            </div>
          ) : <p>No feature exceeded the distribution distance threshold.</p>}
          {prevalence.length > 0 && (
            <div className="table-scroll distribution-table" tabIndex={0} aria-label="Class prevalence differences" role="region">
              <table>
                <caption>Class prevalence by shifted minus reference dataset</caption>
                <thead><tr><th scope="col">Class</th><th scope="col">Change</th></tr></thead>
                <tbody>{prevalence.map(([label, value]) => (
                  <tr key={label}><th scope="row">{label}</th><td>{points(value)}</td></tr>
                ))}</tbody>
              </table>
            </div>
          )}
        </details>
      )}
    </>
  )
}

function ConfusionMatrix({ metrics }: { metrics: Metrics }) {
  return (
    <div className="table-scroll" tabIndex={0} role="region" aria-label="Baseline confusion matrix">
      <table>
        <caption>Baseline confusion matrix · actual classes in rows, predicted classes in columns</caption>
        <thead><tr><th scope="col">Actual / Predicted</th>{metrics.labels.map((label) => <th scope="col" key={label}>{label}</th>)}</tr></thead>
        <tbody>{metrics.confusion_matrix.map((row, index) => (
          <tr key={metrics.labels[index]}><th scope="row">{metrics.labels[index]}</th>
            {row.map((value, cell) => <td key={metrics.labels[cell]}>{value.toLocaleString()}</td>)}
          </tr>
        ))}</tbody>
      </table>
    </div>
  )
}

function ReportActions({ auditId }: { auditId: string }) {
  const [downloading, setDownloading] = useState(false)
  const [error, setError] = useState('')

  async function download() {
    setDownloading(true)
    setError('')
    try {
      const response = await fetch(api.report(auditId))
      if (!response.ok) throw new Error(`Report export failed (${response.status}).`)
      const url = URL.createObjectURL(await response.blob())
      const anchor = document.createElement('a')
      anchor.href = url
      anchor.download = `shortcuthunter-${auditId}.json`
      document.body.append(anchor)
      anchor.click()
      anchor.remove()
      window.setTimeout(() => URL.revokeObjectURL(url), 0)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Report export failed.')
    } finally {
      setDownloading(false)
    }
  }

  function print() {
    const details = [...document.querySelectorAll<HTMLDetailsElement>('.report details')]
    const closed = details.filter((item) => !item.open)
    const restore = () => closed.forEach((item) => { item.open = false })
    closed.forEach((item) => { item.open = true })
    window.addEventListener('afterprint', restore, { once: true })
    window.print()
  }

  return (
    <div className="report-actions">
      <div className="button-row">
        <button type="button" className="button secondary" onClick={print}>Print report</button>
        <button type="button" className="button primary" onClick={() => void download()} disabled={downloading}>
          {downloading ? 'Exporting…' : 'Download JSON'} <span aria-hidden="true">↓</span>
        </button>
      </div>
      {error && <p role="alert" className="inline-error">{error}</p>}
    </div>
  )
}

export function AuditResults({ results, auditId }: { results: Results; auditId: string }) {
  const covered = checkIds.filter((id) => results.checks[id].status === 'assessed').length

  return (
    <article className="report">
      <header className="page-heading report-heading">
        <div>
          <h1>Audit report</h1>
          <p>{covered} of {checkIds.length} checks assessed</p>
        </div>
        <ReportActions auditId={auditId} />
      </header>
      <section className="panel baseline-panel" aria-labelledby="reference-heading">
        <div className="section-heading"><h2 id="reference-heading">Reference performance</h2></div>
        <MetricStrip metrics={results.baseline} />
        {results.shifted && <ShiftSummary baseline={results.baseline} shifted={results.shifted} />}
        <details className="preview"><summary>Inspect baseline confusion matrix</summary><ConfusionMatrix metrics={results.baseline} /></details>
      </section>

      <div className="report-grid">
        <section aria-labelledby="evidence-heading">
          <div className="section-heading"><h2 id="evidence-heading">Audit evidence</h2></div>
          <div className="check-list">
            {checkIds.map((id) => {
              const check = results.checks[id]
              const assessed = check.status === 'assessed'
              return (
                <section className="panel check-panel" key={id}>
                  <div className="check-heading">
                    <div className="check-icon" aria-hidden="true">{checks[id].mark}</div>
                    <h3>{checks[id].label}</h3>
                    <span className={assessed ? 'status-tag assessed' : 'status-tag'}>{assessed ? 'Assessed' : 'Not assessed'}</span>
                  </div>
                  {check.reason && <p className="report-check-note">{check.reason}</p>}
                  {!assessed && !check.reason && <p className="report-check-note">Required evidence was unavailable.</p>}
                  {assessed && check.findings.length === 0 && <p className="report-check-note">No findings met the documented threshold for this check.</p>}
                  {check.findings.length > 0 && (
                    <div className="report-findings">
                      {check.findings.map((finding, index) => (
                        <details className="finding" key={`${finding.title}-${index}`}>
                          <summary>
                            <span>{finding.title}</span>
                            <span className={`severity ${finding.severity}`}>{finding.severity}</span>
                          </summary>
                          <FindingDetail finding={finding} checkId={id} />
                        </details>
                      ))}
                    </div>
                  )}
                  <CheckEvidence check={check} />
                </section>
              )
            })}
          </div>
        </section>
        <aside className="panel context-panel" aria-labelledby="context-heading">
          <h2 id="context-heading">Audit context</h2>
          <dl>
            <dt>Model SHA-256</dt><dd><code>{results.model.sha256}</code></dd>
            <dt>Target</dt><dd><code>{results.input_mapping.target}</code></dd>
            <dt>Label output</dt><dd><code>{results.input_mapping.label_output}</code></dd>
            <dt>Reference data provenance</dt>
            <dd>{{ held_out: 'Held out from training', seen_in_training: 'Seen during training', unknown: 'Unknown' }[results.input_mapping.evaluation_provenance]}</dd>
            <dt>Experiment seed</dt><dd>{results.input_mapping.seed}</dd>
          </dl>
          <details className="preview"><summary>Feature mapping</summary>
            <ol>{results.input_mapping.feature_columns.map((name) => <li key={name}><code>{name}</code></li>)}</ol>
          </details>
          {results.limitations.length > 0 && (
            <div className="context-limitations"><h3>Limitations</h3><ul>{results.limitations.map((text) => <li key={text}>{text}</li>)}</ul></div>
          )}
        </aside>
      </div>
    </article>
  )
}
