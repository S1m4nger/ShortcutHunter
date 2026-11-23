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
type Metric = keyof typeof metricNames
type Sensitivities = NonNullable<Check['sensitivities']>
const percent = (value: number | null | undefined) => value == null ? 'Unavailable' : `${(value * 100).toFixed(1)}%`
const signedPoints = new Intl.NumberFormat('en', { maximumFractionDigits: 2, signDisplay: 'exceptZero' })
const points = (value: number | null | undefined) => value == null ? 'Unavailable' : `${signedPoints.format(value)} pp`

function MetricStrip({ metrics, showBalanced }: { metrics: Metrics; showBalanced: boolean }) {
  return (
    <dl className="report-metrics">
      {metricKeys.filter((key) => showBalanced || key !== 'balanced_accuracy').map((key) => (
        <div key={key} className={key === 'balanced_accuracy' ? 'report-metric report-metric-primary' : 'report-metric'}>
          <dt>{metricNames[key]}</dt>
          <dd>{percent(metrics[key])}</dd>
        </div>
      ))}
      <div className="report-metric"><dt>Evaluated rows</dt><dd>{metrics.rows.toLocaleString()}</dd></div>
    </dl>
  )
}

function ScoreBars({ baseline, comparison, labels, metric }: {
  baseline: Metrics
  comparison: Metrics
  labels: [string, string]
  metric: Metric
}) {
  return (
    <div className="score-bars">
      {[baseline, comparison].map((scores, index) => (
        <div className="comparison-row" key={labels[index]}>
          <span>{labels[index]}</span>
          <div className="bar-track" aria-hidden="true">
            {scores[metric] != null &&
              <div className={index === 0 ? 'bar' : 'bar comparison-bar'} style={{ width: `${scores[metric] * 100}%` }} />}
          </div>
          <strong>{percent(scores[metric])}</strong>
        </div>
      ))}
      <div className="score-axis" aria-hidden="true"><span>0%</span><span>50%</span><span>100%</span></div>
    </div>
  )
}

function ShiftSummary({ baseline, shifted }: { baseline: Metrics; shifted: Metrics }) {
  const referenceScore = baseline.balanced_accuracy
  const shiftedScore = shifted.balanced_accuracy
  const delta = referenceScore == null || shiftedScore == null ? null : (shiftedScore - referenceScore) * 100

  return (
    <div className="report-shift">
      <figure className="shift-figure">
        <figcaption>
          <strong>Balanced accuracy by dataset</strong>
          {delta != null && <span className={delta < 0 ? 'report-negative' : undefined}>Change <strong>{points(delta)}</strong></span>}
        </figcaption>
        <ScoreBars baseline={baseline} comparison={shifted} labels={['Reference', 'Shifted']} metric="balanced_accuracy" />
        <p className="chart-caption">Rows evaluated: {baseline.rows.toLocaleString()} reference, {shifted.rows.toLocaleString()} shifted</p>
      </figure>
      <details className="preview">
        <summary>Compare other metrics</summary>
        <Comparison baseline={baseline} comparison={shifted} labels={['Reference', 'Shifted']} includeBalanced={false} />
      </details>
    </div>
  )
}

function Comparison({ baseline, comparison, labels, includeBalanced = true }: {
  baseline: Metrics
  comparison: Metrics
  labels: [string, string]
  includeBalanced?: boolean
}) {
  return (
    <div className="comparison">
      {metricKeys.filter((key) => includeBalanced || key !== 'balanced_accuracy').map((key) => (
        <div className="comparison-metric" key={key}>
          <h4>{metricNames[key]}</h4>
          <ScoreBars baseline={baseline} comparison={comparison} labels={labels} metric={key} />
        </div>
      ))}
      {includeBalanced && <p className="chart-caption">Rows evaluated: {baseline.rows.toLocaleString()} {labels[0].toLowerCase()}, {comparison.rows.toLocaleString()} {labels[1].toLowerCase()}</p>}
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

const sensitivityMagnitude = (item: Sensitivities[number]) =>
  Math.max(Math.abs(item.delta_pp), Math.abs(item.shifted_delta_pp ?? 0))

function FeatureSensitivity({ items }: { items: Sensitivities }) {
  const ordered = [...items].sort((a, b) => sensitivityMagnitude(b) - sensitivityMagnitude(a))
  const featured = ordered.slice(0, 6)
  const limit = Math.ceil(sensitivityMagnitude(ordered[0]) / 5) * 5 || 1
  const hasShifted = items.some((item) => item.shifted_delta_pp != null)

  return (
    <details className="preview">
      <summary>Feature sensitivity</summary>
      <figure className="sensitivity-chart">
        <figcaption>Change in balanced accuracy after shuffling one feature</figcaption>
        <div className="sensitivity-axis" aria-hidden="true">
          <span>{points(-limit)}</span><span>0</span><span>{points(limit)}</span>
        </div>
        <ul className="sensitivity-list">
          {featured.map((item) => (
            <li key={item.feature}>
              <strong><code>{item.feature}</code></strong>
              {(hasShifted ? [item.delta_pp, item.shifted_delta_pp] : [item.delta_pp]).map((value, index) => {
                const label = index === 0 ? 'Reference' : 'Shifted'
                return (
                  <div className="sensitivity-row" key={label}>
                    <span>{label}</span>
                    <div className="sensitivity-track" aria-hidden="true">
                      {value != null && <span className={value < 0 ? 'sensitivity-loss' : undefined}
                        style={{ width: `${50 * Math.abs(value) / limit}%`, left: `${50 + 50 * Math.min(0, value) / limit}%` }} />}
                    </div>
                    <strong>{points(value)}</strong>
                  </div>
                )
              })}
            </li>
          ))}
        </ul>
      </figure>
      {items.length > featured.length && (
        <details className="preview">
          <summary>All {items.length} feature values</summary>
          <div className="table-scroll" tabIndex={0} aria-label="All feature values" role="region">
            <table>
              <caption>Balanced accuracy change in percentage points</caption>
              <thead><tr><th scope="col">Feature</th><th scope="col">Reference</th>{hasShifted && <th scope="col">Shifted</th>}</tr></thead>
              <tbody>{ordered.map((item) => (
                <tr key={item.feature}><th scope="row">{item.feature}</th><td>{points(item.delta_pp)}</td>{hasShifted && <td>{points(item.shifted_delta_pp)}</td>}</tr>
              ))}</tbody>
            </table>
          </div>
        </details>
      )}
    </details>
  )
}

function CheckEvidence({ check }: { check: Check }) {
  const prevalence = Object.entries(check.class_prevalence_delta_pp ?? {})
  return (
    <>
      {check.sensitivities && check.sensitivities.length > 0 && (
        <FeatureSensitivity items={check.sensitivities} />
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
        <div className="section-heading"><h2 id="reference-heading">Model performance</h2></div>
        {results.shifted && <ShiftSummary baseline={results.baseline} shifted={results.shifted} />}
        {results.shifted && <h3 className="reference-metrics-heading">Reference metrics</h3>}
        <MetricStrip metrics={results.baseline} showBalanced={!results.shifted} />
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
                <section className="check-panel" key={id}>
                  <div className="check-heading">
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
