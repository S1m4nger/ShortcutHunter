import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { api, type Audit, type AuditInput, type Scenario } from './api'
import { AuditResults, checks } from './Results'
import { Setup } from './Setup'
import './styles.css'

type Page = 'overview' | 'setup' | 'demo' | 'audit' | 'help'

function Overview({ navigate }: { navigate: (page: Page) => void }) {
  return (
    <>
      <section className="hero">
        <div className="hero-copy">
          <h1>Find the failures your score hides.</h1>
          <p className="hero-description">See which features drive your model’s predictions, how its performance shifts, and where errors concentrate.</p>
          <div className="button-row">
            <button className="button primary" type="button" onClick={() => navigate('setup')}>Audit a trained model</button>
            <button className="button secondary" type="button" onClick={() => navigate('demo')}>Try live demo</button>
          </div>
        </div>
        <section className="hero-workflow" aria-labelledby="workflow-heading">
          <h2 id="workflow-heading">How the audit works</h2>
          <ol className="workflow">
            <li><strong>Upload your inputs</strong><span>An ONNX model and labeled CSV</span></li>
            <li><strong>Run controlled experiments</strong><span>Re-score the same model under different conditions</span></li>
            <li><strong>Review the evidence</strong><span>Compare scores and inspect findings</span></li>
          </ol>
        </section>
      </section>

      <section className="overview-checks">
        <div className="section-heading"><h2>What the audit checks</h2></div>
        <div className="check-grid">
          {Object.values(checks).map(({ label, description }) => (
            <article className="overview-check" key={label}>
              <h3>{label}</h3><p>{description}</p>
            </article>
          ))}
        </div>
      </section>
    </>
  )
}

function Demo({ start, busy }: { start: (id: string) => Promise<void>; busy: boolean }) {
  const [scenarios, setScenarios] = useState<Scenario[]>([])
  const [error, setError] = useState('')
  const [pending, setPending] = useState(true)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    api.scenarios(controller.signal).then((items) => {
      if (!controller.signal.aborted) setScenarios(items)
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : 'Could not load demo scenarios.')
    }).finally(() => {
      if (!controller.signal.aborted) setPending(false)
    })
    return () => controller.abort()
  }, [attempt])

  return (
    <>
      <div className="page-heading"><h1>Live demo</h1><p>Run the audit with a bundled trained model and reproducible synthetic data.</p></div>
      {pending && <div className="panel" role="status">Loading demo scenarios…</div>}
      {error && <div className="panel error-panel" role="alert"><p>{error}</p><button className="button secondary" type="button" onClick={() => {
        setError('')
        setPending(true)
        setAttempt((value) => value + 1)
      }}>Retry</button></div>}
      {!pending && !error && scenarios.length === 0 && <div className="panel">No demo scenarios are installed.</div>}
      <div className="demo-grid">
        {scenarios.map((scenario) => (
          <section className="panel demo-card" key={scenario.id}>
            <div><h2>{scenario.title}</h2><p>{scenario.description}</p></div>
            <button className="button primary" type="button" disabled={busy} onClick={() => void start(scenario.id)}>Run {scenario.title}</button>
          </section>
        ))}
      </div>
    </>
  )
}

function Help() {
  return (
    <>
      <div className="page-heading"><h1>Audit guide</h1><p>Choose the right inputs and interpret the evidence.</p></div>
      <div className="help-grid">
        <section className="panel"><h2>Prepare your data</h2><p>Upload a self-contained ONNX binary classifier and a labeled CSV. Enter features in the same order the model expects, with any training-time preprocessing already applied. Use evaluation rows held out from training when possible.</p></section>
        <section className="panel"><h2>Improve coverage</h2><p>Supply another labeled CSV with the same target and features to check shift. Choose categorical group columns to check subgroup errors. Mark features that become available after a prediction to strengthen leakage evidence.</p></section>
        <section className="panel"><h2>Interpret findings</h2><p>Scores describe performance on these datasets and experiments. Feature sensitivity indicates reliance, and group differences describe observed errors. Inspect evidence, sample counts and limitations before drawing conclusions.</p></section>
      </div>
    </>
  )
}

function AuditProgress({ audit, retry, error, navigate }: { audit: Audit; retry: () => void; error: string; navigate: (page: Page) => void }) {
  const complete = audit.status === 'completed'
  if (complete && audit.results) return <AuditResults results={audit.results} auditId={audit.audit_id} />

  const failed = audit.status === 'failed' || audit.status === 'timed_out'
  return (
    <>
      <div className="page-heading"><h1>{audit.status === 'timed_out' ? 'Audit timed out' : failed ? 'Audit failed' : 'Running audit'}</h1><p>Audit ID <code>{audit.audit_id}</code></p></div>
      <section className={failed || error ? 'panel error-panel' : 'panel progress-panel'}>
        {failed ? (
          <>
            <p role="alert">{audit.error?.message ?? 'The audit did not finish. Check your inputs and try again.'}</p>
            {audit.error?.request_id && <p>Request ID <code>{audit.error.request_id}</code></p>}
            <button className="button secondary" type="button" onClick={() => navigate('setup')}>Return to inputs</button>
          </>
        ) : (
          <>
            <label htmlFor="audit-progress">{audit.status === 'queued' ? 'Waiting to start' : 'Scoring and checking the model'}</label>
            <progress id="audit-progress" max={100} value={audit.progress}>{audit.progress}%</progress>
            {error && <div role="alert"><p>{error}</p><button className="button secondary" type="button" onClick={retry}>Retry status check</button></div>}
          </>
        )}
      </section>
    </>
  )
}

function App() {
  const [page, setPage] = useState<Page>('overview')
  const [audit, setAudit] = useState<Audit>()
  const [pollingError, setPollingError] = useState('')
  const [startError, setStartError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const [starting, setStarting] = useState(false)
  const auditId = audit?.audit_id
  const main = useRef<HTMLElement>(null)

  useEffect(() => {
    if (!auditId) return
    const controller = new AbortController()
    let timeout: number | undefined
    let delay = 400
    let failures = 0

    async function poll(id: string) {
      try {
        const status = await api.audit(id, controller.signal)
        if (controller.signal.aborted) return
        setAudit(status)
        failures = 0
        setPollingError('')
        if (status.status !== 'queued' && status.status !== 'running') return
      } catch (reason) {
        if (controller.signal.aborted) return
        failures += 1
        if (failures >= 3) {
          setPollingError(reason instanceof Error ? reason.message : 'Could not check audit status.')
          return
        }
      }
      timeout = window.setTimeout(() => void poll(id), delay)
      delay = Math.min(Math.round(delay * 1.4), 2000)
    }

    void poll(auditId)
    return () => {
      controller.abort()
      window.clearTimeout(timeout)
    }
  }, [auditId, attempt])

  function navigate(next: Page) {
    setStartError('')
    if (page !== next) {
      setPage(next)
      window.scrollTo(0, 0)
      window.requestAnimationFrame(() => main.current?.focus())
    }
  }

  async function start(input: AuditInput | { scenario_id: string }) {
    setStarting(true)
    setStartError('')
    try {
      const job = await api.start(input)
      setPollingError('')
      setAudit({ ...job, progress: 0 })
      navigate('audit')
    } catch (reason) {
      setStartError(reason instanceof Error ? reason.message : 'Could not start the audit.')
    } finally {
      setStarting(false)
    }
  }

  const navigation: { page: Page; label: string }[] = [
    { page: 'overview', label: 'Overview' },
    { page: 'setup', label: 'New audit' },
    { page: 'demo', label: 'Live demo' },
    ...(audit ? [{ page: 'audit' as const, label: 'Current audit' }] : []),
    { page: 'help', label: 'Audit guide' },
  ]

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">Skip to content</a>
      <aside className="sidebar">
        <button className="brand" type="button" onClick={() => navigate('overview')}>
          <span className="brand-mark" aria-hidden="true"><span /></span><span>Shortcut<strong>Hunter</strong></span>
        </button>
        <nav aria-label="Main navigation">
          {navigation.map(({ page: target, label }) => (
            <button type="button" key={target} onClick={() => navigate(target)} aria-current={page === target ? 'page' : undefined}>
              {label}
            </button>
          ))}
        </nav>
        <p className="sidebar-footer">Local CPU evaluation</p>
      </aside>
      <main id="main-content" className="main" tabIndex={-1} ref={main}>
        {startError && <div className="panel error-panel start-error" role="alert">{startError}</div>}
        {page === 'overview' && <Overview navigate={navigate} />}
        <Setup start={start} busy={starting} active={page === 'setup'} />
        {page === 'demo' && <Demo busy={starting} start={(id) => start({ scenario_id: id })} />}
        {page === 'audit' && audit && <AuditProgress audit={audit} error={pollingError} retry={() => {
          setPollingError('')
          setAttempt((value) => value + 1)
        }} navigate={navigate} />}
        {page === 'help' && <Help />}
      </main>
    </div>
  )
}

const root = document.getElementById('root')
if (root) createRoot(root).render(<App />)
