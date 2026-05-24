import { useEffect, useState } from 'react'
import './App.css'

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'

const FIELDS = [
  { key: 'sepal_length', label: 'Sepal length', unit: 'cm', min: 3, max: 8, step: 0.1, default: 5.1 },
  { key: 'sepal_width', label: 'Sepal width', unit: 'cm', min: 2, max: 5, step: 0.1, default: 3.5 },
  { key: 'petal_length', label: 'Petal length', unit: 'cm', min: 1, max: 7, step: 0.1, default: 1.4 },
  { key: 'petal_width', label: 'Petal width', unit: 'cm', min: 0.1, max: 3, step: 0.1, default: 0.2 },
]

const SPECIES_COLORS = {
  setosa: '#7cb87c',
  versicolor: '#c9a8e8',
  virginica: '#6eb5d4',
}

function formatSpecies(name) {
  return name.charAt(0).toUpperCase() + name.slice(1)
}

function IconFlower() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
      <path d="M12 3c-1.5 2.5-4 3.5-4 6a4 4 0 108 0c0-2.5-2.5-3.5-4-6z" strokeLinejoin="round" />
      <path d="M12 14v7M9 18h6" strokeLinecap="round" />
    </svg>
  )
}

function IconSpark() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
      <path d="M12 3l1.8 5.4L19 10l-5.2 1.6L12 17l-1.8-5.4L5 10l5.2-1.6L12 3z" strokeLinejoin="round" />
    </svg>
  )
}

export default function App() {
  const [formData, setFormData] = useState(
    Object.fromEntries(FIELDS.map((f) => [f.key, String(f.default)])),
  )
  const [speciesList, setSpeciesList] = useState([])
  const [result, setResult] = useState(null)
  const [history, setHistory] = useState([])
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)
  const [apiOnline, setApiOnline] = useState(false)

  useEffect(() => {
    async function bootstrap() {
      try {
        const healthRes = await fetch(`${API_URL}/health`)
        setApiOnline(healthRes.ok)

        const response = await fetch(`${API_URL}/species`)
        if (!response.ok) {
          throw new Error('Could not load model. Train the model and start the API first.')
        }
        const data = await response.json()
        setSpeciesList(data.species || [])
      } catch (err) {
        setApiOnline(false)
        setError(err.message)
      }
    }

    bootstrap()
  }, [])

  const updateField = (key, value) => {
    setFormData((prev) => ({ ...prev, [key]: value }))
    setError(null)
    setResult(null)
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const payload = Object.fromEntries(
        FIELDS.map((f) => [f.key, parseFloat(formData[f.key])]),
      )

      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || 'Prediction failed.')
      }

      setResult(data)
      setHistory((prev) => [
        {
          id: Date.now(),
          ...payload,
          species: data.species,
          confidence: data.confidence,
        },
        ...prev.slice(0, 4),
      ])
    } catch (err) {
      setError(err.message || 'Something went wrong. Is the backend running?')
    } finally {
      setLoading(false)
    }
  }

  const speciesColor = SPECIES_COLORS[result?.species] || 'var(--accent)'

  return (
    <div className="app">
      <div className="bg-grid" aria-hidden="true" />
      <div className="bg-glow bg-glow--left" aria-hidden="true" />
      <div className="bg-glow bg-glow--right" aria-hidden="true" />

      <nav className="navbar">
        <div className="brand">
          <span className="brand-icon"><IconFlower /></span>
          <div>
            <span className="brand-name">IrisIQ</span>
            <span className="brand-tag">Flower Species Intelligence</span>
          </div>
        </div>
        <div className={`status-pill ${apiOnline ? 'online' : 'offline'}`}>
          <span className="status-dot" />
          {apiOnline ? 'API Connected' : 'API Offline'}
        </div>
      </nav>

      <main className="layout">
        <section className="hero">
          <div className="hero-badge">
            <IconSpark />
            Powered by scikit-learn
          </div>
          <h1>
            Classify iris flowers
            <em> by measurements</em>
          </h1>
          <p className="hero-copy">
            Enter sepal and petal dimensions to identify the species instantly.
            Trained on your dataset with logistic regression and feature scaling.
          </p>

          <div className="stats-row">
            <article className="stat-card">
              <span className="stat-value">{speciesList.length || '—'}</span>
              <span className="stat-label">Species classes</span>
            </article>
            <article className="stat-card">
              <span className="stat-value">4</span>
              <span className="stat-label">Measurements</span>
            </article>
            <article className="stat-card">
              <span className="stat-value">&lt;1s</span>
              <span className="stat-label">Prediction time</span>
            </article>
          </div>

          {history.length > 0 && (
            <div className="history-panel">
              <h3>Recent predictions</h3>
              <ul>
                {history.map((item) => (
                  <li key={item.id}>
                    <div>
                      <strong>{formatSpecies(item.species)}</strong>
                      <span>
                        S {item.sepal_length}×{item.sepal_width} · P {item.petal_length}×{item.petal_width}
                      </span>
                    </div>
                    {item.confidence != null && (
                      <span className="history-confidence">
                        {(item.confidence * 100).toFixed(1)}%
                      </span>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>

        <section className="panel">
          <div className="panel-header">
            <h2>Flower measurements</h2>
            <p>All values in centimeters, as in the classic Iris dataset.</p>
          </div>

          <form onSubmit={handleSubmit} className="form">
            {FIELDS.map((field) => (
              <div className="field" key={field.key}>
                <label htmlFor={field.key}>{field.label}</label>
                <div className="input-wrap">
                  <input
                    id={field.key}
                    type="number"
                    name={field.key}
                    min={field.min}
                    max={field.max}
                    step={field.step}
                    required
                    value={formData[field.key]}
                    onChange={(e) => updateField(field.key, e.target.value)}
                  />
                  <span className="input-suffix">{field.unit}</span>
                </div>
                <input
                  type="range"
                  className="range"
                  min={field.min}
                  max={field.max}
                  step={field.step}
                  value={formData[field.key]}
                  onChange={(e) => updateField(field.key, e.target.value)}
                />
              </div>
            ))}

            <button type="submit" className="submit-btn" disabled={loading || !apiOnline}>
              {loading ? (
                <>
                  <span className="spinner" />
                  Classifying...
                </>
              ) : (
                'Identify species'
              )}
            </button>
          </form>

          {error && (
            <div className="alert alert--error" role="alert">
              <strong>Unable to classify</strong>
              <p>{error}</p>
            </div>
          )}

          {result?.species && (
            <div className="result-card" aria-live="polite" style={{ '--species-color': speciesColor }}>
              <div className="result-top">
                <span className="result-badge">AI Prediction</span>
                {result.confidence != null && (
                  <span className="result-confidence">
                    {(result.confidence * 100).toFixed(1)}% confidence
                  </span>
                )}
              </div>
              <p className="result-species">{formatSpecies(result.species)}</p>

              {result.probabilities && (
                <div className="probability-bars">
                  {Object.entries(result.probabilities).map(([name, prob]) => (
                    <div className="prob-row" key={name}>
                      <span className="prob-label">{formatSpecies(name)}</span>
                      <div className="prob-track">
                        <div
                          className="prob-fill"
                          style={{
                            width: `${prob * 100}%`,
                            background: SPECIES_COLORS[name] || 'var(--accent)',
                          }}
                        />
                      </div>
                      <span className="prob-value">{(prob * 100).toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
              )}

              <div className="result-tags">
                {FIELDS.map((f) => (
                  <span key={f.key}>
                    {f.label.split(' ')[0][0].toUpperCase()}
                    {f.label.split(' ')[1][0]}: {formData[f.key]}
                  </span>
                ))}
              </div>
            </div>
          )}
        </section>
      </main>

      <footer className="footer">
        <p>Iris Flower Classifier · FastAPI + scikit-learn + React</p>
      </footer>
    </div>
  )
}
