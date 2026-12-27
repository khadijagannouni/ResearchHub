import Dashboard from './WorkspaceWithAssistant'

import LandingPage, {
  FieldArt,
  useResearchRoute,
} from './Landing'

// ResearchHub public experience
import { useEffect, useState } from 'react'
import type { FormEvent } from 'react'

import {
  api,
  ApiError,
  getToken,
  saveToken,
  clearToken,
  errorMessage,
} from './api'

import type {
  User,
  ResearchDomain,
} from './api'


function Brand() {
  return (
    <div className="brand">
      <div className="brand-icon" aria-hidden="true">
        <svg viewBox="0 0 32 32" fill="none">
          <path
            d="M16 8C12 4 6 5 3 6v19c5-2 9-1 13 2
               4-3 8-4 13-2V6c-3-1-9-2-13 2Z"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinejoin="round"
          />
          <path
            d="M16 8v19M7 11l5 2M7 16l5 2M20 13l5-2M20 18l5-2"
            stroke="currentColor"
            strokeWidth="1.5"
            strokeLinecap="round"
          />
        </svg>
      </div>
      <span>ResearchHub<span className="brand-dot">.</span></span>
    </div>
  )
}


function ErrorNotice({ message }: { message: string }) {
  if (!message) return null

  return (
    <div className="error-notice" role="alert">
      {message}
    </div>
  )
}


function LoadingScreen({ message }: { message: string }) {
  return (
    <main className="center-screen">
      <Brand />
      <div className="spinner" aria-hidden="true" />
      <p role="status">{message}</p>
    </main>
  )
}


function AuthPage({
  onAuthenticated,
  onBack,
}: {
  onAuthenticated: (user: User) => void
  onBack: () => void
}) {
  const [mode, setMode] =
    useState<'login' | 'register'>('login')

  const [name, setName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const registering = mode === 'register'

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    setError('')
    setBusy(true)

    try {
      const result = registering
        ? await api.register(email.trim(), name.trim(), password)
        : await api.login(email.trim(), password)

      saveToken(result.access_token)

      setPassword('')
      onAuthenticated(result.user)
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  function switchMode() {
    setMode(registering ? 'login' : 'register')
    setPassword('')
    setShowPassword(false)
    setError('')
  }

  return (
    <main className="auth-layout">
      <section className="auth-story">
        <Brand />

        <div className="story-content">
          <span className="eyebrow light">
            SCIENTIFIC LITERATURE & DISCOVERY
          </span>

          <h1>
            Explore the literature.
            <em>Find the connections.</em>
          </h1>

          <p>
            Discover scientific publications that match your
            interests. Explore new ideas, organize your reading
            and understand why every paper is recommended.
          </p>

          <div className="auth-field"><FieldArt /></div>
        </div>

        <div className="story-stats">
          <div>
            <strong>16,980</strong>
            <span>Publications</span>
          </div>
          <div>
            <strong>33</strong>
            <span>Research topics</span>
          </div>
          <div>
            <strong>4</strong>
            <span>Ranking modes</span>
          </div>
        </div>

        <p className="story-footer">
          An academic research platform.
        </p>
      </section>

      <section className="auth-form-side">
        <div className="mobile-brand"><Brand /></div>

        <div className="auth-form-wrapper">

          <button
            type="button"
            className="auth-back"
            onClick={onBack}
            disabled={busy}
          >
            <svg
              viewBox="0 0 24 24"
              fill="none"
              aria-hidden="true"
            >
              <path
                d="M20 12H5m6-6-6 6 6 6"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>

            Back to ResearchHub
          </button>

          <span className="eyebrow">
            {registering ? 'GET STARTED' : 'WELCOME BACK'}
          </span>

          <h2>
            {registering ? 'Create your account.' : 'Welcome back.'}
          </h2>

          <p className="muted">
            {registering
              ? 'Create your personal research workspace.'
              : 'Sign in to continue exploring your research.'}
          </p>

          <form className="auth-form" onSubmit={submit}>
            {registering && (
              <label>
                Full name
                <input
                  value={name}
                  onChange={event => setName(event.target.value)}
                  placeholder="Your full name"
                  autoComplete="name"
                  maxLength={200}
                  required
                />
              </label>
            )}

            <label>
              Email address
              <input
                type="email"
                value={email}
                onChange={event => setEmail(event.target.value)}
                placeholder="you@university.edu"
                autoComplete="email"
                maxLength={320}
                required
              />
            </label>

            <label>
              Password
              <div className="password-field">
                <input
                  type={showPassword ? 'text' : 'password'}
                  value={password}
                  onChange={event => setPassword(event.target.value)}
                  placeholder="Enter your password"
                  autoComplete={
                    registering ? 'new-password' : 'current-password'
                  }
                  minLength={registering ? 12 : undefined}
                  maxLength={128}
                  required
                />

                <button
                  type="button"
                  className="text-button"
                  onClick={() => setShowPassword(!showPassword)}
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                >
                  {showPassword ? 'Hide' : 'Show'}
                </button>
              </div>

              {registering && (
                <small>Use at least 12 characters.</small>
              )}
            </label>

            <ErrorNotice message={error} />

            <button className="primary-button" disabled={busy}>
              {busy
                ? 'Please wait…'
                : registering
                  ? 'Create my account'
                  : 'Sign in'}
              {!busy && <span aria-hidden="true">→</span>}
            </button>
          </form>

          <div className="auth-switch">
            {registering
              ? 'Already have an account?'
              : 'New to ResearchHub?'}

            <button
              className="text-button"
              onClick={switchMode}
              disabled={busy}
            >
              {registering ? 'Sign in' : 'Create an account'}
            </button>
          </div>

          <div className="privacy-note">
            Your interests shape your recommendations.
            Your workspace belongs to you.
          </div>
        </div>

        <footer className="auth-footer">
          ResearchHub · Academic research project
        </footer>
      </section>
    </main>
  )
}


function OnboardingPage({
  user,
  editing,
  onComplete,
  onCancel,
  onLogout,
}: {
  user: User
  editing: boolean
  onComplete: () => void
  onCancel: () => void
  onLogout: () => Promise<void>
}) {
  const [domains, setDomains] = useState<ResearchDomain[]>([])
  const [selected, setSelected] = useState<string[]>([])
  const [custom, setCustom] = useState('')
  const [search, setSearch] = useState('')
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true

    Promise.all([api.topics(), api.interests()])
      .then(([topics, profile]) => {
        if (!active) return

        setDomains(topics)
        setSelected(profile.interests)
      })
      .catch(err => {
        if (active) setError(errorMessage(err))
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => { active = false }
  }, [])

  function isSelected(topic: string) {
    return selected.some(
      item => item.toLowerCase() === topic.toLowerCase()
    )
  }

  function toggleTopic(topic: string) {
    setSelected(previous => {
      const exists = previous.some(
        item => item.toLowerCase() === topic.toLowerCase()
      )

      if (exists) {
        return previous.filter(
          item => item.toLowerCase() !== topic.toLowerCase()
        )
      }

      if (previous.length >= 50) return previous

      return [...previous, topic]
    })
  }

  function addCustom(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    const value = custom.trim().replace(/\s+/g, ' ')

    if (!value || isSelected(value)) return

    if (selected.length >= 50) {
      setError('You can select up to 50 interests.')
      return
    }

    setSelected(previous => [...previous, value])
    setCustom('')
    setError('')
  }

  async function complete(skip = false) {
    setBusy(true)
    setError('')

    try {
      await api.updateInterests(skip ? [] : selected, skip)
      onComplete()
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  async function logout() {
    try {
      await onLogout()
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  const filteredDomains = domains
    .map(domain => ({
      ...domain,
      topics: domain.topics.filter(topic =>
        `${domain.domain} ${topic}`
          .toLowerCase()
          .includes(search.toLowerCase())
      ),
    }))
    .filter(domain => domain.topics.length > 0)

  return (
    <div className="onboarding-page">
      <header className="topbar">
        <Brand />

        <div className="topbar-actions">
          {editing && (
            <button className="text-button" onClick={onCancel}>
              Back to dashboard
            </button>
          )}

          <button className="secondary-button" onClick={logout}>
            Sign out
          </button>
        </div>
      </header>

      <main className="onboarding-content">
        {!editing && (
          <div className="steps">
            <span className="step completed">✓ Account created</span>
            <span className="step-line" />
            <span className="step active">02 Research interests</span>
          </div>
        )}

        <div className="onboarding-heading">
          <span className="eyebrow">
            {editing ? 'YOUR PREFERENCES' : 'PERSONALIZE YOUR EXPERIENCE'}
          </span>

          <h1>Choose your research interests.</h1>

          <p>
            {user.full_name.split(' ')[0]}, tell us what you're interested
            in. Your choices will help ResearchHub discover the right
            publications for you.
          </p>
        </div>

        <ErrorNotice message={error} />

        <div className="onboarding-grid">
          <section className="topics-panel">
            <label className="topic-search">
              Find a research topic
              <input
                value={search}
                onChange={event => setSearch(event.target.value)}
                placeholder="Search research topics…"
              />
            </label>

            {loading && <p role="status">Loading research topics…</p>}

            {!loading && !filteredDomains.length && (
              <p className="muted">
                No matching topics. You can add a custom interest.
              </p>
            )}

            {filteredDomains.map(domain => (
              <div className="domain-section" key={domain.domain}>
                <h3>{domain.domain}</h3>

                <div className="chips">
                  {domain.topics.map(topic => (
                    <button
                      key={topic}
                      type="button"
                      className={`chip ${isSelected(topic) ? 'chosen' : ''}`}
                      aria-pressed={isSelected(topic)}
                      disabled={busy}
                      onClick={() => toggleTopic(topic)}
                    >
                      <span aria-hidden="true">
                        {isSelected(topic) ? '✓' : '+'}
                      </span>
                      {topic}
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </section>

          <aside className="selection-panel">
            <span className="eyebrow">YOUR RESEARCH PROFILE</span>

            <div className="selection-count">{selected.length}</div>

            <h2>Selected interests</h2>

            <p className="muted">
              Choose the subjects you would like to explore.
              You can change them anytime.
            </p>

            <div className="selected-list">
              {selected.map(topic => (
                <button
                  className="selected-chip"
                  key={topic}
                  disabled={busy}
                  aria-label={`Remove ${topic}`}
                  onClick={() => toggleTopic(topic)}
                >
                  {topic} <span aria-hidden="true">×</span>
                </button>
              ))}

              {!selected.length && (
                <span className="muted">No interests selected yet.</span>
              )}
            </div>

            <form className="custom-form" onSubmit={addCustom}>
              <label htmlFor="custom-interest">Add your own interest</label>

              <div className="custom-field">
                <input
                  id="custom-interest"
                  value={custom}
                  maxLength={300}
                  onChange={event => setCustom(event.target.value)}
                  placeholder="e.g. Explainable AI"
                />

                <button
                  className="secondary-button"
                  disabled={busy || !custom.trim()}
                >
                  Add
                </button>
              </div>
            </form>

            <button
              className="primary-button"
              disabled={busy || loading || !selected.length}
              onClick={() => complete()}
            >
              {busy
                ? 'Saving…'
                : editing ? 'Save preferences' : 'Continue to dashboard'}
              <span aria-hidden="true">→</span>
            </button>

            {!editing && (
              <button
                className="skip-button"
                disabled={busy || loading}
                onClick={() => complete(true)}
              >
                Skip for now
              </button>
            )}

            {editing && !selected.length && (
              <button
                className="skip-button"
                disabled={busy || loading}
                onClick={() => complete(true)}
              >
                Save without interests
              </button>
            )}

            <p className="small-note">
              Without interests or reading history, recommendations
              are based on historical publication popularity.
            </p>
          </aside>
        </div>
      </main>
    </div>
  )
}


export default function App() {
  const [user, setUser] = useState<User | null>(null)
  const [loading, setLoading] = useState(true)
  const [startupError, setStartupError] = useState('')
  const [editing, setEditing] = useState(false)

  const { path, navigate } = useResearchRoute()

  useEffect(() => {
    if (loading || startupError) return

    if (user) {
      navigate('/app', true)
      document.title = 'ResearchHub — Research workspace'
    } else if (path === '/app') {
      navigate('/auth', true)
      document.title = 'ResearchHub — Sign in'
    } else if (path === '/auth') {
      document.title = 'ResearchHub — Sign in'
    } else if (path !== '/') {
      navigate('/', true)
    }
  }, [user, loading, startupError, path, navigate])


  useEffect(() => {
    let active = true

    if (!getToken()) {
      setLoading(false)
      return
    }

    api.me()
      .then(account => {
        if (active) setUser(account)
      })
      .catch(err => {
        if (!active) return

        if (err instanceof ApiError && err.status === 401) {
          clearToken()
        } else {
          setStartupError(errorMessage(err))
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => { active = false }
  }, [])

  async function logout() {
    try {
      await api.logout()
    } catch (err) {
      if (!(err instanceof ApiError && err.status === 401)) {
        throw err
      }
    }

    clearToken()
    setUser(null)
    setEditing(false)
  }

  function finishOnboarding() {
    setUser(previous =>
      previous ? { ...previous, onboarding_completed: true } : null
    )
    setEditing(false)
  }

  if (loading) {
    return <LoadingScreen message="Preparing your workspace…" />
  }

  if (startupError) {
    return (
      <main className="center-screen">
        <Brand />
        <ErrorNotice message={startupError} />
        <button
          className="primary-button"
          onClick={() => window.location.reload()}
        >
          Retry connection
        </button>
        <button
          className="text-button"
          onClick={() => {
            clearToken()
            setStartupError('')
          }}
        >
          Return to sign in
        </button>
      </main>
    )
  }

  if (!user) {
    if (path === '/auth' || path === '/app') {
      return (
        <AuthPage
          onAuthenticated={setUser}
          onBack={() => navigate('/')}
        />
      )
    }

    return (
      <LandingPage
        onEnter={() => navigate('/auth')}
      />
    )
  }

  if (!user.onboarding_completed || editing) {
    return (
      <OnboardingPage
        user={user}
        editing={editing}
        onComplete={finishOnboarding}
        onCancel={() => setEditing(false)}
        onLogout={logout}
      />
    )
  }

  return (
    <Dashboard
      user={user}
      onEdit={() => setEditing(true)}
      onLogout={logout}
      onExpired={() => {
        clearToken()
        setUser(null)
        setEditing(false)
      }}
    />
  )
}
