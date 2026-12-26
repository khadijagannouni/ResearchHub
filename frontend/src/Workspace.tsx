import PublicationAccess from './PublicationAccess'
import TopicExplorer from './TopicExplorer'
import type { TopicFilter } from './TopicExplorer'
// ResearchHub taxonomy integration

import {
  useCallback,
  useEffect,
  useRef,
  useState,
} from 'react'

import type {
  FormEvent,
  ReactNode,
} from 'react'

import {
  api,
  ApiError,
  errorMessage,
} from './api'

import type {
  User,
  Recommendation,
} from './api'

import {
  workspaceApi,
} from './workspaceApi'

import type {
  Paper,
  LibraryState,
  LibraryAction,
  LibraryStatus,
  Strategy,
} from './workspaceApi'

import { FieldArt } from './Landing'


/* =========================================
   ICONS
   ========================================= */

type IconName =
  'home' | 'search' | 'library' | 'settings' |
  'logout' | 'arrow' | 'bookmark' | 'check' |
  'book' | 'refresh' | 'close' | 'left' |
  'right' | 'layers' | 'chart' | 'filter' |
  'menu' | 'network' | 'file' | 'info'

function Icon({
  name,
  size = 19,
}: {
  name: IconName
  size?: number
}) {
  const paths: Record<IconName, ReactNode> = {
    home: <>
      <path d="m3 10 9-7 9 7v10H3Z" />
      <path d="M9 20v-7h6v7" />
    </>,
    search: <>
      <circle cx="10.5" cy="10.5" r="6.5" />
      <path d="m16 16 4 4" />
    </>,
    library: <>
      <rect x="3" y="4" width="4" height="16" rx="1" />
      <rect x="10" y="4" width="4" height="16" rx="1" />
      <path d="m17 5 4 14" />
    </>,
    settings: <>
      <path d="M4 7h16M4 17h16" />
      <circle cx="9" cy="7" r="3" fill="currentColor" stroke="none" />
      <circle cx="15" cy="17" r="3" fill="currentColor" stroke="none" />
    </>,
    logout: <>
      <path d="M10 4H4v16h6M10 12h11m-4-4 4 4-4 4" />
    </>,
    arrow: <path d="M4 12h15m-6-6 6 6-6 6" />,
    bookmark: <path d="M6 3h12v18l-6-4-6 4Z" />,
    check: <path d="m5 12 4 4L19 6" />,
    book: <>
      <path d="M12 6C8 3 5 4 2 5v15c4-2 7-1 10 1 3-2 6-3 10-1V5c-3-1-6-2-10 1Z" />
      <path d="M12 6v15" />
    </>,
    refresh: <>
      <path d="M20 8a8 8 0 1 0 0 8M20 3v5h-5" />
    </>,
    close: <path d="m6 6 12 12M18 6 6 18" />,
    left: <path d="m15 5-7 7 7 7" />,
    right: <path d="m9 5 7 7-7 7" />,
    layers: <>
      <path d="m12 3 10 5-10 5L2 8Z" />
      <path d="m2 12 10 5 10-5M2 16l10 5 10-5" />
    </>,
    chart: <path d="M3 3v18h18M7 16v-4m5 4V7m5 9v-7" />,
    filter: <path d="M3 5h18l-7 8v6l-4 2v-8Z" />,
    menu: <path d="M4 6h16M4 12h16M4 18h16" />,
    network: <>
      <circle cx="12" cy="5" r="3" />
      <circle cx="5" cy="18" r="3" />
      <circle cx="19" cy="18" r="3" />
      <path d="m10 8-4 7m8-7 4 7M8 18h8" />
    </>,
    file: <>
      <path d="M5 3h9l5 5v13H5Z" />
      <path d="M14 3v6h5M8 13h8M8 17h8" />
    </>,
    info: <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 11v5M12 7h.01" />
    </>,
  }

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {paths[name]}
    </svg>
  )
}


/* =========================================
   ASYNCHRONOUS API STATE
   ========================================= */

function useResource<T>(
  loader: () => Promise<T>,
  onExpired: () => void,
) {
  const [data, setData] = useState<T | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let active = true

    setLoading(true)
    setData(null)
    setError('')

    loader()
      .then(result => {
        if (active) setData(result)
      })
      .catch(err => {
        if (!active) return

        if (
          err instanceof ApiError &&
          err.status === 401
        ) {
          onExpired()
          return
        }

        setError(errorMessage(err))
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => { active = false }

  }, [loader, attempt, onExpired])

  return {
    data,
    setData,
    loading,
    error,
    reload: () => setAttempt(previous => previous + 1),
  }
}


function ResourceNotice({
  loading,
  error,
  retry,
}: {
  loading: boolean
  error: string
  retry?: () => void
}) {
  if (loading) {
    return (
      <div className="ws-loading" role="status">
        <div className="spinner" />
        Loading your research workspace…
      </div>
    )
  }

  if (error) {
    return (
      <div className="ws-error" role="alert">
        <Icon name="info" />
        <div>{error}</div>

        {retry && (
          <button
            className="ws-button"
            onClick={retry}
          >
            Try again
          </button>
        )}
      </div>
    )
  }

  return null
}


function EmptyState({
  title,
  description,
  action,
}: {
  title: string
  description: string
  action?: ReactNode
}) {
  return (
    <div className="ws-empty">
      <div className="ws-empty-icon">
        <Icon name="book" size={28} />
      </div>

      <h3>{title}</h3>
      <p>{description}</p>

      {action}
    </div>
  )
}


/* =========================================
   EXPLAINABILITY COMPONENT
   ========================================= */

const modelDescriptions: Record<string, string> = {
  'TF-IDF':
    'Scientific vocabulary shared with your research profile.',
  'KNN':
    'Relationships between historically selected publications.',
  'ALS':
    'Learned patterns in historical research preferences.',
  'SciBERT':
    'Semantic relationships between scientific publications.',
}

const modelColors: Record<string, string> = {
  'TF-IDF': '#9aaf92',
  'KNN': '#285343',
  'ALS': '#638e78',
  'SciBERT': '#8199a4',
}

function Explanation({
  paper,
}: {
  paper: Recommendation
}) {
  const components =
    paper.explanation.model_contributions.filter(
      item =>
        item.weighted_contribution > 0 &&
        Number.isFinite(item.contribution_percentage)
    )

  const [activeModel, setActiveModel] = useState('')

  const active = components.find(
    item => item.model === activeModel
  ) ?? components[0]

  const chartTotal = components.reduce(
    (sum, item) => sum + item.contribution_percentage,
    0
  )

  let angle = 0

  const gradient = components.map(item => {
    const start = angle

    angle += chartTotal > 0
      ? item.contribution_percentage / chartTotal * 360
      : 0

    return `${modelColors[item.model] ?? '#9aaf92'} ${start}deg ${angle}deg`
  }).join(', ')

  return (
    <details className="ws-explanation">
      <summary>
        <span>
          <Icon name="chart" size={17} />
          Recommendation evidence
        </span>

        <Icon name="right" size={15} />
      </summary>

      <div className="ws-explanation-body">

        <p className="ws-explanation-summary">
          {paper.explanation.summary}
        </p>

        {paper.explanation.reasons.map((reason, index) => (
          <div
            className="ws-reason"
            key={`${reason.type}-${index}`}
          >
            <strong>{reason.title}</strong>
            <p>{reason.text}</p>
          </div>
        ))}

        {components.length > 0 && (
          <div className="ws-model-section">

            <div className="ws-model-heading">
              <h4>Model contributions</h4>
              <span>Hybrid relevance score</span>
            </div>

            <div className="ws-model-visual">

              <div
                className="ws-donut"
                style={{
                  background: `conic-gradient(${gradient})`,
                }}
                aria-hidden="true"
              >
                <div className="ws-donut-center">
                  <strong>
                    {active?.contribution_percentage.toFixed(1)}%
                  </strong>
                  <span>{active?.model}</span>
                </div>
              </div>

              <div className="ws-model-legend">
                {components.map(item => (
                  <button
                    className={
                      `ws-model-option ${
                        active?.model === item.model
                          ? 'active'
                          : ''
                      }`
                    }
                    key={item.model}
                    onClick={() => setActiveModel(item.model)}
                    aria-pressed={active?.model === item.model}
                  >
                    <span
                      className="ws-model-dot"
                      style={{
                        background:
                          modelColors[item.model] ?? '#9aaf92',
                      }}
                    />

                    <span>{item.model}</span>

                    <strong>
                      {item.contribution_percentage.toFixed(1)}%
                    </strong>
                  </button>
                ))}
              </div>
            </div>

            {active && (
              <div className="ws-model-note">
                <strong>{active.model}</strong>
                <p>
                  {modelDescriptions[active.model] ??
                    'A component of the hybrid recommendation score.'}
                </p>
              </div>
            )}

            <p className="ws-caption">
              Contributions to the model's score, not
              probabilities of publication relevance.
            </p>
          </div>
        )}
      </div>
    </details>
  )
}


/* =========================================
   PUBLICATION CARDS
   ========================================= */

type OpenPaper = (
  paper: Paper,
  recommendation?: Recommendation
) => void

function PaperCard({
  paper,
  recommendation,
  library,
  onOpen,
}: {
  paper: Paper
  recommendation?: Recommendation
  library?: LibraryState
  onOpen: OpenPaper
}) {
  return (
    <article className="ws-paper">
      <div className="ws-paper-top">
        <div className="ws-paper-meta">

          {recommendation && (
            <span className="ws-rank">
              {String(recommendation.rank).padStart(2, '0')}
            </span>
          )}

          <span>
            <Icon name="file" size={14} />
            Scientific publication
          </span>
        </div>

        <span className="ws-source">{paper.source}</span>
      </div>

      <button
        className="ws-paper-title"
        onClick={() => onOpen(paper, recommendation)}
      >
        {paper.title}
      </button>

      <p className="ws-abstract">
        {paper.abstract_preview || 'Abstract unavailable.'}
      </p>

      <div className="ws-tags">
        {paper.research_topics.slice(0, 4).map(topic => (
          <span key={`${topic.domain}:${topic.topic}`}>
            {topic.topic}
          </span>
        ))}
      </div>

      {library && (
        <div className="ws-library-flags">
          {library.saved && (
            <span><Icon name="bookmark" size={13} /> Saved</span>
          )}

          {library.selected && (
            <span><Icon name="check" size={13} /> Selected</span>
          )}

          {library.read && (
            <span><Icon name="book" size={13} /> Read</span>
          )}
        </div>
      )}

      {recommendation && (
        <Explanation paper={recommendation} />
      )}

      <div className="ws-paper-footer">
        <button
          className="ws-link"
          onClick={() => onOpen(paper, recommendation)}
        >
          View publication
          <Icon name="arrow" size={17} />
        </button>
      </div>
    </article>
  )
}


/* =========================================
   RECOMMENDATION DASHBOARD
   ========================================= */

const strategies: {
  id: Strategy
  name: string
  description: string
}[] = [
  {
    id: 'optimized_hybrid',
    name: 'For you',
    description:
      'Ranked by relevance to your interests and publication activity.',
  },
  {
    id: 'diversity',
    name: 'Diversity',
    description:
      'Balance research relevance with less repetitive recommendations.',
  },
  {
    id: 'discovery',
    name: 'Discovery',
    description:
      'Explore less frequently selected publications and unfamiliar topics.',
  },
  {
    id: 'topic_popularity',
    name: 'Historical popularity',
    description:
      'Combine relevance with historical topic engagement, not current trends.',
  },
]

function Overview({
  user,
  revision,
  onOpen,
  onExplore,
  onEdit,
  onExpired,
}: {
  user: User
  revision: number
  onOpen: OpenPaper
  onExplore: () => void
  onEdit: () => void
  onExpired: () => void
}) {
  const [strategy, setStrategy] =
    useState<Strategy>('optimized_hybrid')

  const load = useCallback(async () => {
    return Promise.all([
      api.recommendations(strategy),
      workspaceApi.library('all', 0, 1),
    ])
  }, [strategy, revision])

  const resource = useResource(load, onExpired)

  const data = resource.data?.[0]
  const libraryCount = resource.data?.[1].total

  return (
    <div className="ws-page">

      <section className="ws-hero">
        <div className="ws-hero-art">
          <FieldArt />
        </div>

        <div className="ws-hero-content">
          <span className="ws-overline">YOUR RESEARCH WORKSPACE</span>

          <h1>Welcome, {user.full_name.split(' ')[0]}.</h1>

          <p>
            Explore the literature, uncover new connections
            and build your own research collection.
          </p>

          <button
            className="ws-hero-button"
            onClick={onExplore}
          >
            Explore publications
            <Icon name="arrow" size={18} />
          </button>
        </div>

        {data && (
          <div className="ws-hero-profile">
            <span>Research interests</span>

            <strong>{data.declared_interests.length}</strong>

            <div className="ws-hero-tags">
              {data.declared_interests.slice(0, 3).map(interest => (
                <span key={interest}>{interest}</span>
              ))}

              {data.declared_interests.length > 3 && (
                <span>
                  +{data.declared_interests.length - 3} more
                </span>
              )}

              {!data.declared_interests.length && (
                <span>No declared interests yet</span>
              )}
            </div>

            <button onClick={onEdit}>
              Edit research profile
              <Icon name="arrow" size={15} />
            </button>
          </div>
        )}
      </section>

      <div className="ws-stat-grid">

        <div className="ws-stat">
          <div className="ws-stat-label">
            Publication catalog
            <Icon name="layers" />
          </div>
          <strong>16,980</strong>
          <small>CiteULike-a dataset</small>
        </div>

        <div className="ws-stat">
          <div className="ws-stat-label">
            Your library
            <Icon name="library" />
          </div>
          <strong>{libraryCount ?? '—'}</strong>
          <small>Saved, selected or read</small>
        </div>

        <div className="ws-stat">
          <div className="ws-stat-label">
            Research interests
            <Icon name="network" />
          </div>
          <strong>{data?.declared_interests.length ?? '—'}</strong>
          <small>Your declared preferences</small>
        </div>
      </div>

      <div className="ws-feed-heading">
        <div>
          <span className="ws-overline">
            PERSONALIZED DISCOVERY
          </span>

          <h2>Recommended publications</h2>
        </div>

        <button
          className="ws-button"
          onClick={resource.reload}
          disabled={resource.loading}
        >
          <Icon name="refresh" size={16} />
          Refresh
        </button>
      </div>

      <div className="ws-strategies">
        {strategies.map(item => (
          <button
            key={item.id}
            className={strategy === item.id ? 'active' : ''}
            aria-pressed={strategy === item.id}
            onClick={() => setStrategy(item.id)}
          >
            {item.name}
          </button>
        ))}
      </div>

      <p className="ws-strategy-description">
        {strategies.find(item => item.id === strategy)?.description}
      </p>

      <ResourceNotice
        loading={resource.loading}
        error={resource.error}
        retry={resource.reload}
      />

      {data && !resource.loading && (
        <>
          <div className="ws-result-meta">
            <span>
              {data.recommendation_count} recommendations
            </span>

            <span>
              ML and explanation:
              {' '}{data.total_time_ms.toFixed(1)} ms
            </span>
          </div>

          {data.fallback_count > 0 && (
            <div className="ws-information">
              <Icon name="info" size={18} />

              <span>
                {data.fallback_count} publications use historical
                popularity because usable personalized evidence
                is limited.
              </span>
            </div>
          )}

          {!data.recommendations.length && (
            <EmptyState
              title="You're all caught up"
              description="No additional publications are available."
            />
          )}

          <div className="ws-paper-list">
            {data.recommendations.map(paper => (
              <PaperCard
                key={paper.paper_id}
                paper={paper}
                recommendation={paper}
                onOpen={onOpen}
              />
            ))}
          </div>
        </>
      )}
    </div>
  )
}


/* =========================================
   PAGINATION
   ========================================= */

function Pagination({
  offset,
  limit,
  total,
  hasMore,
  onChange,
}: {
  offset: number
  limit: number
  total: number
  hasMore: boolean
  onChange: (offset: number) => void
}) {
  if (total <= limit && offset === 0) return null

  return (
    <div className="ws-pagination">
      <span>
        {total > 0 ? Math.min(offset + 1, total) : 0}
        –
        {Math.min(offset + limit, total)}
        {' '}of {total.toLocaleString()}
      </span>

      <div>
        <button
          className="ws-button"
          disabled={offset === 0}
          onClick={() => onChange(Math.max(0, offset - limit))}
          aria-label="Previous page"
        >
          <Icon name="left" size={16} />
        </button>

        <button
          className="ws-button"
          disabled={!hasMore}
          onClick={() => onChange(offset + limit)}
          aria-label="Next page"
        >
          <Icon name="right" size={16} />
        </button>
      </div>
    </div>
  )
}


/* =========================================
   PUBLICATION SEARCH
   ========================================= */

function Explore({
  onOpen,
  onExpired,
  initialFilter,
}: {
  onOpen: OpenPaper
  onExpired: () => void
  initialFilter: TopicFilter
}) {
  const [draft, setDraft] = useState('')
  const [query, setQuery] = useState('')
  const [domain, setDomain] = useState(initialFilter.domain)
  const [topic, setTopic] = useState(initialFilter.topic)
  const [offset, setOffset] = useState(0)

  const limit = 12

  const taxonomy = useResource(
    api.topics,
    onExpired
  )

  const load = useCallback(
    () => workspaceApi.search(
      query,
      domain,
      topic,
      offset,
      limit
    ),
    [query, domain, topic, offset]
  )

  const results = useResource(load, onExpired)

  function search(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    setOffset(0)
    setQuery(draft.trim())
  }

  function clearFilters() {
    setDraft('')
    setQuery('')
    setDomain('')
    setTopic('')
    setOffset(0)
  }

  const availableTopics = Array.from(
    new Set(
      (taxonomy.data ?? [])
        .filter(item => !domain || item.domain === domain)
        .flatMap(item => item.topics)
    )
  ).sort()

  return (
    <div className="ws-page">
      <div className="ws-page-heading">
        <span className="ws-overline">PUBLICATION CATALOG</span>

        <h1>Explore the literature.</h1>

        <p>
          Search 16,980 scientific publications by keyword
          or research topic.
        </p>
      </div>

      <form
        className="ws-search-form"
        onSubmit={search}
      >
        <Icon name="search" size={23} />

        <input
          value={draft}
          onChange={event => setDraft(event.target.value)}
          maxLength={200}
          placeholder="Search titles, abstracts or scientific concepts..."
          aria-label="Search publications"
        />

        <button className="ws-primary">
          Search
          <Icon name="arrow" size={16} />
        </button>
      </form>

      <div className="ws-filter-panel">

        <div className="ws-filter-label">
          <Icon name="filter" size={17} />
          Filters
        </div>

        <label>
          Research domain

          <select
            value={domain}
            disabled={taxonomy.loading}
            onChange={event => {
              setDomain(event.target.value)
              setTopic('')
              setOffset(0)
            }}
          >
            <option value="">All domains</option>

            {taxonomy.data?.map(item => (
              <option
                key={item.domain}
                value={item.domain}
              >
                {item.domain}
              </option>
            ))}
          </select>
        </label>

        <label>
          Research topic

          <select
            value={topic}
            disabled={taxonomy.loading}
            onChange={event => {
              setTopic(event.target.value)
              setOffset(0)
            }}
          >
            <option value="">All topics</option>

            {availableTopics.map(item => (
              <option key={item} value={item}>
                {item}
              </option>
            ))}
          </select>
        </label>

        <button
          className="ws-link"
          onClick={clearFilters}
        >
          Clear filters
        </button>
      </div>

      {taxonomy.error && (
        <ResourceNotice
          loading={false}
          error={taxonomy.error}
          retry={taxonomy.reload}
        />
      )}

      <ResourceNotice
        loading={results.loading}
        error={results.error}
        retry={results.reload}
      />

      {results.data && !results.loading && (
        <>
          <div className="ws-result-meta">
            <strong>
              {results.data.total.toLocaleString()} publications
            </strong>

            <span>
              {query ? `Results for "${query}"` : 'Browse catalog'}
            </span>
          </div>

          {!results.data.publications.length && (
            <EmptyState
              title="No matching publications"
              description="Try a broader keyword or remove some filters."
              action={
                <button
                  className="ws-button"
                  onClick={clearFilters}
                >
                  Reset search
                </button>
              }
            />
          )}

          <div className="ws-paper-list">
            {results.data.publications.map(paper => (
              <PaperCard
                key={paper.paper_id}
                paper={paper}
                onOpen={onOpen}
              />
            ))}
          </div>

          <Pagination
            offset={offset}
            limit={limit}
            total={results.data.total}
            hasMore={results.data.has_more}
            onChange={value => {
              setOffset(value)
              window.scrollTo({ top: 0 })
            }}
          />
        </>
      )}
    </div>
  )
}


/* =========================================
   PERSONAL LIBRARY
   ========================================= */

const libraryTabs: {
  id: LibraryStatus
  name: string
}[] = [
  { id: 'all', name: 'All publications' },
  { id: 'saved', name: 'Saved' },
  { id: 'selected', name: 'Selected' },
  { id: 'read', name: 'Read' },
]

function Library({
  revision,
  onOpen,
  onExplore,
  onExpired,
}: {
  revision: number
  onOpen: OpenPaper
  onExplore: () => void
  onExpired: () => void
}) {
  const [status, setStatus] =
    useState<LibraryStatus>('all')

  const [offset, setOffset] = useState(0)

  const limit = 12

  const load = useCallback(
    () => workspaceApi.library(status, offset, limit),
    [status, offset, revision]
  )

  const resource = useResource(load, onExpired)

  useEffect(() => {
    if (
      resource.data &&
      !resource.data.publications.length &&
      offset > 0
    ) {
      setOffset(Math.max(0, offset - limit))
    }
  }, [resource.data, offset])

  return (
    <div className="ws-page">
      <div className="ws-page-heading">
        <span className="ws-overline">YOUR COLLECTION</span>

        <h1>My library.</h1>

        <p>
          Organize your reading and revisit the publications
          that matter to your research.
        </p>
      </div>

      <div className="ws-strategies">
        {libraryTabs.map(tab => (
          <button
            key={tab.id}
            aria-pressed={status === tab.id}
            className={status === tab.id ? 'active' : ''}
            onClick={() => {
              setStatus(tab.id)
              setOffset(0)
            }}
          >
            {tab.name}
          </button>
        ))}
      </div>

      <div className="ws-information">
        <Icon name="info" size={18} />

        <span>
          Your saved, selected and read publications inform
          future recommendations without retraining the models.
        </span>
      </div>

      <ResourceNotice
        loading={resource.loading}
        error={resource.error}
        retry={resource.reload}
      />

      {resource.data && !resource.loading && (
        <>
          <div className="ws-result-meta">
            <strong>
              {resource.data.total.toLocaleString()} publications
            </strong>
          </div>

          {!resource.data.publications.length && (
            <EmptyState
              title="Nothing here yet"
              description="Open a publication and save it, select it or mark it as read."
              action={
                <button
                  className="ws-primary"
                  onClick={onExplore}
                >
                  Discover publications
                  <Icon name="arrow" size={16} />
                </button>
              }
            />
          )}

          <div className="ws-paper-list">
            {resource.data.publications.map(paper => (
              <PaperCard
                key={paper.paper_id}
                paper={paper}
                library={paper}
                onOpen={onOpen}
              />
            ))}
          </div>

          <Pagination
            offset={offset}
            limit={limit}
            total={resource.data.total}
            hasMore={resource.data.has_more}
            onChange={setOffset}
          />
        </>
      )}
    </div>
  )
}


/* =========================================
   PUBLICATION DETAIL DIALOG
   ========================================= */

function PublicationDialog({
  paper,
  recommendation,
  onClose,
  onChanged,
  onExpired,
}: {
  paper: Paper
  recommendation?: Recommendation
  onClose: () => void
  onChanged: () => void
  onExpired: () => void
}) {
  const dialogRef = useRef<HTMLDialogElement>(null)

  const [busy, setBusy] = useState(false)
  const [actionError, setActionError] = useState('')

  const load = useCallback(
    () => Promise.all([
      workspaceApi.detail(paper.paper_id),
      workspaceApi.libraryState(paper.paper_id),
    ]),
    [paper.paper_id]
  )

  const resource = useResource(load, onExpired)

  useEffect(() => {
    const dialog = dialogRef.current

    if (dialog && !dialog.open) {
      dialog.showModal()
    }
  }, [])

  const state = resource.data?.[1]

  async function update(action: LibraryAction) {
    if (!state || busy) return

    setBusy(true)
    setActionError('')

    try {
      const updated = await workspaceApi.updateLibrary(
        paper.paper_id,
        action,
        !state[action]
      )

      resource.setData(previous =>
        previous ? [previous[0], updated] : previous
      )

      onChanged()

    } catch (err) {
      if (
        err instanceof ApiError &&
        err.status === 401
      ) {
        onExpired()
      } else {
        setActionError(errorMessage(err))
      }
    } finally {
      setBusy(false)
    }
  }

  const actions: {
    id: LibraryAction
    label: string
    active: string
    icon: IconName
  }[] = [
    {
      id: 'saved',
      label: 'Save publication',
      active: 'Saved',
      icon: 'bookmark',
    },
    {
      id: 'selected',
      label: 'Select for research',
      active: 'Selected',
      icon: 'check',
    },
    {
      id: 'read',
      label: 'Mark as read',
      active: 'Read',
      icon: 'book',
    },
  ]

  return (
    <dialog
      ref={dialogRef}
      className="ws-dialog"
      onClose={onClose}
      onCancel={event => {
        event.preventDefault()
        onClose()
      }}
      aria-labelledby="publication-title"
    >
      <div className="ws-dialog-header">
        <span>Publication details</span>

        <button
          className="ws-icon-button"
          aria-label="Close publication"
          onClick={onClose}
          autoFocus
        >
          <Icon name="close" size={22} />
        </button>
      </div>

      <div className="ws-dialog-content">
        <div className="ws-overline">
          {paper.source} · SCIENTIFIC PUBLICATION
        </div>

        <h2 id="publication-title">{paper.title}</h2>

        <div className="ws-tags">
          {paper.research_topics.map(topic => (
            <span key={`${topic.domain}:${topic.topic}`}>
              {topic.topic}
            </span>
          ))}
        </div>

        <ResourceNotice
          loading={resource.loading}
          error={resource.error}
          retry={resource.reload}
        />

        {resource.data && (
          <>
            <div className="ws-detail-actions">
              {actions.map(action => (
                <button
                  key={action.id}
                  className={
                    `ws-button ${
                      state?.[action.id] ? 'is-active' : ''
                    }`
                  }
                  disabled={busy}
                  aria-pressed={!!state?.[action.id]}
                  onClick={() => update(action.id)}
                >
                  <Icon name={action.icon} size={17} />

                  {state?.[action.id]
                    ? action.active
                    : action.label}
                </button>
              ))}
            </div>

            {actionError && (
              <div className="ws-error" role="alert">
                {actionError}
              </div>
            )}

            <PublicationAccess
              paperId={paper.paper_id}
              onExpired={onExpired}
            />

            <section className="ws-full-abstract">
              <h3>Abstract</h3>

              <p>
                {resource.data[0].abstract ||
                  'An abstract is not available for this publication.'}
              </p>
            </section>

            {recommendation && (
              <Explanation paper={recommendation} />
            )}

            <div className="ws-detail-source">
              <Icon name="file" size={17} />

              <div>
                <strong>Source: {paper.source}</strong>

                <p>ResearchHub publication ID: {paper.paper_id}</p>

                {resource.data[0].citeulike_id && (
                  <p>
                    CiteULike ID:
                    {' '}{resource.data[0].citeulike_id}
                  </p>
                )}
              </div>
            </div>
          </>
        )}
      </div>
    </dialog>
  )
}


/* =========================================
   WORKSPACE SHELL
   ========================================= */

type Page = 'overview' | 'explore' | 'library' | 'topics'

const navigation: {
  id: Page
  label: string
  icon: IconName
}[] = [
  { id: 'overview', label: 'Overview', icon: 'home' },
  { id: 'explore', label: 'Explore', icon: 'search' },
  { id: 'library', label: 'My library', icon: 'library' },
  { id: 'topics', label: 'Research topics', icon: 'network' },
]

export default function Workspace({
  user,
  onEdit,
  onLogout,
  onExpired,
}: {
  user: User
  onEdit: () => void
  onLogout: () => Promise<void>
  onExpired: () => void
}) {
  const [page, setPage] = useState<Page>('overview')

  const [exploreFilter, setExploreFilter] = useState<TopicFilter>({
    domain: '',
    topic: '',
  })
  const [revision, setRevision] = useState(0)

  const [opened, setOpened] = useState<{
    paper: Paper
    recommendation?: Recommendation
  } | null>(null)

  const [error, setError] = useState('')
  const [loggingOut, setLoggingOut] = useState(false)

  function navigate(
    next: Page,
    filter: TopicFilter = { domain: '', topic: '' }
  ) {
    if (next === 'explore') {
      setExploreFilter(filter)
    }

    setPage(next)
    setError('')
    window.scrollTo({ top: 0 })
  }

  function openPaper(
    paper: Paper,
    recommendation?: Recommendation
  ) {
    setOpened({ paper, recommendation })

    workspaceApi.view(paper.paper_id)
      .catch(err => {
        if (
          err instanceof ApiError &&
          err.status === 401
        ) {
          onExpired()
        } else {
          setError(errorMessage(err))
        }
      })
  }

  async function logout() {
    setLoggingOut(true)
    setError('')

    try {
      await onLogout()
    } catch (err) {
      setError(errorMessage(err))
      setLoggingOut(false)
    }
  }

  return (
    <div className="ws-layout">

      <aside className="ws-sidebar">

        <button
          className="ws-brand"
          onClick={() => navigate('overview')}
          aria-label="ResearchHub overview"
        >
          <Icon name="book" size={25} />
          <span>ResearchHub<span className="ws-brand-dot">.</span></span>
        </button>

        <div className="ws-sidebar-main">
          <span className="ws-nav-label">
            WORKSPACE
          </span>

          <nav
            className="ws-navigation"
            aria-label="Main navigation"
          >
            {navigation.map(item => (
              <button
                key={item.id}
                className={page === item.id ? 'active' : ''}
                aria-current={page === item.id ? 'page' : undefined}
                aria-label={item.label}
                title={item.label}
                onClick={() => navigate(item.id)}
              >
                <Icon name={item.icon} />
                <span>{item.label}</span>

                {page === item.id && (
                  <span className="ws-nav-indicator" />
                )}
              </button>
            ))}
          </nav>

          <div className="ws-sidebar-divider" />

          <span className="ws-nav-label">PREFERENCES</span>

          <button
            className="ws-settings"
            aria-label="Research interests"
            title="Research interests"
            onClick={onEdit}
          >
            <Icon name="settings" />
            Research interests
          </button>
        </div>

        <div className="ws-sidebar-bottom">

          <div className="ws-system-note">
            <span className="ws-status-dot" />
            Research discovery
            <small>Machine learning & explainability</small>
          </div>

          <div className="ws-account">
            <div className="ws-avatar">
              {user.full_name.charAt(0).toUpperCase()}
            </div>

            <div className="ws-account-name">
              <strong>{user.full_name}</strong>
              <span>Researcher</span>
            </div>

            <button
              className="ws-icon-button"
              aria-label="Sign out"
              title="Sign out"
              onClick={logout}
              disabled={loggingOut}
            >
              <Icon name="logout" size={18} />
            </button>
          </div>
        </div>
      </aside>

      <div className="ws-main">

        <header className="ws-header">
          <div className="ws-breadcrumb">
            <span>Workspace</span>
            <Icon name="right" size={13} />

            <strong>
              {navigation.find(item => item.id === page)?.label}
            </strong>
          </div>

          <button
            className="ws-header-search"
            aria-label="Search publications"
            onClick={() => navigate('explore')}
          >
            <Icon name="search" size={17} />
            Search publications
          </button>
        </header>

        {error && (
          <div className="ws-global-error">
            <div className="ws-error" role="alert">
              {error}
            </div>
          </div>
        )}

        <main className="ws-content">

          {page === 'overview' && (
            <Overview
              user={user}
              revision={revision}
              onOpen={openPaper}
              onExplore={() => navigate('explore')}
              onEdit={onEdit}
              onExpired={onExpired}
            />
          )}

          {page === 'explore' && (
            <Explore
              key={JSON.stringify(exploreFilter)}
              onOpen={openPaper}
              onExpired={onExpired}
              initialFilter={exploreFilter}
            />
          )}

          {page === 'topics' && (
            <TopicExplorer
              onBrowse={filter => navigate('explore', filter)}
              onExpired={onExpired}
            />
          )}

          {page === 'library' && (
            <Library
              revision={revision}
              onOpen={openPaper}
              onExplore={() => navigate('explore')}
              onExpired={onExpired}
            />
          )}
        </main>

        <footer className="ws-footer">
          ResearchHub
          <span>Scientific literature & discovery</span>
        </footer>
      </div>

      {opened && (
        <PublicationDialog
          key={opened.paper.paper_id}
          paper={opened.paper}
          recommendation={opened.recommendation}
          onClose={() => setOpened(null)}
          onChanged={() => setRevision(value => value + 1)}
          onExpired={onExpired}
        />
      )}
    </div>
  )
}
