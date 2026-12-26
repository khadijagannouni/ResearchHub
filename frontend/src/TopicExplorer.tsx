import { useEffect, useState } from 'react'

import {
  api,
  ApiError,
  errorMessage,
} from './api'

import type { ResearchDomain } from './api'

import { workspaceApi } from './workspaceApi'


export interface TopicFilter {
  domain: string
  topic: string
}


interface CountResult {
  key: string
  total: number
}


function domainPosition(index: number, count: number) {
  const angle = index * Math.PI * 2 / Math.max(count, 1)
    - Math.PI / 2

  return {
    x: 50 + 32 * Math.cos(angle),
    y: 50 + 34 * Math.sin(angle),
  }
}


function Arrow() {
  return (
    <svg
      width="18"
      height="18"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M4 12h15m-6-6 6 6-6 6" />
    </svg>
  )
}


function TaxonomyMap({
  domains,
  selected,
  onSelect,
}: {
  domains: ResearchDomain[]
  selected: string
  onSelect: (domain: string) => void
}) {
  const topicCount = domains.reduce(
    (sum, domain) => sum + domain.topics.length,
    0
  )

  return (
    <section className="tax-map">

      <div className="tax-map-heading">
        <div>
          <span className="tax-overline">
            RESEARCH TAXONOMY
          </span>

          <h2>Explore the connections.</h2>

          <p>
            Select a domain to discover its research topics.
          </p>
        </div>

        <div className="tax-map-counter">
          <strong>{domains.length}</strong>
          <span>Domains</span>
        </div>
      </div>

      <div
        className="tax-graph"
        aria-label="Interactive research domain map"
      >
        <svg
          className="tax-connections"
          viewBox="0 0 1000 600"
          preserveAspectRatio="none"
          fill="none"
          aria-hidden="true"
        >
          <ellipse
            cx="500"
            cy="300"
            rx="320"
            ry="204"
            stroke="#c1d5b7"
            strokeWidth="1"
            strokeOpacity=".23"
            strokeDasharray="4 8"
          />

          <ellipse
            cx="500"
            cy="300"
            rx="240"
            ry="152"
            stroke="#c1d5b7"
            strokeWidth="1"
            strokeOpacity=".10"
          />

          {domains.map((domain, index) => {
            const position = domainPosition(
              index,
              domains.length
            )

            const active = domain.domain === selected

            return (
              <line
                key={domain.domain}
                x1="500"
                y1="300"
                x2={position.x * 10}
                y2={position.y * 6}
                stroke={active ? '#dcebbd' : '#a8c5a7'}
                strokeWidth={active ? 2.4 : 1}
                strokeOpacity={active ? .9 : .28}
                vectorEffect="non-scaling-stroke"
              />
            )
          })}
        </svg>

        <div className="tax-graph-center">
          <span>SCIENTIFIC</span>
          <strong>{topicCount}</strong>
          <span>TOPICS</span>
        </div>

        {domains.map((domain, index) => {
          const position = domainPosition(
            index,
            domains.length
          )

          const active = domain.domain === selected

          return (
            <button
              key={domain.domain}
              className={
                `tax-domain-node ${active ? 'active' : ''}`
              }
              style={{
                left: `${position.x}%`,
                top: `${position.y}%`,
              }}
              aria-pressed={active}
              onClick={() => onSelect(domain.domain)}
            >
              <span className="tax-node-index">
                {String(index + 1).padStart(2, '0')}
              </span>

              <strong>{domain.domain}</strong>

              <span className="tax-node-count">
                {domain.topics.length} topics
              </span>
            </button>
          )
        })}
      </div>

      <div className="tax-map-footer">
        <span>
          <span className="tax-legend-dot" />
          Selected domain
        </span>

        <span>Hierarchical taxonomy</span>
      </div>

    </section>
  )
}


export default function TopicExplorer({
  onBrowse,
  onExpired,
}: {
  onBrowse: (filter: TopicFilter) => void
  onExpired: () => void
}) {
  const [domains, setDomains] =
    useState<ResearchDomain[]>([])

  const [domainName, setDomainName] = useState('')
  const [topic, setTopic] = useState('')

  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)

  const [count, setCount] =
    useState<CountResult | null>(null)

  const [countError, setCountError] = useState('')
  const [countAttempt, setCountAttempt] = useState(0)


  /* Retrieve the real database taxonomy. */

  useEffect(() => {
    let active = true

    setLoading(true)
    setError('')

    api.topics()
      .then(result => {
        if (!active) return

        setDomains(result)

        setDomainName(previous =>
          result.some(item => item.domain === previous)
            ? previous
            : result[0]?.domain ?? ''
        )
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

  }, [attempt, onExpired])


  const selectedDomain =
    domains.find(item => item.domain === domainName)

  const currentTopic =
    selectedDomain?.topics.includes(topic)
      ? topic
      : ''

  const countKey = JSON.stringify([
    domainName,
    currentTopic,
  ])


  /* Retrieve exact publication counts from the catalog API.
     Only one publication is requested; the total comes
     from the database response. */

  useEffect(() => {
    if (!domainName) return

    let active = true

    setCount(null)
    setCountError('')

    workspaceApi.search(
      '',
      domainName,
      currentTopic,
      0,
      1
    )
      .then(result => {
        if (active) {
          setCount({
            key: countKey,
            total: result.total,
          })
        }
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

        setCountError(errorMessage(err))
      })

    return () => { active = false }

  }, [
    domainName,
    currentTopic,
    countKey,
    countAttempt,
    onExpired,
  ])


  function selectDomain(value: string) {
    setDomainName(value)
    setTopic('')
  }


  const totalTopics = domains.reduce(
    (sum, domain) => sum + domain.topics.length,
    0
  )

  const publicationCount =
    count?.key === countKey ? count.total : null


  return (
    <div className="ws-page tax-page">

      <div className="ws-page-heading">
        <span className="ws-overline">
          SCIENTIFIC KNOWLEDGE EXPLORER
        </span>

        <h1>A map of scientific knowledge.</h1>

        <p>
          Discover the structure of the publication catalog
          through its research domains and topics.
        </p>
      </div>

      {loading && (
        <div className="ws-loading" role="status">
          <div className="spinner" />
          Loading research taxonomy…
        </div>
      )}

      {error && (
        <div className="ws-error" role="alert">
          <span>{error}</span>

          <button
            className="ws-button"
            onClick={() =>
              setAttempt(previous => previous + 1)
            }
          >
            Try again
          </button>
        </div>
      )}

      {!loading && !error && !domains.length && (
        <div className="ws-empty">
          <h3>No research topics available</h3>

          <p>
            The research taxonomy is currently empty.
          </p>
        </div>
      )}

      {!loading && !error && domains.length > 0 && (
        <>

          <div className="tax-overview-strip">
            <div>
              <strong>{domains.length}</strong>
              <span>Research domains</span>
            </div>

            <div>
              <strong>{totalTopics}</strong>
              <span>Research topics</span>
            </div>

            <div>
              <strong>16,980</strong>
              <span>Catalog publications</span>
            </div>
          </div>

          <div className="tax-explorer-grid">

            <TaxonomyMap
              domains={domains}
              selected={domainName}
              onSelect={selectDomain}
            />

            <aside className="tax-topic-panel">

              <span className="ws-overline">
                SELECTED RESEARCH DOMAIN
              </span>

              <h2>{domainName}</h2>

              <p className="tax-domain-description">
                {selectedDomain?.topics.length ?? 0}
                {' '}associated research topics
              </p>

              <div className="tax-publication-count">

                <span>Matching publications</span>

                {countError ? (
                  <div className="tax-count-error">
                    <span>{countError}</span>

                    <button
                      className="ws-link"
                      onClick={() =>
                        setCountAttempt(value => value + 1)
                      }
                    >
                      Retry
                    </button>
                  </div>
                ) : (
                  <strong aria-live="polite">
                    {publicationCount === null
                      ? '…'
                      : publicationCount.toLocaleString()}
                  </strong>
                )}

                <small>
                  {currentTopic
                    ? currentTopic
                    : 'Entire selected domain'}
                </small>
              </div>

              <div className="tax-topic-heading">
                <h3>Research topics</h3>

                {currentTopic && (
                  <button
                    className="ws-link"
                    onClick={() => setTopic('')}
                  >
                    Clear
                  </button>
                )}
              </div>

              <div className="tax-topic-list">

                <button
                  className={
                    `tax-topic-item ${
                      !currentTopic ? 'active' : ''
                    }`
                  }
                  aria-pressed={!currentTopic}
                  onClick={() => setTopic('')}
                >
                  <span className="tax-topic-radio" />
                  All topics
                </button>

                {selectedDomain?.topics.map(item => (
                  <button
                    key={item}
                    className={
                      `tax-topic-item ${
                        currentTopic === item ? 'active' : ''
                      }`
                    }
                    aria-pressed={currentTopic === item}
                    onClick={() => setTopic(item)}
                  >
                    <span className="tax-topic-radio" />
                    <span>{item}</span>
                  </button>
                ))}
              </div>

              <button
                className="ws-primary tax-browse-button"
                onClick={() => onBrowse({
                  domain: domainName,
                  topic: currentTopic,
                })}
              >
                Browse publications
                <Arrow />
              </button>

            </aside>
          </div>

          <section className="tax-method-note">

            <div className="tax-method-icon">
              <svg
                width="23"
                height="23"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.5"
                aria-hidden="true"
              >
                <circle cx="12" cy="4" r="2.5" />
                <circle cx="5" cy="19" r="2.5" />
                <circle cx="19" cy="19" r="2.5" />
                <path d="M11 7 6 16m7-9 5 9M8 19h8" />
              </svg>
            </div>

            <div>
              <h3>How the taxonomy works</h3>

              <p>
                ResearchHub groups publications into scientific
                domains and topics using normalized CiteULike-a
                tags and a curated research taxonomy.
              </p>

              <p>
                The connections above represent the taxonomy
                hierarchy, not citation relationships or measured
                semantic similarity. A publication may belong to
                multiple topics, so publication counts can overlap.
                Some publications have no assigned taxonomy topic.
              </p>
            </div>

          </section>

        </>
      )}

    </div>
  )
}
