import {
  useEffect,
  useRef,
  useState,
} from 'react'

import type {
  FormEvent,
  KeyboardEvent,
} from 'react'

import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

import {
  assistantApi,
  AssistantApiError,
} from './assistantApi'

import type {
  AssistantMode,
  AssistantResult,
  AssistantSource,
  AssistantPublication,
} from './assistantApi'

import './assistant.css'

interface Props {
  onExpired: () => void
}

interface Turn {
  id: number
  question: string
  result: AssistantResult
}

type IconName =
  | 'chat'
  | 'close'
  | 'plus'
  | 'send'
  | 'paper'
  | 'arrow'
  | 'check'
  | 'search'
  | 'network'
  | 'copy'

function Icon({
  name,
  size = 20,
}: {
  name: IconName
  size?: number
}) {
  const paths: Record<IconName, React.ReactNode> = {
    chat: (
      <>
        <path d="M21 11.5a8.4 8.4 0 0 1-9 8.5 9.3 9.3 0 0 1-3.7-.8L3 21l1.6-5.2A8.1 8.1 0 0 1 3 11.5 8.6 8.6 0 0 1 12 3a8.6 8.6 0 0 1 9 8.5Z" />
        <path d="M8 10h8M8 14h5" />
      </>
    ),
    close: <path d="m6 6 12 12M18 6 6 18" />,
    plus: <path d="M12 5v14M5 12h14" />,
    send: <path d="M12 19V5M5 12l7-7 7 7" />,
    paper: (
      <>
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" />
        <path d="M14 2v6h6M8 13h8M8 17h6" />
      </>
    ),
    arrow: <path d="M7 17 17 7M7 7h10v10" />,
    check: <path d="m5 12 4 4L19 6" />,
    search: (
      <>
        <circle cx="10.5" cy="10.5" r="6.5" />
        <path d="m16 16 4 4" />
      </>
    ),
    network: (
      <>
        <circle cx="12" cy="5" r="3" />
        <circle cx="5" cy="18" r="3" />
        <circle cx="19" cy="18" r="3" />
        <path d="m10.5 7.6-4 7.8m7-7.8 4 7.8M8 18h8" />
      </>
    ),
    copy: (
      <>
        <rect x="8" y="8" width="12" height="12" rx="2" />
        <path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2" />
      </>
    ),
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

const TOOL_LABELS: Record<string, string> = {
  search_catalog: 'Search scientific catalog',
  get_publication: 'Retrieve publication',
  get_research_profile: 'Read research profile',
  recommend_publications: 'Generate personalized recommendations',
  explain_recommendation: 'Retrieve model explanation',
  get_full_text: 'Retrieve licensed article text',
}

const EXAMPLES = [
  {
    icon: 'chat' as const,
    title: 'Understand a concept',
    description: 'Learn something new, step by step.',
    question: 'Explain the difference between supervised and unsupervised learning.',
  },
  {
    icon: 'search' as const,
    title: 'Discover publications',
    description: 'Explore the scientific catalog.',
    question: 'Find three papers about machine learning.',
  },
  {
    icon: 'network' as const,
    title: 'Personalized research',
    description: 'Find work relevant to your interests.',
    question: 'Recommend three publications based on my research interests.',
  },
  {
    icon: 'paper' as const,
    title: 'Academic writing',
    description: 'Develop ideas and structure your work.',
    question: 'How should I structure a research methodology section?',
  },
]

const EVIDENCE_LABELS: Record<string, string> = {
  abstract: 'Abstract evidence',
  title_only: 'Title only',
  licensed_article_excerpt: 'Licensed article excerpt',
  recommendation_evidence: 'Recommendation evidence',
  access_status_only: 'Access information',
}

function safeUrl(value?: string | null) {
  if (!value) return undefined

  try {
    const url = new URL(value)

    return url.protocol === 'https:' &&
      !url.username &&
      !url.password
      ? url.href
      : undefined
  } catch {
    return undefined
  }
}

function answerLabel(result: AssistantResult) {
  switch (result.answer_kind) {
    case 'general':
      return 'General model knowledge'
    case 'research':
      return 'Scientific research'
    case 'evidence':
      return 'Retrieved evidence'
    default:
      return 'Response unavailable'
  }
}

function AssistantMarkdown({
  result,
  onSource,
}: {
  result: AssistantResult
  onSource: (source: AssistantSource) => void
}) {
  const sources = new Map(
    result.sources.map(source => [
      source.reference,
      source,
    ]),
  )

  const answer = result.answer_kind === 'general'
    ? result.answer
    : result.answer.replace(
        /\[(P\d+)\]/g,
        (match, reference: string) =>
          sources.has(reference)
            ? `[${reference}](#rh-source-${reference})`
            : match,
      )

  return (
    <div className="rh-ai-markdown">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        skipHtml
        components={{
          img: () => null,

          a: ({ href, children }) => {
            const reference = href?.match(
              /^#rh-source-(P\d+)$/,
            )?.[1]

            const source = reference
              ? sources.get(reference)
              : undefined

            if (source) {
              return (
                <button
                  type="button"
                  className="rh-ai-citation"
                  onClick={() => onSource(source)}
                  title={source.title}
                >
                  {children}
                </button>
              )
            }

            // Do not make arbitrary model-generated
            // external links executable.
            return <span>{children}</span>
          },
        }}
      >
        {answer}
      </ReactMarkdown>
    </div>
  )
}

export default function ResearchAssistant({
  onExpired,
}: Props) {
  const dialogRef = useRef<HTMLDialogElement>(null)

  const streamRef = useRef<HTMLDivElement>(null)

  const inputRef = useRef<HTMLTextAreaElement>(null)

  const requestRef = useRef<AbortController | null>(null)

  const sourceRequestRef = useRef<AbortController | null>(null)

  const sequenceRef = useRef(0)

  const [turns, setTurns] = useState<Turn[]>([])

  const [conversationId, setConversationId] =
    useState<string>()

  const [draft, setDraft] = useState('')

  const [mode, setMode] =
    useState<AssistantMode>('auto')

  const [busy, setBusy] = useState(false)

  const [pendingQuestion, setPendingQuestion] =
    useState('')

  const [error, setError] = useState('')

  const [expired, setExpired] = useState(false)

  const [copiedId, setCopiedId] =
    useState<number | null>(null)

  const [selectedSource, setSelectedSource] =
    useState<AssistantSource | null>(null)

  const [publication, setPublication] =
    useState<AssistantPublication | null>(null)

  const [sourceLoading, setSourceLoading] =
    useState(false)

  const [sourceError, setSourceError] =
    useState('')

  useEffect(() => {
    return () => {
      requestRef.current?.abort()
      sourceRequestRef.current?.abort()
    }
  }, [])

  useEffect(() => {
    const stream = streamRef.current

    if (stream) {
      stream.scrollTop = stream.scrollHeight
    }
  }, [turns, pendingQuestion, error])

  function openAssistant() {
    if (!dialogRef.current?.open) {
      dialogRef.current?.showModal()
    }

    inputRef.current?.focus()
  }

  function closeAssistant() {
    dialogRef.current?.close()
  }

  function handleError(error: unknown) {
    if (error instanceof AssistantApiError) {
      if (error.status === 401) {
        closeAssistant()
        onExpired()
        return
      }

      if (error.status === 404) {
        setExpired(true)

        setError(
          'This conversation has expired. Select New chat to continue.',
        )

        return
      }

      setError(error.message)

      return
    }

    setError('Something went wrong. Please try again.')
  }

  async function sendQuestion(
    question: string = draft,
  ) {
    const text = question.trim()

    if (
      !text ||
      text.length > 1500 ||
      requestRef.current ||
      expired
    ) {
      return
    }

    const controller = new AbortController()

    requestRef.current = controller

    setBusy(true)
    setPendingQuestion(text)
    setError('')
    setCopiedId(null)

    try {
      const result = await assistantApi.chat(
        text,
        mode,
        conversationId,
        controller.signal,
      )

      if (controller.signal.aborted) {
        return
      }

      const id = ++sequenceRef.current

      setConversationId(result.conversation_id)

      setTurns(previous => [
        ...previous,
        {
          id,
          question: text,
          result,
        },
      ])

      setDraft('')
    } catch (error) {
      if (!controller.signal.aborted) {
        setDraft(text)
        handleError(error)
      }
    } finally {
      if (!controller.signal.aborted) {
        setBusy(false)
        setPendingQuestion('')
      }

      if (requestRef.current === controller) {
        requestRef.current = null
      }
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    void sendQuestion()
  }

  function handleKeyboard(
    event: KeyboardEvent<HTMLTextAreaElement>,
  ) {
    if (
      event.key === 'Enter' &&
      !event.shiftKey &&
      !event.nativeEvent.isComposing
    ) {
      event.preventDefault()

      if (!busy) {
        void sendQuestion()
      }
    }
  }

  function closeSource() {
    sourceRequestRef.current?.abort()

    setSelectedSource(null)
    setPublication(null)
    setSourceError('')
    setSourceLoading(false)
  }

  async function openSource(source: AssistantSource) {
    sourceRequestRef.current?.abort()

    const controller = new AbortController()

    sourceRequestRef.current = controller

    setSelectedSource(source)
    setPublication(null)
    setSourceError('')
    setSourceLoading(true)

    try {
      const result = await assistantApi.publication(
        source.paper_id,
        controller.signal,
      )

      if (!controller.signal.aborted) {
        setPublication(result)
      }
    } catch (error) {
      if (controller.signal.aborted) return

      if (
        error instanceof AssistantApiError &&
        error.status === 401
      ) {
        closeAssistant()
        onExpired()
      } else {
        setSourceError(
          'The publication details could not be loaded. Retrieved evidence is shown below.',
        )
      }
    } finally {
      if (!controller.signal.aborted) {
        setSourceLoading(false)
      }

      if (sourceRequestRef.current === controller) {
        sourceRequestRef.current = null
      }
    }
  }

  async function newChat() {
    if (requestRef.current) return

    const controller = new AbortController()

    requestRef.current = controller

    setBusy(true)
    setError('')

    try {
      if (conversationId) {
        try {
          await assistantApi.reset(
            conversationId,
            controller.signal,
          )
        } catch (error) {
          if (
            !(error instanceof AssistantApiError) ||
            error.status !== 404
          ) {
            throw error
          }
        }
      }

      if (controller.signal.aborted) return

      setConversationId(undefined)
      setTurns([])
      setDraft('')
      setExpired(false)
      setCopiedId(null)

      closeSource()
    } catch (error) {
      if (!controller.signal.aborted) {
        handleError(error)
      }
    } finally {
      if (!controller.signal.aborted) {
        setBusy(false)
      }

      if (requestRef.current === controller) {
        requestRef.current = null
      }
    }
  }

  async function copyAnswer(turn: Turn) {
    try {
      await navigator.clipboard.writeText(
        turn.result.answer,
      )

      setCopiedId(turn.id)
    } catch {
      setError('Unable to copy the answer.')
    }
  }

  return (
    <>
      <button
        type="button"
        className="rh-ai-launcher"
        onClick={openAssistant}
        aria-label="Open ResearchHub AI"
      >
        <Icon name="chat" size={22} />
        <span>ResearchHub AI</span>
      </button>

      <dialog
        ref={dialogRef}
        className="rh-ai-dialog"
        aria-labelledby="rh-ai-title"
      >
        <header className="rh-ai-header">
          <div className="rh-ai-brand">
            <div className="rh-ai-brand-icon">
              <Icon name="network" size={23} />
            </div>

            <div>
              <h2 id="rh-ai-title">
                ResearchHub AI
              </h2>

              <p>Your intelligent research companion</p>
            </div>
          </div>

          <div className="rh-ai-header-actions">
            <button
              type="button"
              className="rh-ai-new"
              onClick={() => void newChat()}
              disabled={busy}
            >
              <Icon name="plus" size={17} />
              <span>New chat</span>
            </button>

            <button
              type="button"
              className="rh-ai-icon-button"
              aria-label="Close assistant"
              onClick={closeAssistant}
            >
              <Icon name="close" />
            </button>
          </div>
        </header>

        <div className="rh-ai-body">
          <div className="rh-ai-main">
            <div
              className="rh-ai-stream"
              ref={streamRef}
            >
              {turns.length === 0 &&
                !pendingQuestion && (
                  <section className="rh-ai-welcome">
                    <div className="rh-ai-welcome-mark">
                      <Icon name="network" size={38} />
                    </div>

                    <span className="rh-ai-eyebrow">
                      YOUR RESEARCH COMPANION
                    </span>

                    <h1>
                      Curiosity starts here.
                    </h1>

                    <p>
                      Ask a question, explore an idea,
                      discover publications or get help
                      with your research.
                    </p>

                    <div className="rh-ai-examples">
                      {EXAMPLES.map(example => (
                        <button
                          key={example.title}
                          type="button"
                          disabled={busy || expired}
                          className="rh-ai-example"
                          onClick={() =>
                            void sendQuestion(
                              example.question,
                            )
                          }
                        >
                          <Icon
                            name={example.icon}
                            size={20}
                          />

                          <strong>
                            {example.title}
                          </strong>

                          <span>
                            {example.description}
                          </span>

                          <div className="rh-ai-example-arrow">
                            <Icon
                              name="arrow"
                              size={15}
                            />
                          </div>
                        </button>
                      ))}
                    </div>
                  </section>
                )}

              {turns.map(turn => (
                <article
                  className="rh-ai-turn"
                  key={turn.id}
                >
                  <div className="rh-ai-user-row">
                    <div className="rh-ai-user-message">
                      {turn.question}
                    </div>
                  </div>

                  <div className="rh-ai-answer">
                    <div className="rh-ai-answer-heading">
                      <span className="rh-ai-avatar">
                        <Icon
                          name="network"
                          size={17}
                        />
                      </span>

                      <div>
                        <strong>ResearchHub AI</strong>
                        <span className="rh-ai-answer-type">
                          {answerLabel(turn.result)}
                        </span>
                      </div>
                    </div>

                    {turn.result.activity.length > 0 && (
                      <details className="rh-ai-activity">
                        <summary>
                          Research activity
                          <span>
                            {turn.result.activity.length}
                            {' '}tool calls
                          </span>
                        </summary>

                        <div className="rh-ai-activity-rows">
                          {turn.result.activity.map(
                            (step, index) => (
                              <div
                                key={index}
                                className="rh-ai-activity-row"
                              >
                                <span
                                  className={
                                    step.status === 'ok'
                                      ? 'rh-ai-activity-success'
                                      : 'rh-ai-activity-error'
                                  }
                                >
                                  <Icon
                                    name={
                                      step.status === 'ok'
                                        ? 'check'
                                        : 'close'
                                    }
                                    size={15}
                                  />
                                </span>

                                <div>
                                  <strong>
                                    {TOOL_LABELS[step.tool]
                                      ?? step.tool}
                                  </strong>

                                  <small>
                                    {step.status === 'ok'
                                      ? 'Executed'
                                      : 'Could not complete'}
                                    {' · '}
                                    {step.reference_count}
                                    {' '}sources
                                  </small>
                                </div>

                                <span>
                                  {(step.duration_ms / 1000)
                                    .toFixed(2)}s
                                </span>
                              </div>
                            ),
                          )}
                        </div>
                      </details>
                    )}

                    <AssistantMarkdown
                      result={turn.result}
                      onSource={source =>
                        void openSource(source)
                      }
                    />

                    {turn.result.sources.length > 0 && (
                      <section className="rh-ai-sources">
                        <div className="rh-ai-section-label">
                          REFERENCED PUBLICATIONS
                          <span>
                            {turn.result.sources.length}
                          </span>
                        </div>

                        {turn.result.sources.map(source => (
                          <button
                            type="button"
                            key={source.reference}
                            className="rh-ai-source"
                            onClick={() =>
                              void openSource(source)
                            }
                          >
                            <span className="rh-ai-source-icon">
                              <Icon name="paper" size={20} />
                            </span>

                            <span>
                              <strong>
                                {source.title}
                              </strong>

                              <small>
                                {source.reference}
                                {' · '}
                                {source.evidence_types
                                  .map(
                                    type =>
                                      EVIDENCE_LABELS[type]
                                      ?? type,
                                  )
                                  .join(' · ')}
                              </small>
                            </span>

                            <Icon name="arrow" size={17} />
                          </button>
                        ))}
                      </section>
                    )}

                    {turn.result.limitations.length > 0 && (
                      <details className="rh-ai-limitations">
                        <summary>
                          Response limitations
                        </summary>

                        <ul>
                          {turn.result.limitations.map(
                            (limitation, index) => (
                              <li key={index}>
                                {limitation}
                              </li>
                            ),
                          )}
                        </ul>
                      </details>
                    )}

                    <footer className="rh-ai-answer-footer">
                      <button
                        type="button"
                        className="rh-ai-copy"
                        onClick={() =>
                          void copyAnswer(turn)
                        }
                      >
                        <Icon
                          name={
                            copiedId === turn.id
                              ? 'check'
                              : 'copy'
                          }
                          size={15}
                        />

                        {copiedId === turn.id
                          ? 'Copied'
                          : 'Copy'}
                      </button>

                      <span>
                        {(turn.result.metrics.total_time_ms
                          / 1000).toFixed(2)}s
                        {' · '}
                        Local AI
                      </span>
                    </footer>
                  </div>
                </article>
              ))}

              {pendingQuestion && (
                <article className="rh-ai-turn">
                  <div className="rh-ai-user-row">
                    <div className="rh-ai-user-message">
                      {pendingQuestion}
                    </div>
                  </div>

                  <div
                    className="rh-ai-pending"
                    role="status"
                    aria-live="polite"
                  >
                    <span className="rh-ai-avatar">
                      <Icon name="network" size={17} />
                    </span>

                    <div>
                      <strong>
                        Preparing your response
                      </strong>

                      <small>
                        The local model is processing
                        your question.
                      </small>
                    </div>

                    <div
                      className="rh-ai-dots"
                      aria-hidden="true"
                    >
                      <i />
                      <i />
                      <i />
                    </div>
                  </div>
                </article>
              )}
            </div>

            <div className="rh-ai-composer-area">
              {error && (
                <div
                  className="rh-ai-error"
                  role="alert"
                >
                  {error}
                </div>
              )}

              <form
                className="rh-ai-composer"
                onSubmit={submit}
              >
                <textarea
                  ref={inputRef}
                  value={draft}
                  maxLength={1500}
                  disabled={busy || expired}
                  onChange={event =>
                    setDraft(event.target.value)
                  }
                  onKeyDown={handleKeyboard}
                  placeholder="Ask anything..."
                  aria-label="Ask ResearchHub AI"
                  rows={3}
                />

                <div className="rh-ai-composer-footer">
                  <div className="rh-ai-mode">
                    <Icon
                      name="network"
                      size={16}
                    />

                    <select
                      value={mode}
                      disabled={busy}
                      aria-label="Assistant response mode"
                      onChange={event =>
                        setMode(
                          event.target.value as AssistantMode,
                        )
                      }
                    >
                      <option value="auto">
                        Automatic
                      </option>

                      <option value="synthesis">
                        Research
                      </option>

                      <option value="evidence">
                        Quick evidence
                      </option>
                    </select>
                  </div>

                  <span className="rh-ai-character-count">
                    {draft.length}/1500
                  </span>

                  <button
                    type="submit"
                    className="rh-ai-send"
                    aria-label="Send message"
                    disabled={
                      busy ||
                      expired ||
                      !draft.trim()
                    }
                  >
                    <Icon name="send" size={20} />
                  </button>
                </div>
              </form>

              <p className="rh-ai-disclaimer">
                Local AI can make mistakes.
                Verify important scientific claims.
                Conversation context is temporary.
              </p>
            </div>
          </div>

          {selectedSource && (
            <aside
              className="rh-ai-source-panel"
              aria-label="Publication evidence"
            >
              <div className="rh-ai-source-panel-top">
                <span className="rh-ai-eyebrow">
                  PUBLICATION {selectedSource.reference}
                </span>

                <button
                  type="button"
                  className="rh-ai-icon-button"
                  aria-label="Close publication evidence"
                  onClick={closeSource}
                >
                  <Icon name="close" size={18} />
                </button>
              </div>

              <h3>
                {publication?.title
                  ?? selectedSource.title}
              </h3>

              <div className="rh-ai-evidence-types">
                {selectedSource.evidence_types.map(type => (
                  <span key={type}>
                    {EVIDENCE_LABELS[type] ?? type}
                  </span>
                ))}
              </div>

              {sourceLoading && (
                <p role="status">
                  Loading publication details...
                </p>
              )}

              {sourceError && (
                <p role="alert">{sourceError}</p>
              )}

              {(publication?.abstract ||
                selectedSource.abstract_excerpt) && (
                <>
                  <h4>
                    {publication?.abstract
                      ? 'Catalog abstract'
                      : 'Retrieved abstract excerpt'}
                  </h4>

                  <p>
                    {publication?.abstract
                      ?? selectedSource.abstract_excerpt}
                  </p>
                </>
              )}

              {selectedSource.article_excerpt && (
                <>
                  <h4>Licensed article excerpt</h4>

                  <p>
                    {selectedSource.article_excerpt}
                  </p>

                  {selectedSource.attribution && (
                    <p className="rh-ai-attribution">
                      {selectedSource.attribution}
                    </p>
                  )}
                </>
              )}

              {selectedSource.recommendation_summary && (
                <>
                  <h4>Recommendation evidence</h4>
                  <p>
                    {selectedSource.recommendation_summary}
                  </p>
                </>
              )}

              {selectedSource.access_note && (
                <p>{selectedSource.access_note}</p>
              )}

              {safeUrl(selectedSource.source_url) && (
                <a
                  className="rh-ai-external"
                  href={safeUrl(selectedSource.source_url)}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  Open original article
                  <Icon name="arrow" size={16} />
                </a>
              )}

              {safeUrl(selectedSource.license_url) && (
                <a
                  className="rh-ai-external"
                  href={safeUrl(selectedSource.license_url)}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  View article license
                  <Icon name="arrow" size={16} />
                </a>
              )}
            </aside>
          )}
        </div>
      </dialog>
    </>
  )
}
