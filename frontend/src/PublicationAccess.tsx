import { useState } from 'react'

import {
  ApiError,
  request,
  errorMessage,
} from './api'


interface PublicationMetadata {
  status: 'matched' | 'not_found' | 'ambiguous'
  title: string
  authors: string
  year: number | null
  journal: string | null
  doi: string | null
  publisher_url: string | null
  repository_url: string | null
  free_full_text_url: string | null
  pdf_url: string | null
  pmcid: string | null
  reader_candidate: boolean
  license: string | null
  metadata_source: string | null
  match_method: string | null
  access_status: string
  unpaywall_checked: boolean
  warnings: string[]
}


interface ArticleBlock {
  kind: 'heading' | 'paragraph' | 'caption' | 'table_row'
  text: string
}


interface ArticleText {
  status: 'available' | 'unavailable'
  reason?: string
  title?: string
  authors?: string
  journal?: string | null
  year?: number | null
  doi?: string | null
  license_url?: string
  attribution?: string
  source_url?: string
  blocks?: ArticleBlock[]
  notice?: string
}


function BookIcon() {
  return (
    <svg
      width="19"
      height="19"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M12 6C8 3 5 4 2 5v15c4-2 7-1 10 1 3-2 6-3 10-1V5c-3-1-6-2-10 1Z" />
      <path d="M12 6v15" />
    </svg>
  )
}


function ExternalIcon() {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M13 5h6v6M19 5l-9 9" />
      <path d="M19 13v6H5V5h6" />
    </svg>
  )
}


function ExternalLink({
  url,
  label,
  primary = false,
}: {
  url: string
  label: string
  primary?: boolean
}) {
  return (
    <a
      className={
        `publication-external-link ${primary ? 'primary' : ''}`
      }
      href={url}
      target="_blank"
      rel="noopener noreferrer"
    >
      {label}
      <ExternalIcon />
    </a>
  )
}


function makeCitation(metadata: PublicationMetadata) {
  return [
    metadata.authors,
    metadata.year ? `(${metadata.year})` : '',
    metadata.title,
    metadata.journal,
    metadata.doi
      ? `https://doi.org/${metadata.doi}`
      : '',
  ].filter(Boolean).join('. ')
}


export default function PublicationAccess({
  paperId,
  onExpired,
}: {
  paperId: number
  onExpired: () => void
}) {
  const [metadata, setMetadata] =
    useState<PublicationMetadata | null>(null)

  const [article, setArticle] =
    useState<ArticleText | null>(null)

  const [loading, setLoading] = useState(false)
  const [reading, setReading] = useState(false)
  const [showReader, setShowReader] = useState(false)
  const [error, setError] = useState('')
  const [copied, setCopied] = useState(false)


  function handleError(err: unknown) {
    if (
      err instanceof ApiError &&
      err.status === 401
    ) {
      onExpired()
      return
    }

    setError(errorMessage(err))
  }


  async function findPublication() {
    if (loading) return

    setLoading(true)
    setError('')
    setCopied(false)

    try {
      const result = await request<PublicationMetadata>(
        `/publications/${paperId}/access`
      )

      setMetadata(result)

    } catch (err) {
      handleError(err)

    } finally {
      setLoading(false)
    }
  }


  async function readArticle() {
    if (reading) return

    if (article?.status === 'available') {
      setShowReader(true)
      return
    }

    setReading(true)
    setError('')

    try {
      const result = await request<ArticleText>(
        `/publications/${paperId}/full-text`
      )

      setArticle(result)

      setShowReader(
        result.status === 'available'
      )

    } catch (err) {
      handleError(err)

    } finally {
      setReading(false)
    }
  }


  async function copyCitation() {
    if (!metadata) return

    setCopied(false)
    setError('')

    try {
      await navigator.clipboard.writeText(
        makeCitation(metadata)
      )

      setCopied(true)

    } catch {
      setError(
        'Clipboard access is unavailable. Select and copy the citation text below.'
      )
    }
  }


  return (
    <section
      className="publication-access"
      aria-label="Publication access and full text"
    >
      <div className="publication-access-heading">

        <div className="publication-access-icon">
          <BookIcon />
        </div>

        <div>
          <h3>Read the original publication</h3>

          <p>
            Find the full article, publication details
            and available open-access copies.
          </p>
        </div>

      </div>

      {!metadata && (
        <button
          className="publication-find-button"
          onClick={findPublication}
          disabled={loading}
        >
          {loading
            ? 'Searching scientific databases…'
            : 'Find full paper'}

          {!loading && <ExternalIcon />}
        </button>
      )}

      {loading && (
        <p
          className="publication-access-note"
          role="status"
        >
          Checking external scientific sources.
        </p>
      )}

      {error && (
        <div className="ws-error" role="alert">
          {error}
        </div>
      )}

      {metadata?.status === 'not_found' && (
        <div className="publication-access-result">
          <strong>No confident publication match found</strong>

          <p>
            We could not identify this publication
            using an exact title match. The original
            CiteULike-a abstract remains available.
          </p>

          <button
            className="ws-link"
            disabled={loading}
            onClick={findPublication}
          >
            Retry lookup
          </button>
        </div>
      )}

      {metadata?.status === 'ambiguous' && (
        <div className="publication-access-result">
          <strong>Multiple possible publications</strong>

          <p>
            More than one external record has this
            title. ResearchHub will not attach a paper
            unless the match is sufficiently clear.
          </p>
        </div>
      )}

      {metadata?.status === 'matched' && (
        <div className="publication-metadata">

          <div className="publication-access-status">
            <span className="publication-status-dot" />

            {metadata.access_status === 'free_copy_found'
              ? 'Free full-text link located'
              : 'Publication record located'}
          </div>

          <h4>{metadata.title}</h4>

          {metadata.authors && (
            <p className="publication-authors">
              {metadata.authors}
            </p>
          )}

          <div className="publication-bibliography">
            {metadata.journal && (
              <span>{metadata.journal}</span>
            )}

            {metadata.year && (
              <span>{metadata.year}</span>
            )}
          </div>

          {metadata.doi && (
            <p className="publication-doi">
              DOI: {metadata.doi}
            </p>
          )}

          <div className="publication-reading-actions">

            {metadata.reader_candidate && (
              <button
                className="publication-find-button"
                disabled={reading}
                onClick={readArticle}
              >
                <BookIcon />

                {reading
                  ? 'Retrieving article…'
                  : 'Read article in ResearchHub'}
              </button>
            )}

            {metadata.free_full_text_url && (
              <ExternalLink
                url={metadata.free_full_text_url}
                label="Read full paper"
                primary={!metadata.reader_candidate}
              />
            )}

            {metadata.pdf_url && (
              <ExternalLink
                url={metadata.pdf_url}
                label="Open PDF"
              />
            )}

            {metadata.repository_url &&
              metadata.repository_url !==
                metadata.free_full_text_url && (
              <ExternalLink
                url={metadata.repository_url}
                label="Repository record"
              />
            )}

            {metadata.publisher_url && (
              <ExternalLink
                url={metadata.publisher_url}
                label="Original publisher"
              />
            )}

          </div>

          {metadata.access_status !==
            'free_copy_found' && (
            <p className="publication-access-note">
              A freely accessible copy has not been
              confirmed by the services checked.
              Publisher or institutional access may be required.
            </p>
          )}

          {article?.status === 'unavailable' && (
            <p
              className="publication-access-note"
              role="status"
            >
              {article.reason}
            </p>
          )}

          {metadata.warnings.map(warning => (
            <p
              key={warning}
              className="publication-access-note"
            >
              {warning}
            </p>
          ))}

          <div className="publication-citation">
            <div className="publication-citation-heading">
              <strong>Publication citation</strong>

              <button
                className="ws-link"
                onClick={copyCitation}
              >
                {copied ? 'Copied' : 'Copy citation'}
              </button>
            </div>

            <p>{makeCitation(metadata)}</p>

            <span>
              Metadata from {metadata.metadata_source}.
              Matched by normalized publication title.
            </span>
          </div>

        </div>
      )}

      {showReader &&
        article?.status === 'available' && (
        <article className="publication-reader">

          <header className="publication-reader-header">
            <div>
              <span className="publication-reader-label">
                ARTICLE READER
              </span>

              <h3>{article.title}</h3>
            </div>

            <button
              className="ws-button"
              onClick={() => setShowReader(false)}
            >
              Close reader
            </button>
          </header>

          {article.authors && (
            <p className="publication-authors">
              {article.authors}
            </p>
          )}

          <div className="publication-reader-notice">
            {article.notice}
          </div>

          <div className="publication-reader-body">
            {article.blocks?.map((block, index) => {
              if (block.kind === 'heading') {
                return (
                  <h4 key={index}>
                    {block.text}
                  </h4>
                )
              }

              return (
                <p
                  key={index}
                  className={
                    `reader-block-${block.kind}`
                  }
                >
                  {block.text}
                </p>
              )
            })}
          </div>

          <footer className="publication-reader-footer">

            {article.attribution && (
              <p>{article.attribution}</p>
            )}

            {article.license_url && (
              <ExternalLink
                url={article.license_url}
                label="Article license"
              />
            )}

            {article.source_url && (
              <ExternalLink
                url={article.source_url}
                label="Original article"
              />
            )}

          </footer>

        </article>
      )}

    </section>
  )
}
