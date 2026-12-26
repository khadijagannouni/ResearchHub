import { request } from './api'
import type { ResearchTopic } from './api'

export interface Paper {
  paper_id: number
  title: string
  abstract_preview: string
  source: string
  citeulike_id?: string | null
  research_topics: ResearchTopic[]
}

export interface PaperDetail extends Paper {
  abstract: string
}

export interface LibraryState {
  paper_id: number
  saved: boolean
  selected: boolean
  read: boolean
  saved_at: string | null
  selected_at: string | null
  read_at: string | null
}

export interface LibraryPaper extends Paper, LibraryState {}

export interface PaperPage<T> {
  publications: T[]
  total: number
  limit: number
  offset: number
  has_more: boolean
}

export type LibraryStatus =
  'all' | 'saved' | 'selected' | 'read'

export type LibraryAction =
  'saved' | 'selected' | 'read'

export type Strategy =
  'optimized_hybrid' |
  'diversity' |
  'discovery' |
  'topic_popularity'

export const workspaceApi = {

  search: (
    query: string,
    domain: string,
    topic: string,
    offset = 0,
    limit = 12
  ) => {
    const params = new URLSearchParams({
      limit: String(limit),
      offset: String(offset),
    })

    if (query) params.set('q', query)
    if (domain) params.set('domain', domain)
    if (topic) params.set('topic', topic)

    return request<PaperPage<Paper>>(
      `/publications?${params.toString()}`
    )
  },

  detail: (id: number) =>
    request<PaperDetail>(`/publications/${id}`),

  library: (
    status: LibraryStatus = 'all',
    offset = 0,
    limit = 12
  ) =>
    request<PaperPage<LibraryPaper>>(
      `/library?status=${status}&offset=${offset}&limit=${limit}`
    ),

  libraryState: (id: number) =>
    request<LibraryState>(`/library/${id}`),

  updateLibrary: (
    id: number,
    action: LibraryAction,
    value: boolean
  ) =>
    request<LibraryState>(`/library/${id}`, {
      method: 'PUT',
      body: JSON.stringify({ [action]: value }),
    }),

  view: (id: number) =>
    request<void>(`/library/${id}/view`, {
      method: 'POST',
    }),
}
