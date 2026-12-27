export type AssistantMode =
  | 'auto'
  | 'synthesis'
  | 'evidence'

export interface AssistantSource {
  reference: string
  paper_id: number
  title: string
  evidence_types: string[]
  abstract_excerpt?: string
  article_excerpt?: string
  article_offset?: number
  recommendation_summary?: string
  source_url?: string | null
  license_url?: string | null
  attribution?: string | null
  access_note?: string
}

export interface AssistantActivity {
  tool: string
  status: string
  duration_ms: number
  reference_count: number
}

export interface AssistantResult {
  conversation_id: string
  question: string
  response_mode: AssistantMode
  answer_kind: 'general' | 'research' | 'evidence' | 'unavailable'
  status: 'completed' | 'evidence_only' | 'insufficient_evidence'
  answer: string
  sources: AssistantSource[]
  retrieved_sources: AssistantSource[]
  activity: AssistantActivity[]
  limitations: string[]
  metrics: {
    model_calls: number
    model_failures?: number
    tool_calls: number
    total_time_ms: number
    model_time_ms?: number
    tool_time_ms?: number
    input_tokens?: number
    output_tokens?: number
  }
}

export interface AssistantPublication {
  paper_id: number
  title: string
  abstract: string
  source: string
}

export class AssistantApiError extends Error {
  status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'AssistantApiError'
    this.status = status
  }
}

async function request<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const token = sessionStorage.getItem('researchhub.session')

  if (!token) {
    throw new AssistantApiError(
      401,
      'Your session has expired.',
    )
  }

  const headers = new Headers(options.headers)

  headers.set('Authorization', `Bearer ${token}`)
  headers.set('Accept', 'application/json')

  if (options.body) {
    headers.set('Content-Type', 'application/json')
  }

  let response: Response

  try {
    response = await fetch(`/api${path}`, {
      ...options,
      headers,
      cache: 'no-store',
    })
  } catch (error) {
    if (options.signal?.aborted) {
      throw error
    }

    throw new AssistantApiError(
      0,
      'Could not connect to ResearchHub. Check that the backend is running.',
    )
  }

  if (!response.ok) {
    const body = await response.json().catch(() => null)

    throw new AssistantApiError(
      response.status,
      typeof body?.detail === 'string'
        ? body.detail
        : 'The request could not be completed.',
    )
  }

  if (response.status === 204) {
    return undefined as T
  }

  return response.json() as Promise<T>
}

export const assistantApi = {
  chat(
    question: string,
    responseMode: AssistantMode,
    conversationId?: string,
    signal?: AbortSignal,
  ) {
    return request<AssistantResult>('/assistant/chat', {
      method: 'POST',
      signal,
      body: JSON.stringify({
        question,
        response_mode: responseMode,
        ...(conversationId
          ? { conversation_id: conversationId }
          : {}),
      }),
    })
  },

  reset(
    conversationId: string,
    signal?: AbortSignal,
  ) {
    return request<void>(
      `/assistant/conversations/${encodeURIComponent(conversationId)}`,
      {
        method: 'DELETE',
        signal,
      },
    )
  },

  publication(
    paperId: number,
    signal?: AbortSignal,
  ) {
    return request<AssistantPublication>(
      `/publications/${paperId}`,
      { signal },
    )
  },
}
