export interface User {
  id: string
  email: string
  full_name: string
  created_at: string
  onboarding_completed: boolean
}

export interface AuthResponse {
  access_token: string
  token_type: string
  expires_at: string
  user: User
}

export interface ResearchDomain {
  domain: string
  topics: string[]
}

export interface InterestsResponse {
  interests: string[]
  onboarding_completed: boolean
  onboarding_completed_at: string | null
}

export interface ResearchTopic {
  domain: string
  topic: string
}

export interface ExplanationReason {
  type: string
  title: string
  text: string
}

export interface ModelContribution {
  model: string
  configured_weight: number
  effective_weight: number
  raw_score: number
  normalized_score: number
  weighted_contribution: number
  contribution_percentage: number
}

export interface Recommendation {
  paper_id: number
  title: string
  rank: number
  abstract_preview: string
  source: string
  strategy: string
  ranking_source: string
  hybrid_score: number | null
  ranking_score: number
  dominant_model: string | null
  research_topics: ResearchTopic[]
  explanation: {
    available: boolean
    summary: string
    reasons: ExplanationReason[]
    model_contributions: ModelContribution[]
  }
}

export interface RecommendationsResponse {
  strategy: string
  ranking_source: string
  declared_interests: string[]
  history_size: number
  personalized_count: number
  fallback_count: number
  recommendation_count: number
  total_time_ms: number
  recommendations: Recommendation[]
}

export class ApiError extends Error {
  status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

const TOKEN_KEY = 'researchhub.session'

export function getToken(): string | null {
  return sessionStorage.getItem(TOKEN_KEY)
}

export function saveToken(token: string): void {
  sessionStorage.setItem(TOKEN_KEY, token)
}

export function clearToken(): void {
  sessionStorage.removeItem(TOKEN_KEY)
}

export function errorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : 'Something went wrong. Please try again.'
}

export async function request<T>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const headers = new Headers(options.headers)

  headers.set('Accept', 'application/json')

  if (options.body) {
    headers.set('Content-Type', 'application/json')
  }

  const token = getToken()

  if (token) {
    headers.set('Authorization', `Bearer ${token}`)
  }

  let response: Response

  try {
    response = await fetch(`/api${path}`, {
      ...options,
      headers,
      cache: 'no-store',
    })
  } catch {
    throw new ApiError(
      'Cannot connect to ResearchHub. Check that the backend is running.',
      0
    )
  }

  if (!response.ok) {
    const body = await response.json().catch(() => null)

    const message =
      typeof body?.detail === 'string'
        ? body.detail
        : `Request failed (${response.status}).`

    throw new ApiError(message, response.status)
  }

  if (response.status === 204) {
    return undefined as T
  }

  return response.json() as Promise<T>
}

export const api = {
  register: (email: string, full_name: string, password: string) =>
    request<AuthResponse>('/auth/register', {
      method: 'POST',
      body: JSON.stringify({ email, full_name, password }),
    }),

  login: (email: string, password: string) =>
    request<AuthResponse>('/auth/login', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    }),

  me: () => request<User>('/auth/me'),

  logout: () =>
    request<void>('/auth/logout', {
      method: 'POST',
    }),

  topics: () =>
    request<ResearchDomain[]>('/profile/topics'),

  interests: () =>
    request<InterestsResponse>('/profile/interests'),

  updateInterests: (interests: string[], skip = false) =>
    request<InterestsResponse>('/profile/interests', {
      method: 'PUT',
      body: JSON.stringify({ interests, skip }),
    }),

  recommendations: (strategy = 'optimized_hybrid', k = 10) =>
    request<RecommendationsResponse>(
      `/recommendations?strategy=${encodeURIComponent(strategy)}&k=${k}`
    ),
}
