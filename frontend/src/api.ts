// Small typed wrapper around fetch for the DocuMind API.
import type { ChatMessage, ChatResponse, Conversation, DocumentInfo, User } from './types'

const API_URL = (import.meta.env.VITE_API_URL as string | undefined) ?? 'http://localhost:8000/api/v1'
const TOKEN_KEY = 'documind.token'

export class ApiError extends Error {
  readonly status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

// NOTE: localStorage is readable by any script on the page, so an XSS bug could
// steal the token. An httpOnly cookie is safer; this is a documented trade-off
// for a local, single-origin demo app (see docs/security.md).
export const tokenStore = {
  get: () => localStorage.getItem(TOKEN_KEY),
  set: (token: string) => localStorage.setItem(TOKEN_KEY, token),
  clear: () => localStorage.removeItem(TOKEN_KEY),
}

let onUnauthorized: () => void = () => {}
export function setUnauthorizedHandler(handler: () => void) {
  onUnauthorized = handler
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  const token = tokenStore.get()
  if (token) headers.set('Authorization', `Bearer ${token}`)
  if (init.body && typeof init.body === 'string') headers.set('Content-Type', 'application/json')

  let response: Response
  try {
    response = await fetch(`${API_URL}${path}`, { ...init, headers })
  } catch {
    throw new ApiError(0, 'Cannot reach the DocuMind server. Is the backend running?')
  }
  if (response.status === 401 && token) onUnauthorized()
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new ApiError(response.status, body?.error?.message ?? `Request failed (${response.status})`)
  }
  return response.status === 204 ? (undefined as T) : ((await response.json()) as T)
}

export const api = {
  register: (email: string, password: string) =>
    request<User>('/auth/register', { method: 'POST', body: JSON.stringify({ email, password }) }),

  login: async (email: string, password: string) => {
    const form = new URLSearchParams({ username: email, password })
    const { access_token } = await request<{ access_token: string }>('/auth/login', {
      method: 'POST',
      body: form,
    })
    tokenStore.set(access_token)
  },

  me: () => request<User>('/auth/me'),

  listDocuments: () => request<DocumentInfo[]>('/documents'),
  uploadDocument: (file: File) => {
    const body = new FormData()
    body.append('file', file)
    return request<DocumentInfo>('/documents', { method: 'POST', body })
  },
  deleteDocument: (id: string) => request<void>(`/documents/${id}`, { method: 'DELETE' }),

  ask: (question: string, conversationId: string | null, documentIds: string[] | null) =>
    request<ChatResponse>('/chat', {
      method: 'POST',
      body: JSON.stringify({
        question,
        conversation_id: conversationId,
        document_ids: documentIds && documentIds.length > 0 ? documentIds : null,
      }),
    }),

  listConversations: () => request<Conversation[]>('/conversations'),
  getConversation: (id: string) =>
    request<Conversation & { messages: ChatMessage[] }>(`/conversations/${id}`),
  deleteConversation: (id: string) => request<void>(`/conversations/${id}`, { method: 'DELETE' }),
}
