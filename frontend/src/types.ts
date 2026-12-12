// Shapes of the JSON the backend returns (see backend/app/schemas/).

export type DocumentStatus = 'pending' | 'processing' | 'ready' | 'failed'

export interface DocumentInfo {
  id: string
  filename: string
  content_type: string
  size_bytes: number
  status: DocumentStatus
  page_count: number | null
  page_numbering: 'exact' | 'approximate' | 'none' | null
  language: string | null
  chunk_count: number
  warnings: string[]
  error_message: string | null
  created_at: string
}

export interface Citation {
  source_number: number
  chunk_id: string
  document_id: string
  document_name: string
  page_start: number
  page_end: number
  page_numbering: string | null
  text: string
  score: number | null
}

export interface ChatResponse {
  conversation_id: string
  message_id: string
  answer: string
  language: string
  citations: Citation[]
  insufficient_evidence: boolean
  grounded: boolean
  standalone_question: string
  timings_ms: Record<string, number>
}

export interface Conversation {
  id: string
  title: string
  created_at: string
  updated_at: string
}

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  language: string | null
  citations: Citation[]
  insufficient_evidence: boolean
  // Only present for answers received in this session:
  grounded?: boolean
  timings_ms?: Record<string, number>
}

export interface User {
  id: string
  email: string
}
