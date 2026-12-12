import type { Citation } from '../types'

export type AnswerSegment = { kind: 'text'; text: string } | { kind: 'cite'; source: number }

// Split "Chlorine was low [1][2]." into text and citation segments so the UI
// can render each [n] as a clickable chip.
export function splitAnswer(answer: string): AnswerSegment[] {
  const segments: AnswerSegment[] = []
  const pattern = /\[(\d+)\]/g
  let last = 0
  for (const match of answer.matchAll(pattern)) {
    const index = match.index ?? 0
    if (index > last) segments.push({ kind: 'text', text: answer.slice(last, index) })
    segments.push({ kind: 'cite', source: Number(match[1]) })
    last = index + match[0].length
  }
  if (last < answer.length) segments.push({ kind: 'text', text: answer.slice(last) })
  return segments
}

// "report.pdf · p. 3", "notes.docx · ~pp. 2–3", "notes.txt"
export function formatLocation(c: Pick<Citation, 'document_name' | 'page_start' | 'page_end' | 'page_numbering'>): string {
  if (c.page_numbering === 'none') return c.document_name
  const approx = c.page_numbering === 'approximate' ? '~' : ''
  const pages = c.page_start === c.page_end ? `p. ${c.page_start}` : `pp. ${c.page_start}–${c.page_end}`
  return `${c.document_name} · ${approx}${pages}`
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export function formatSeconds(ms: number | undefined): string {
  return ms === undefined ? '' : `${(ms / 1000).toFixed(1)} s`
}
