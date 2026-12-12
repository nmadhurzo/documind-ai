import { formatLocation } from '../lib/format'
import type { Citation } from '../types'

export function CitationPanel({ citation, onClose }: { citation: Citation; onClose: () => void }) {
  const approximate = citation.page_numbering === 'approximate'
  return (
    <aside className="flex h-full w-96 shrink-0 flex-col border-l border-slate-200 bg-white" aria-label="Source viewer">
      <div className="flex items-start justify-between gap-3 border-b border-slate-200 px-4 py-3">
        <div className="min-w-0">
          <div className="text-xs font-semibold tracking-wide text-slate-500 uppercase">Source [{citation.source_number}]</div>
          <div className="mt-0.5 truncate text-sm font-medium" title={citation.document_name}>
            {formatLocation(citation)}
          </div>
        </div>
        <button onClick={onClose} aria-label="Close source viewer" className="text-slate-400 hover:text-slate-900">
          ✕
        </button>
      </div>
      <div className="flex-1 overflow-y-auto px-4 py-4">
        <blockquote className="prose-answer border-l-4 border-brand-500 pl-3 text-sm text-slate-700">{citation.text}</blockquote>
        <dl className="mt-4 grid grid-cols-2 gap-y-1 text-xs text-slate-500">
          <dt>Pages</dt>
          <dd>
            {citation.page_numbering === 'none'
              ? 'not paginated (plain text)'
              : `${citation.page_start}${citation.page_end !== citation.page_start ? `–${citation.page_end}` : ''}${approximate ? ' (estimated)' : ''}`}
          </dd>
          {citation.score !== null && (
            <>
              <dt>Relevance</dt>
              <dd>{(citation.score * 100).toFixed(0)}%</dd>
            </>
          )}
        </dl>
        {approximate && (
          <p className="mt-3 text-xs text-slate-500">
            Word files have no fixed pages; page numbers are estimated from page breaks saved in the file.
          </p>
        )}
      </div>
    </aside>
  )
}
