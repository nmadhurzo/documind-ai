import { useRef, useState, type DragEvent } from 'react'
import { formatBytes } from '../lib/format'
import type { Conversation, DocumentInfo } from '../types'

const STATUS_STYLES: Record<DocumentInfo['status'], string> = {
  pending: 'bg-slate-100 text-slate-600',
  processing: 'bg-amber-100 text-amber-800',
  ready: 'bg-emerald-100 text-emerald-800',
  failed: 'bg-red-100 text-red-700',
}

interface Props {
  email: string
  documents: DocumentInfo[]
  selectedIds: Set<string>
  onToggleSelected: (id: string) => void
  onUpload: (files: FileList) => void
  onDeleteDocument: (doc: DocumentInfo) => void
  uploadError: string | null
  conversations: Conversation[]
  activeConversationId: string | null
  onOpenConversation: (id: string) => void
  onNewConversation: () => void
  onDeleteConversation: (id: string) => void
  onSignOut: () => void
}

export function Sidebar(props: Props) {
  const fileInput = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)

  function onDrop(event: DragEvent) {
    event.preventDefault()
    setDragging(false)
    if (event.dataTransfer.files.length) props.onUpload(event.dataTransfer.files)
  }

  return (
    <aside className="flex h-full w-80 shrink-0 flex-col border-r border-slate-200 bg-white">
      <div className="flex items-center gap-3 border-b border-slate-200 px-4 py-3">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-brand-600 text-sm font-bold text-white">D</div>
        <div className="min-w-0 flex-1">
          <div className="text-sm font-semibold">DocuMind AI</div>
          <div className="truncate text-xs text-slate-500">{props.email}</div>
        </div>
        <button onClick={props.onSignOut} className="text-xs text-slate-500 hover:text-slate-900">
          Sign out
        </button>
      </div>

      <section className="flex min-h-0 flex-1 flex-col px-4 pt-4">
        <h2 className="mb-2 text-xs font-semibold tracking-wide text-slate-500 uppercase">Documents</h2>
        <div
          onDragOver={(e) => {
            e.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          onClick={() => fileInput.current?.click()}
          className={`mb-3 cursor-pointer rounded-xl border-2 border-dashed px-3 py-4 text-center text-sm transition ${
            dragging ? 'border-brand-500 bg-brand-50' : 'border-slate-200 hover:border-brand-500 hover:bg-slate-50'
          }`}
        >
          <span className="font-medium text-brand-600">Upload</span> or drop files
          <div className="text-xs text-slate-500">PDF, DOCX, TXT · max 20 MB</div>
          <input
            ref={fileInput}
            type="file"
            multiple
            accept=".pdf,.docx,.txt"
            className="hidden"
            onChange={(e) => {
              if (e.target.files?.length) props.onUpload(e.target.files)
              e.target.value = ''
            }}
          />
        </div>
        {props.uploadError && (
          <p role="alert" className="mb-2 rounded-lg bg-red-50 px-3 py-2 text-xs text-red-700">{props.uploadError}</p>
        )}

        <ul className="-mx-1 min-h-0 flex-1 space-y-1 overflow-y-auto pb-2">
          {props.documents.length === 0 && (
            <li className="px-1 text-sm text-slate-500">No documents yet.</li>
          )}
          {props.documents.map((doc) => (
            <li key={doc.id} className="group rounded-lg px-1 py-1.5 hover:bg-slate-50">
              <div className="flex items-start gap-2">
                <input
                  type="checkbox"
                  aria-label={`Search only selected documents: ${doc.filename}`}
                  disabled={doc.status !== 'ready'}
                  checked={props.selectedIds.has(doc.id)}
                  onChange={() => props.onToggleSelected(doc.id)}
                  className="mt-1 accent-brand-600"
                />
                <div className="min-w-0 flex-1">
                  <div className="truncate text-sm" title={doc.filename}>{doc.filename}</div>
                  <div className="mt-0.5 flex flex-wrap items-center gap-1.5 text-xs text-slate-500">
                    <span className={`rounded px-1.5 py-0.5 font-medium ${STATUS_STYLES[doc.status]}`}>
                      {doc.status === 'processing' || doc.status === 'pending' ? `${doc.status}…` : doc.status}
                    </span>
                    {doc.page_count !== null && <span>{doc.page_count} p.</span>}
                    {doc.language && doc.language !== 'unknown' && <span>{doc.language}</span>}
                    <span>{formatBytes(doc.size_bytes)}</span>
                  </div>
                  {doc.error_message && <div className="mt-1 text-xs text-red-600">{doc.error_message}</div>}
                  {doc.warnings.map((w) => (
                    <div key={w} className="mt-1 text-xs text-amber-700">{w}</div>
                  ))}
                </div>
                <button
                  onClick={() => props.onDeleteDocument(doc)}
                  aria-label={`Delete ${doc.filename}`}
                  className="text-xs text-slate-400 opacity-0 group-hover:opacity-100 focus:opacity-100 hover:text-red-600"
                >
                  Delete
                </button>
              </div>
            </li>
          ))}
        </ul>
      </section>

      <section className="flex max-h-[40%] min-h-0 flex-col border-t border-slate-200 px-4 py-3">
        <div className="mb-2 flex items-center justify-between">
          <h2 className="text-xs font-semibold tracking-wide text-slate-500 uppercase">Conversations</h2>
          <button onClick={props.onNewConversation} className="text-xs font-medium text-brand-600 hover:text-brand-700">
            + New chat
          </button>
        </div>
        <ul className="-mx-1 min-h-0 space-y-0.5 overflow-y-auto">
          {props.conversations.map((c) => (
            <li key={c.id} className="group flex items-center">
              <button
                onClick={() => props.onOpenConversation(c.id)}
                className={`min-w-0 flex-1 truncate rounded-md px-2 py-1.5 text-left text-sm ${
                  c.id === props.activeConversationId ? 'bg-brand-50 font-medium text-brand-700' : 'hover:bg-slate-50'
                }`}
                title={c.title}
              >
                {c.title}
              </button>
              <button
                onClick={() => props.onDeleteConversation(c.id)}
                aria-label="Delete conversation"
                className="px-1 text-xs text-slate-400 opacity-0 group-hover:opacity-100 focus:opacity-100 hover:text-red-600"
              >
                ✕
              </button>
            </li>
          ))}
        </ul>
      </section>
    </aside>
  )
}
