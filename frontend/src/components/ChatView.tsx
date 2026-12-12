import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { formatLocation, formatSeconds, splitAnswer } from '../lib/format'
import type { ChatMessage, Citation } from '../types'

interface Props {
  messages: ChatMessage[]
  pending: string | null // question being answered in THIS conversation
  busy: boolean // an answer is on its way (maybe for another conversation)
  error: string | null
  readyCount: number
  selectedCount: number
  activeCitation: Citation | null
  onAsk: (question: string) => Promise<boolean>
  onOpenCitation: (citation: Citation) => void
}

const EXAMPLES = ['Summarize the main findings.', 'এই ডকুমেন্টের মূল বিষয় কী?', 'What dates or deadlines are mentioned?']

function AssistantMessage({ message, activeCitation, onOpenCitation }: {
  message: ChatMessage
  activeCitation: Citation | null
  onOpenCitation: (c: Citation) => void
}) {
  const byNumber = new Map(message.citations.map((c) => [c.source_number, c]))

  if (message.insufficient_evidence) {
    return (
      <div className="rounded-2xl border border-amber-200 bg-amber-50 px-4 py-3 text-amber-900">
        <div className="mb-1 text-xs font-semibold tracking-wide uppercase">Not found in your documents</div>
        <p className="prose-answer">{message.content}</p>
      </div>
    )
  }

  return (
    <div className="rounded-2xl border border-slate-200 bg-white px-4 py-3 shadow-sm">
      <p className="prose-answer">
        {splitAnswer(message.content).map((segment, i) => {
          if (segment.kind === 'text') return <span key={i}>{segment.text}</span>
          const citation = byNumber.get(segment.source)
          if (!citation) return null
          const active = activeCitation?.chunk_id === citation.chunk_id
          return (
            <button
              key={i}
              onClick={() => onOpenCitation(citation)}
              title={formatLocation(citation)}
              className={`mx-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded px-1 align-text-top text-xs font-semibold transition ${
                active ? 'bg-brand-600 text-white' : 'bg-brand-100 text-brand-700 hover:bg-brand-600 hover:text-white'
              }`}
            >
              {segment.source}
            </button>
          )
        })}
      </p>

      {message.grounded === false && (
        <p className="mt-2 rounded-md bg-amber-50 px-2 py-1 text-xs text-amber-800">
          ⚠ This answer cites no sources. Treat it with caution.
        </p>
      )}

      {message.citations.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-1.5 border-t border-slate-100 pt-3">
          {message.citations.map((c) => (
            <button
              key={c.chunk_id}
              onClick={() => onOpenCitation(c)}
              className="rounded-full border border-slate-200 px-2.5 py-0.5 text-xs text-slate-600 hover:border-brand-500 hover:text-brand-700"
            >
              <span className="font-semibold">[{c.source_number}]</span> {formatLocation(c)}
            </button>
          ))}
        </div>
      )}
      {message.timings_ms?.total !== undefined && (
        <div className="mt-2 text-right text-[11px] text-slate-400">answered in {formatSeconds(message.timings_ms.total)}</div>
      )}
    </div>
  )
}

export function ChatView(props: Props) {
  const [question, setQuestion] = useState('')
  const bottom = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: 'smooth' })
  }, [props.messages.length, props.pending])

  async function submit(event?: FormEvent) {
    event?.preventDefault()
    const q = question.trim()
    if (!q || props.busy) return
    setQuestion('')
    const ok = await props.onAsk(q)
    // Asking failed: give the question back unless the user already typed a new one.
    if (!ok) setQuestion((current) => (current.trim() ? current : q))
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      void submit()
    }
  }

  const scope =
    props.selectedCount > 0
      ? `Searching ${props.selectedCount} selected document${props.selectedCount > 1 ? 's' : ''}`
      : `Searching all ${props.readyCount} ready document${props.readyCount === 1 ? '' : 's'}`

  return (
    <section className="flex min-w-0 flex-1 flex-col">
      <div className="flex-1 overflow-y-auto">
        <div className="mx-auto max-w-3xl space-y-6 px-6 py-8">
          {props.messages.length === 0 && !props.pending && (
            <div className="pt-16 text-center">
              <h2 className="text-xl font-semibold">What would you like to know?</h2>
              <p className="mt-2 text-sm text-slate-500">
                Answers come only from your documents, with page citations. Ask in English or বাংলা.
              </p>
              <div className="mt-6 flex flex-wrap justify-center gap-2">
                {EXAMPLES.map((example) => (
                  <button
                    key={example}
                    disabled={props.readyCount === 0 || props.busy}
                    onClick={() => void props.onAsk(example)}
                    className="rounded-full border border-slate-200 bg-white px-3 py-1.5 text-sm text-slate-600 hover:border-brand-500 disabled:opacity-50"
                  >
                    {example}
                  </button>
                ))}
              </div>
              {props.readyCount === 0 && (
                <p className="mt-4 text-sm text-slate-500">Upload a document on the left to get started.</p>
              )}
            </div>
          )}

          {props.messages.map((m) =>
            m.role === 'user' ? (
              <div key={m.id} className="flex justify-end">
                <div className="prose-answer max-w-[85%] rounded-2xl bg-brand-600 px-4 py-2.5 text-white">{m.content}</div>
              </div>
            ) : (
              <AssistantMessage key={m.id} message={m} activeCitation={props.activeCitation} onOpenCitation={props.onOpenCitation} />
            ),
          )}

          {props.pending && (
            <>
              <div className="flex justify-end">
                <div className="prose-answer max-w-[85%] rounded-2xl bg-brand-600 px-4 py-2.5 text-white">{props.pending}</div>
              </div>
              <div className="flex items-center gap-2 text-sm text-slate-500" aria-live="polite">
                <span className="h-2 w-2 animate-pulse rounded-full bg-brand-500" />
                Searching your documents and writing an answer…
              </div>
            </>
          )}
          {props.error && <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">{props.error}</p>}
          <div ref={bottom} />
        </div>
      </div>

      <form onSubmit={submit} className="border-t border-slate-200 bg-white px-6 py-4">
        <div className="mx-auto max-w-3xl">
          <div className="flex items-end gap-2 rounded-2xl border border-slate-300 bg-white p-2 focus-within:border-brand-500 focus-within:ring-2 focus-within:ring-brand-100">
            <textarea
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={onKeyDown}
              rows={1}
              maxLength={2000}
              placeholder="Ask a question about your documents… / প্রশ্ন লিখুন…"
              className="max-h-40 min-h-[2.5rem] flex-1 resize-none bg-transparent px-2 py-2 outline-none"
            />
            <button
              type="submit"
              disabled={!question.trim() || props.busy}
              className="rounded-xl bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700 disabled:opacity-50"
            >
              Ask
            </button>
          </div>
          <div className="mt-1.5 px-2 text-xs text-slate-500">{scope} · Enter to send, Shift+Enter for a new line</div>
        </div>
      </form>
    </section>
  )
}
