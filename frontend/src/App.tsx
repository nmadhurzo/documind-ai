import { useCallback, useEffect, useRef, useState } from 'react'
import { api, ApiError, setUnauthorizedHandler, tokenStore } from './api'
import { AuthScreen } from './components/AuthScreen'
import { ChatView } from './components/ChatView'
import { CitationPanel } from './components/CitationPanel'
import { Sidebar } from './components/Sidebar'
import type { ChatMessage, Citation, Conversation, DocumentInfo, User } from './types'

const message = (err: unknown) => (err instanceof ApiError ? err.message : 'Something went wrong.')

function Workspace({ user, onSignOut }: { user: User; onSignOut: () => void }) {
  const [documents, setDocuments] = useState<DocumentInfo[]>([])
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set())
  const [uploadError, setUploadError] = useState<string | null>(null)
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [conversationId, setConversationId] = useState<string | null>(null)
  const [messages, setMessages] = useState<ChatMessage[]>([])
  // Bumped whenever the user switches to another conversation (or a new chat),
  // so a slow answer for the conversation they left isn't shown in the new one.
  // (The ref is read in async code; the state copy is what rendering uses.)
  const viewVersion = useRef(0)
  const [view, setView] = useState(0)
  const switchView = () => {
    viewVersion.current += 1
    setView(viewVersion.current)
    return viewVersion.current
  }
  // The question being answered, and which conversation view it belongs to.
  const [pending, setPending] = useState<{ question: string; view: number } | null>(null)
  const [chatError, setChatError] = useState<string | null>(null)
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null)

  const refreshDocuments = useCallback(() => api.listDocuments().then(setDocuments).catch(() => {}), [])
  const refreshConversations = useCallback(() => api.listConversations().then(setConversations).catch(() => {}), [])

  useEffect(() => {
    void refreshDocuments()
    void refreshConversations()
  }, [refreshDocuments, refreshConversations])

  // Poll while any document is still being processed in the background.
  const processing = documents.some((d) => d.status === 'pending' || d.status === 'processing')
  useEffect(() => {
    if (!processing) return
    const timer = setInterval(refreshDocuments, 2000)
    return () => clearInterval(timer)
  }, [processing, refreshDocuments])

  async function upload(files: FileList) {
    setUploadError(null)
    for (const file of Array.from(files)) {
      try {
        await api.uploadDocument(file)
      } catch (err) {
        setUploadError(`${file.name}: ${message(err)}`)
      }
      await refreshDocuments()
    }
  }

  async function deleteDocument(doc: DocumentInfo) {
    if (!confirm(`Delete "${doc.filename}"? Its chunks will be removed from search.`)) return
    await api.deleteDocument(doc.id).catch((err) => setUploadError(message(err)))
    setSelectedIds((ids) => {
      const next = new Set(ids)
      next.delete(doc.id)
      return next
    })
    await refreshDocuments()
  }

  function toggleSelected(id: string) {
    setSelectedIds((ids) => {
      const next = new Set(ids)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  async function openConversation(id: string) {
    const version = switchView()
    setChatError(null)
    setActiveCitation(null)
    try {
      const conversation = await api.getConversation(id)
      if (version !== viewVersion.current) return // user moved on meanwhile
      setConversationId(id)
      setMessages(conversation.messages)
    } catch (err) {
      setChatError(message(err))
    }
  }

  function newConversation() {
    switchView()
    setConversationId(null)
    setMessages([])
    setActiveCitation(null)
    setChatError(null)
  }

  async function deleteConversation(id: string) {
    if (!confirm('Delete this conversation? This cannot be undone.')) return
    await api.deleteConversation(id).catch(() => {})
    if (id === conversationId) newConversation()
    await refreshConversations()
  }

  // Resolves to false if asking failed, so the input can give the question back.
  async function ask(question: string): Promise<boolean> {
    const askedIn = viewVersion.current
    const stillHere = () => askedIn === viewVersion.current
    setPending({ question, view: askedIn })
    setChatError(null)
    try {
      const result = await api.ask(question, conversationId, [...selectedIds])
      if (stillHere()) {
        setConversationId(result.conversation_id)
        setMessages((current) => [
          ...current,
          { id: `${result.message_id}-q`, role: 'user', content: question, language: result.language, citations: [], insufficient_evidence: false },
          {
            id: result.message_id,
            role: 'assistant',
            content: result.answer,
            language: result.language,
            citations: result.citations,
            insufficient_evidence: result.insufficient_evidence,
            grounded: result.grounded,
            timings_ms: result.timings_ms,
          },
        ])
        if (result.citations.length > 0) setActiveCitation(result.citations[0])
      }
      await refreshConversations() // the answer is saved either way; it shows up in the list
      return true
    } catch (err) {
      if (stillHere()) setChatError(message(err))
      return false
    } finally {
      setPending(null)
    }
  }

  return (
    <div className="flex h-full">
      <Sidebar
        email={user.email}
        documents={documents}
        selectedIds={selectedIds}
        onToggleSelected={toggleSelected}
        onUpload={upload}
        onDeleteDocument={deleteDocument}
        uploadError={uploadError}
        conversations={conversations}
        activeConversationId={conversationId}
        onOpenConversation={openConversation}
        onNewConversation={newConversation}
        onDeleteConversation={deleteConversation}
        onSignOut={onSignOut}
      />
      <ChatView
        messages={messages}
        pending={pending && pending.view === view ? pending.question : null}
        busy={pending !== null}
        error={chatError}
        readyCount={documents.filter((d) => d.status === 'ready').length}
        selectedCount={selectedIds.size}
        activeCitation={activeCitation}
        onAsk={ask}
        onOpenCitation={setActiveCitation}
      />
      {activeCitation && <CitationPanel citation={activeCitation} onClose={() => setActiveCitation(null)} />}
    </div>
  )
}

export default function App() {
  const [user, setUser] = useState<User | null>(null)
  const [checking, setChecking] = useState(Boolean(tokenStore.get()))

  const signOut = useCallback(() => {
    tokenStore.clear()
    setUser(null)
  }, [])

  const loadUser = useCallback(() => {
    api.me().then(setUser).catch(signOut).finally(() => setChecking(false))
  }, [signOut])

  useEffect(() => {
    setUnauthorizedHandler(signOut)
    if (tokenStore.get()) loadUser()
  }, [loadUser, signOut])

  if (checking) return <div className="flex h-full items-center justify-center text-sm text-slate-500">Loading…</div>
  if (!user) return <AuthScreen onSignedIn={loadUser} />
  // key: remount the workspace on account switch so no state leaks between users.
  return <Workspace key={user.id} user={user} onSignOut={signOut} />
}
