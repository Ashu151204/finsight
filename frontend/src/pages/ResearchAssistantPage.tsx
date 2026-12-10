import React, { useEffect, useState } from 'react'
import {
  AlertTriangle,
  BookOpen,
  ChevronDown,
  ChevronUp,
  Clock,
  Filter,
  Loader2,
  MessageSquarePlus,
  Send,
  ShieldCheck,
} from 'lucide-react'
import { api } from '../api/client'
import type { ChatMessage, Citation, ConversationSummary, DocumentItem } from '../types'

interface Props {
  initialPrompt?: string | null
  onClearInitialPrompt?: () => void
}

export const ResearchAssistantPage: React.FC<Props> = ({
  initialPrompt,
  onClearInitialPrompt,
}) => {
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [conversations, setConversations] = useState<ConversationSummary[]>([])
  const [activeConvId, setActiveConvId] = useState<string | null>(null)
  const [messages, setMessages] = useState<ChatMessage[]>([])

  const [question, setQuestion] = useState('')
  const [companyFilter, setCompanyFilter] = useState('')
  const [yearFilter, setYearFilter] = useState('')
  const [selectedDocId, setSelectedDocId] = useState('')
  const [retrievalMode, setRetrievalMode] = useState('hybrid_rerank')

  const [sending, setSending] = useState(false)
  const [errorBanner, setErrorBanner] = useState<{
    message: string
    evidence?: Citation[]
  } | null>(null)
  const [expandedCitations, setExpandedCitations] = useState<Record<string, boolean>>({})

  const loadSidebar = async () => {
    const [docs, convs] = await Promise.all([api.listDocuments(), api.listConversations()])
    setDocuments(docs)
    setConversations(convs)
    if (!activeConvId && convs.length > 0) {
      await openConversation(convs[0].conversation_id)
    }
  }

  useEffect(() => {
    loadSidebar().catch(() => {})
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    if (initialPrompt) {
      setQuestion(initialPrompt)
      onClearInitialPrompt?.()
    }
  }, [initialPrompt, onClearInitialPrompt])

  const openConversation = async (convId: string) => {
    setActiveConvId(convId)
    setErrorBanner(null)
    const hist = await api.getConversationHistory(convId)
    setMessages(hist.messages)
  }

  const handleNewChat = () => {
    setActiveConvId(null)
    setMessages([])
    setErrorBanner(null)
  }

  const handleSend = async (e?: React.FormEvent) => {
    e?.preventDefault()
    const trimmed = question.trim()
    if (!trimmed || sending) return

    try {
      setSending(true)
      setErrorBanner(null)
      const res = await api.queryChat({
        question: trimmed,
        conversation_id: activeConvId,
        company: companyFilter || null,
        financial_year: yearFilter || null,
        document_ids: selectedDocId ? [selectedDocId] : null,
        retrieval_mode: retrievalMode,
      })
      setActiveConvId(res.conversation_id)
      setMessages((prev) => [...prev, res])
      setQuestion('')
      const convs = await api.listConversations()
      setConversations(convs)
    } catch (err) {
      const eObj = err as Error & { payload?: { retrieved_evidence?: Citation[] } }
      setErrorBanner({
        message: eObj.message,
        evidence: eObj.payload?.retrieved_evidence,
      })
    } finally {
      setSending(false)
    }
  }

  const companies = Array.from(new Set(documents.map((d) => d.company))).sort()
  const years = Array.from(new Set(documents.map((d) => d.financial_year))).sort()

  const toggleCitationBlock = (key: string) => {
    setExpandedCitations((prev) => ({ ...prev, [key]: !prev[key] }))
  }

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-4">
      {/* Left Sidebar: Conversations & Retrieval Filters */}
      <div className="space-y-4 lg:col-span-1">
        <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-4">
          <button
            onClick={handleNewChat}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-sky-500 px-3 py-2 text-xs font-semibold text-slate-950 transition hover:bg-sky-400"
          >
            <MessageSquarePlus className="h-4 w-4" />
            New Research Thread
          </button>

          <div className="mt-4">
            <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Saved Threads
            </div>
            <div className="max-h-56 space-y-1.5 overflow-y-auto pr-1">
              {conversations.length === 0 ? (
                <p className="text-xs text-slate-500">No conversations yet.</p>
              ) : (
                conversations.map((c) => (
                  <button
                    key={c.conversation_id}
                    onClick={() => openConversation(c.conversation_id)}
                    className={`w-full rounded-lg px-3 py-2 text-left text-xs transition ${
                      activeConvId === c.conversation_id
                        ? 'border border-sky-500/40 bg-sky-500/10 text-sky-200'
                        : 'border border-transparent bg-[#070B14] text-slate-300 hover:border-slate-800'
                    }`}
                  >
                    <div className="truncate font-medium">{c.title}</div>
                    <div className="mt-0.5 text-[10px] text-slate-500">
                      {c.message_count} messages
                    </div>
                  </button>
                ))
              )}
            </div>
          </div>
        </div>

        {/* Filters */}
        <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-4 space-y-3">
          <div className="flex items-center gap-2 text-xs font-semibold text-white">
            <Filter className="h-3.5 w-3.5 text-teal-400" />
            Query Scope & Pipeline
          </div>

          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Company Filter</label>
            <select
              value={companyFilter}
              onChange={(e) => setCompanyFilter(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-2.5 py-1.5 text-xs text-slate-200"
            >
              <option value="">All Companies</option>
              {companies.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Reporting Year</label>
            <select
              value={yearFilter}
              onChange={(e) => setYearFilter(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-2.5 py-1.5 text-xs text-slate-200"
            >
              <option value="">All Financial Years</option>
              {years.map((y) => (
                <option key={y} value={y}>
                  FY{y}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Specific Document</label>
            <select
              value={selectedDocId}
              onChange={(e) => setSelectedDocId(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-2.5 py-1.5 text-xs text-slate-200"
            >
              <option value="">All Indexed Documents</option>
              {documents.map((d) => (
                <option key={d.document_id} value={d.document_id}>
                  {d.filename} ({d.company} {d.financial_year})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Retrieval Strategy</label>
            <select
              value={retrievalMode}
              onChange={(e) => setRetrievalMode(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-2.5 py-1.5 text-xs text-slate-200"
            >
              <option value="hybrid_rerank">Hybrid (Dense + BM25 + RRF + Reranker)</option>
              <option value="hybrid_no_rerank">Hybrid (Dense + BM25 + RRF only)</option>
              <option value="dense_only">Dense Vector Only (BGE-small)</option>
              <option value="bm25_only">Sparse Keyword Only (BM25)</option>
            </select>
          </div>
        </div>
      </div>

      {/* Main Conversational Workspace */}
      <div className="flex h-[calc(100vh-11rem)] flex-col rounded-xl border border-slate-800/80 bg-[#0B1120] lg:col-span-3">
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
          <div>
            <h2 className="text-sm font-semibold text-white">AI Research Chatbot</h2>
            <p className="text-xs text-slate-400">
              Answers strictly grounded in retrieved PDF evidence with verifiable page citations
            </p>
          </div>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-teal-500/30 bg-teal-500/10 px-2.5 py-1 text-[11px] font-medium text-teal-300">
            <ShieldCheck className="h-3.5 w-3.5" />
            Citation Validation Active
          </span>
        </div>

        {/* Messages Feed */}
        <div className="flex-1 space-y-5 overflow-y-auto p-5">
          {messages.length === 0 && !errorBanner && (
            <div className="flex h-full flex-col items-center justify-center text-center">
              <BookOpen className="h-8 w-8 text-sky-400/70" />
              <h3 className="mt-3 text-sm font-semibold text-white">
                Ask a Cross-Document Financial Question
              </h3>
              <p className="mt-1 max-w-md text-xs text-slate-400">
                Query revenue segments, operating margins, debt obligations, cash flows, or YoY
                changes across one or more indexed filings.
              </p>
            </div>
          )}

          {messages.map((msg) => {
            const isOpen = !!expandedCitations[msg.message_id]
            return (
              <div key={msg.message_id} className="space-y-3">
                {/* User Query */}
                <div className="flex justify-end">
                  <div className="max-w-2xl rounded-xl border border-sky-500/30 bg-sky-500/10 px-4 py-2.5 text-sm text-sky-100">
                    {msg.question}
                  </div>
                </div>

                {/* Assistant Grounded Answer */}
                <div className="rounded-xl border border-slate-800 bg-[#070B14] p-4">
                  {msg.insufficient_evidence && (
                    <div className="mb-3 flex items-center gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs font-medium text-amber-300">
                      <AlertTriangle className="h-4 w-4 shrink-0" />
                      Insufficient Evidence: Verified document evidence was not found for this
                      query.
                    </div>
                  )}

                  <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-200">
                    {msg.answer}
                  </div>

                  {/* Metadata Badges */}
                  <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-3 text-[11px] text-slate-400">
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className={`rounded px-2 py-0.5 font-medium uppercase ${
                          msg.confidence === 'high'
                            ? 'bg-emerald-500/15 text-emerald-300'
                            : msg.confidence === 'medium'
                              ? 'bg-sky-500/15 text-sky-300'
                              : 'bg-amber-500/15 text-amber-300'
                        }`}
                      >
                        Confidence: {msg.confidence}
                      </span>
                      <span className="rounded bg-slate-800 px-2 py-0.5 text-slate-300">
                        {msg.retrieval_method}
                      </span>
                      <span className="inline-flex items-center gap-1 tabular-nums">
                        <Clock className="h-3 w-3" />
                        {msg.latency_ms?.total_ms ?? 0} ms ({msg.retrieved_chunks_count} chunks)
                      </span>
                    </div>

                    {msg.citations.length > 0 && (
                      <button
                        onClick={() => toggleCitationBlock(msg.message_id)}
                        className="inline-flex items-center gap-1 font-medium text-sky-400 hover:text-sky-300"
                      >
                        {msg.citations.length} Verified Source Citation
                        {msg.citations.length > 1 ? 's' : ''}
                        {isOpen ? (
                          <ChevronUp className="h-3.5 w-3.5" />
                        ) : (
                          <ChevronDown className="h-3.5 w-3.5" />
                        )}
                      </button>
                    )}
                  </div>

                  {/* Citations Drawer */}
                  {msg.citations.length > 0 && (
                    <div className="mt-3 space-y-2">
                      <div className="flex flex-wrap gap-1.5">
                        {msg.citations.map((cit, i) => (
                          <button
                            key={`${msg.message_id}-${i}`}
                            onClick={() => toggleCitationBlock(msg.message_id)}
                            className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-sky-300 hover:border-sky-500/50"
                          >
                            [{cit.company} FY{cit.financial_year}] {cit.document_name} · p.
                            {cit.page_number}
                          </button>
                        ))}
                      </div>

                      {isOpen && (
                        <div className="space-y-2 pt-2">
                          {msg.citations.map((cit, i) => (
                            <div
                              key={`passage-${msg.message_id}-${i}`}
                              className="rounded-lg border border-slate-800 bg-[#0B1120] p-3 text-xs"
                            >
                              <div className="flex items-center justify-between font-medium text-teal-300">
                                <span>
                                  {cit.document_name} — {cit.company} (FY{cit.financial_year}) · Page{' '}
                                  {cit.page_number}
                                </span>
                                {cit.score !== undefined && cit.score !== null && (
                                  <span className="text-[10px] text-slate-500 tabular-nums">
                                    score {cit.score}
                                  </span>
                                )}
                              </div>
                              <p className="mt-1.5 leading-relaxed text-slate-300">
                                “{cit.supporting_text}”
                              </p>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            )
          })}

          {errorBanner && (
            <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-xs text-amber-200">
              <div className="font-semibold text-amber-300">{errorBanner.message}</div>
              {errorBanner.evidence && errorBanner.evidence.length > 0 && (
                <div className="mt-3 space-y-2">
                  <div className="text-[11px] uppercase tracking-wider text-slate-300">
                    Top Reranked Passages Retrieved (LLM Generation Skipped):
                  </div>
                  {errorBanner.evidence.map((ev, idx) => (
                    <div
                      key={idx}
                      className="rounded-lg border border-slate-800 bg-[#070B14] p-2.5 text-slate-300"
                    >
                      <div className="font-medium text-sky-300">
                        {ev.document_name} · {ev.company} FY{ev.financial_year} · Page{' '}
                        {ev.page_number}
                      </div>
                      <p className="mt-1 text-slate-400">{ev.supporting_text}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Input Form */}
        <form onSubmit={handleSend} className="border-t border-slate-800 p-4">
          <div className="flex gap-2">
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask a financial question across indexed reports (e.g., Compare Apple and NVIDIA operating margins)..."
              className="flex-1 rounded-lg border border-slate-700 bg-[#070B14] px-4 py-2.5 text-sm text-white placeholder-slate-500 focus:border-sky-500 focus:outline-none"
            />
            <button
              type="submit"
              disabled={sending || !question.trim()}
              className="inline-flex items-center gap-2 rounded-lg bg-sky-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-sky-400 disabled:opacity-50"
            >
              {sending ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Send className="h-4 w-4" />
              )}
              Analyze
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
