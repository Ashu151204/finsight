import React, { useEffect, useState } from 'react'
import {
  Activity,
  ArrowRight,
  Building2,
  FileText,
  Layers,
  MessageSquareText,
  Sparkles,
  AlertCircle,
  Loader2,
} from 'lucide-react'
import { api } from '../api/client'
import type { DashboardSummary } from '../types'

interface Props {
  onNavigate: (tab: string) => void
  onAskQuestion: (question: string) => void
}

export const DashboardPage: React.FC<Props> = ({ onNavigate, onAskQuestion }) => {
  const [summary, setSummary] = useState<DashboardSummary | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const refresh = async () => {
    try {
      setLoading(true)
      const s = await api.getDashboardSummary()
      setSummary(s)
      setError(null)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load dashboard')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    refresh()
  }, [])

  if (loading && !summary) {
    return (
      <div className="flex h-64 items-center justify-center text-slate-400">
        <Loader2 className="mr-2 h-5 w-5 animate-spin text-sky-400" />
        Loading workspace telemetry...
      </div>
    )
  }

  const kpis = [
    {
      label: 'Indexed Documents',
      value: summary?.total_documents ?? 0,
      sub: summary?.total_documents
        ? 'Official SEC 10-K & annual filings'
        : 'Ready for PDF ingestion',
      icon: FileText,
      accent: 'text-sky-400 bg-sky-500/10 border-sky-500/20',
    },
    {
      label: 'Indexed Pages',
      value: (summary?.total_indexed_pages ?? 0).toLocaleString(),
      sub: 'Page-aware citation boundaries',
      icon: Layers,
      accent: 'text-teal-400 bg-teal-500/10 border-teal-500/20',
    },
    {
      label: 'Companies Covered',
      value: summary?.companies_covered ?? 0,
      sub: summary?.companies.length ? summary.companies.join(', ') : 'No companies indexed yet',
      icon: Building2,
      accent: 'text-indigo-400 bg-indigo-500/10 border-indigo-500/20',
    },
    {
      label: 'Questions Asked',
      value: summary?.total_questions_asked ?? 0,
      sub: summary?.reranker_status || 'hybrid+rerank',
      icon: MessageSquareText,
      accent: 'text-emerald-400 bg-emerald-500/10 border-emerald-500/20',
    },
  ]

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="flex flex-col justify-between gap-4 rounded-xl border border-slate-800/80 bg-gradient-to-r from-[#0B1222] via-[#0F172A] to-[#0B1628] p-6 lg:flex-row lg:items-center">
        <div>
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-sky-400">
            <Sparkles className="h-3.5 w-3.5" />
            Hybrid Dense + BM25 + Cross-Encoder Reranking
          </div>
          <h2 className="mt-1 text-2xl font-semibold tracking-tight text-white">
            Financial Intelligence Overview
          </h2>
          <p className="mt-1 max-w-2xl text-sm text-slate-400">
            Evidence-grounded SEC filing analysis, deterministic ratio computation, and
            multi-company financial comparison.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            onClick={() => onNavigate('assistant')}
            className="inline-flex items-center gap-2 rounded-lg bg-sky-500 px-4 py-2.5 text-sm font-medium text-slate-950 transition hover:bg-sky-400"
          >
            Open Research Chatbot
            <ArrowRight className="h-4 w-4" />
          </button>
          <button
            onClick={() => onNavigate('documents')}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-4 py-2.5 text-sm font-medium text-slate-200 transition hover:border-slate-600 hover:bg-slate-800"
          >
            Upload Filings
          </button>
        </div>
      </div>

      {!summary?.llm_configured && (
        <div className="flex items-start gap-3 rounded-lg border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-sm text-amber-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <div>
            <span className="font-medium">GEMINI_API_KEY is not set in `.env`.</span> PDF
            ingestion, Qdrant vector indexing, BM25 + cross-encoder retrieval, and deterministic
            financial statement extraction run locally, while LLM answer generation requires
            setting <code className="rounded bg-black/30 px-1.5 py-0.5">GEMINI_API_KEY</code>.
          </div>
        </div>
      )}

      {error && (
        <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* KPI Grid */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {kpis.map((item) => {
          const Icon = item.icon
          return (
            <div
              key={item.label}
              className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5 transition hover:border-slate-700"
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
                  {item.label}
                </span>
                <div className={`rounded-lg border p-2 ${item.accent}`}>
                  <Icon className="h-4 w-4" />
                </div>
              </div>
              <div className="mt-3 text-3xl font-semibold tracking-tight text-white tabular-nums">
                {item.value}
              </div>
              <div className="mt-1 truncate text-xs text-slate-400" title={item.sub}>
                {item.sub}
              </div>
            </div>
          )
        })}
      </div>

      {/* Main 2-column grid */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
        {/* Left: Suggested Questions & Demo Loader */}
        <div className="space-y-6 xl:col-span-2">
          {/* Suggested Research Questions */}
          <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5">
            <div className="mb-4 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">Suggested Research Prompts</h3>
              <span className="text-xs text-slate-400">Click to launch in AI Research Chatbot</span>
            </div>
            <div className="grid grid-cols-1 gap-2.5">
              {(summary?.suggested_questions || []).map((q) => (
                <button
                  key={q}
                  onClick={() => onAskQuestion(q)}
                  className="group flex items-center justify-between rounded-lg border border-slate-800 bg-[#070B14] px-4 py-3 text-left text-sm text-slate-300 transition hover:border-sky-500/40 hover:bg-slate-900/70 hover:text-white"
                >
                  <span>{q}</span>
                  <ArrowRight className="h-4 w-4 shrink-0 text-slate-500 transition group-hover:translate-x-0.5 group-hover:text-sky-400" />
                </button>
              ))}
            </div>
          </div>

          {/* Recently Uploaded Reports */}
          <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5">
            <div className="mb-4 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">Recently Indexed Filings</h3>
              <button
                onClick={() => onNavigate('documents')}
                className="text-xs font-medium text-sky-400 hover:text-sky-300"
              >
                Manage Library →
              </button>
            </div>
            {summary?.recent_documents.length ? (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead>
                    <tr className="border-b border-slate-800 text-xs uppercase tracking-wider text-slate-500">
                      <th className="pb-2.5 font-medium">Document</th>
                      <th className="pb-2.5 font-medium">Company</th>
                      <th className="pb-2.5 font-medium">Year</th>
                      <th className="pb-2.5 font-medium text-right">Pages</th>
                      <th className="pb-2.5 font-medium text-right">Source</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {summary.recent_documents.map((doc) => (
                      <tr key={doc.document_id} className="text-slate-300">
                        <td className="py-2.5 font-medium text-slate-200">{doc.filename}</td>
                        <td className="py-2.5">{doc.company}</td>
                        <td className="py-2.5 tabular-nums">FY{doc.financial_year}</td>
                        <td className="py-2.5 text-right tabular-nums">{doc.page_count}</td>
                        <td className="py-2.5 text-right">
                          {doc.is_demo ? (
                            <span className="rounded bg-sky-500/15 px-2 py-0.5 text-[11px] font-medium text-sky-300">
                              Official Filing
                            </span>
                          ) : (
                            <span className="rounded bg-teal-500/15 px-2 py-0.5 text-[11px] font-medium text-teal-300">
                              Uploaded Filing
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="rounded-lg border border-dashed border-slate-800 p-6 text-center text-sm text-slate-400">
                No documents indexed yet. Upload PDFs in Document Library to get started.
              </div>
            )}
          </div>
        </div>

        {/* Right: Recent Research Activity */}
        <div className="space-y-6">
          <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5">
            <div className="mb-3 flex items-center gap-2">
              <Activity className="h-4 w-4 text-sky-400" />
              <h3 className="text-sm font-semibold text-white">Recent Research Activity</h3>
            </div>
            {summary?.recent_activity.length ? (
              <div className="space-y-3">
                {summary.recent_activity.map((act) => (
                  <div
                    key={act.message_id}
                    className="rounded-lg border border-slate-800/80 bg-[#070B14] p-3"
                  >
                    <p className="line-clamp-2 text-xs font-medium text-slate-200">{act.question}</p>
                    <div className="mt-2 flex items-center justify-between text-[11px] text-slate-400">
                      <span
                        className={
                          act.insufficient_evidence
                            ? 'text-amber-400'
                            : act.confidence === 'high'
                              ? 'text-emerald-400'
                              : 'text-sky-400'
                        }
                      >
                        {act.insufficient_evidence ? 'insufficient evidence' : `${act.confidence} conf.`}
                      </span>
                      <span>{act.retrieval_method}</span>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-xs text-slate-500">No research queries executed yet.</p>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
