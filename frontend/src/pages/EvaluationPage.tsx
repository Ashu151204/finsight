import React, { useEffect, useState } from 'react'
import { AlertCircle, CheckCircle2, Gauge, Loader2, Play } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../api/client'
import type { EvaluationRun } from '../types'

function fmtScore(val: number | null | undefined): string {
  if (val === null || val === undefined) return 'Unavailable'
  return `${(val * 100).toFixed(1)}%`
}

function fmtMs(val: number | null | undefined): string {
  if (val === null || val === undefined) return 'Unavailable'
  return `${val.toFixed(1)} ms`
}

export const EvaluationPage: React.FC = () => {
  const [runs, setRuns] = useState<EvaluationRun[]>([])
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null)
  const [retrievalMode, setRetrievalMode] = useState('hybrid_rerank')
  const [configName, setConfigName] = useState('hybrid_rerank_k60')
  const [maxQuestions, setMaxQuestions] = useState(14)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const loadRuns = async () => {
    try {
      const data = await api.getEvaluationResults()
      setRuns(data)
      if (data.length > 0 && !selectedRunId) {
        setSelectedRunId(data[0].run_id)
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load evaluation runs')
    }
  }

  useEffect(() => {
    loadRuns()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const handleRun = async () => {
    try {
      setRunning(true)
      setError(null)
      const created = await api.runEvaluation({
        config_name: configName.trim() || retrievalMode,
        retrieval_mode: retrievalMode,
        max_questions: maxQuestions,
        use_llm_judge: true,
      })
      await loadRuns()
      setSelectedRunId(created.run_id)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Evaluation execution failed')
    } finally {
      setRunning(false)
    }
  }

  const activeRun = runs.find((r) => r.run_id === selectedRunId) || runs[0] || null

  const compareConfigsChart = runs.slice(0, 6).map((r) => ({
    name: `${r.config_name}`,
    'Context Precision %': r.avg_context_precision !== null ? Number((r.avg_context_precision * 100).toFixed(1)) : 0,
    'Context Recall %': r.avg_context_recall !== null ? Number((r.avg_context_recall * 100).toFixed(1)) : 0,
    'Faithfulness %': r.avg_faithfulness !== null ? Number((r.avg_faithfulness * 100).toFixed(1)) : 0,
  }))

  const scoreCards = [
    { label: 'Faithfulness (RAGAS)', val: fmtScore(activeRun?.avg_faithfulness) },
    { label: 'Answer Relevancy (RAGAS)', val: fmtScore(activeRun?.avg_answer_relevancy) },
    { label: 'Context Precision', val: fmtScore(activeRun?.avg_context_precision) },
    { label: 'Context Recall', val: fmtScore(activeRun?.avg_context_recall) },
    { label: 'Avg Retrieval Latency', val: fmtMs(activeRun?.avg_retrieval_latency_ms) },
    { label: 'Avg Total Latency', val: fmtMs(activeRun?.avg_total_latency_ms) },
  ]

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
        <div>
          <h2 className="text-xl font-semibold text-white">RAG Pipeline Evaluation Suite</h2>
          <p className="text-sm text-slate-400">
            Execute real benchmark evaluations on 14 ground-truth SEC financial Q&A pairs. Only
            computed metrics are shown; uncomputed LLM scores remain explicitly unavailable.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <input
            type="text"
            value={configName}
            onChange={(e) => setConfigName(e.target.value)}
            placeholder="Config label"
            className="w-40 rounded-lg border border-slate-700 bg-[#0B1120] px-3 py-2 text-xs text-white"
          />
          <select
            value={retrievalMode}
            onChange={(e) => {
              setRetrievalMode(e.target.value)
              setConfigName(e.target.value)
            }}
            className="rounded-lg border border-slate-700 bg-[#0B1120] px-3 py-2 text-xs text-slate-200"
          >
            <option value="hybrid_rerank">Hybrid + Cross-Encoder Rerank</option>
            <option value="hybrid_no_rerank">Hybrid (RRF Only, No Rerank)</option>
            <option value="dense_only">Dense Only (BGE-small)</option>
            <option value="bm25_only">BM25 Sparse Only</option>
          </select>
          <select
            value={maxQuestions}
            onChange={(e) => setMaxQuestions(Number(e.target.value))}
            className="rounded-lg border border-slate-700 bg-[#0B1120] px-3 py-2 text-xs text-slate-200"
          >
            <option value={5}>5 Questions (Fast)</option>
            <option value={10}>10 Questions</option>
            <option value={14}>All 14 Benchmark Qs</option>
          </select>
          <button
            onClick={handleRun}
            disabled={running}
            className="inline-flex items-center gap-2 rounded-lg bg-teal-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-teal-400 disabled:opacity-60"
          >
            {running ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
            Run Evaluation
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {activeRun?.notes && (
        <div
          className={`flex items-start gap-2.5 rounded-lg border px-4 py-3 text-xs ${
            activeRun.llm_judge_available
              ? 'border-teal-500/30 bg-teal-500/10 text-teal-200'
              : 'border-amber-500/30 bg-amber-500/10 text-amber-200'
          }`}
        >
          {activeRun.llm_judge_available ? (
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-teal-400" />
          ) : (
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          )}
          <span>{activeRun.notes}</span>
        </div>
      )}

      {/* Score KPI Cards */}
      <div className="grid grid-cols-2 gap-3.5 md:grid-cols-3 xl:grid-cols-6">
        {scoreCards.map((c) => (
          <div key={c.label} className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-4">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
              {c.label}
            </div>
            <div className="mt-2 text-xl font-semibold text-white tabular-nums">{c.val}</div>
          </div>
        ))}
      </div>

      {/* Run History & Configuration Comparison */}
      {runs.length > 0 && (
        <div className="grid grid-cols-1 gap-5 xl:grid-cols-3">
          <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5">
            <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
              <Gauge className="h-4 w-4 text-sky-400" />
              Recorded Evaluation Runs ({runs.length})
            </div>
            <div className="max-h-60 space-y-2 overflow-y-auto">
              {runs.map((r) => (
                <button
                  key={r.run_id}
                  onClick={() => setSelectedRunId(r.run_id)}
                  className={`w-full rounded-lg border p-3 text-left text-xs transition ${
                    activeRun?.run_id === r.run_id
                      ? 'border-sky-500/50 bg-sky-500/10'
                      : 'border-slate-800 bg-[#070B14] hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center justify-between font-semibold text-white">
                    <span>{r.config_name}</span>
                    <span className="text-[11px] text-teal-300 tabular-nums">
                      Recall {fmtScore(r.avg_context_recall)}
                    </span>
                  </div>
                  <div className="mt-1 flex justify-between text-[11px] text-slate-400">
                    <span>
                      {r.retrieval_mode} · {r.total_questions} Qs
                    </span>
                    <span className="tabular-nums">{fmtMs(r.avg_total_latency_ms)}</span>
                  </div>
                </button>
              ))}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5 xl:col-span-2">
            <h3 className="mb-3 text-sm font-semibold text-white">
              Configuration Comparison Across Evaluation Runs (%)
            </h3>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={compareConfigsChart}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis dataKey="name" stroke="#94A3B8" fontSize={11} />
                  <YAxis stroke="#94A3B8" fontSize={11} domain={[0, 100]} unit="%" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0F172A',
                      borderColor: '#334155',
                      color: '#F8FAFC',
                      fontSize: '12px',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Bar dataKey="Context Precision %" fill="#38BDF8" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Context Recall %" fill="#14B8A6" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Faithfulness %" fill="#818CF8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* Per-Question Evaluation Results Table */}
      {activeRun ? (
        <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5">
          <h3 className="mb-3 text-sm font-semibold text-white">
            Question-Level Benchmark Results — {activeRun.config_name}
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 uppercase tracking-wider text-slate-500">
                  <th className="pb-2.5 font-medium">Question</th>
                  <th className="pb-2.5 font-medium">Expected Answer & Source</th>
                  <th className="pb-2.5 font-medium">Generated Answer</th>
                  <th className="pb-2.5 font-medium">Retrieved Sources</th>
                  <th className="pb-2.5 font-medium text-right">Prec / Rec</th>
                  <th className="pb-2.5 font-medium text-right">Faith / Rel</th>
                  <th className="pb-2.5 font-medium text-right">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 align-top">
                {activeRun.results.map((row) => (
                  <tr key={row.result_id} className="text-slate-300">
                    <td className="max-w-[210px] py-3 pr-3 font-medium text-white">
                      {row.question}
                    </td>
                    <td className="max-w-[230px] py-3 pr-3 text-slate-300">
                      <div>{row.expected_answer}</div>
                      <div className="mt-1 text-[10px] text-sky-400">{row.expected_source}</div>
                    </td>
                    <td className="max-w-[250px] py-3 pr-3 text-slate-300">
                      {row.generated_answer}
                    </td>
                    <td className="max-w-[210px] py-3 pr-3">
                      {row.retrieved_sources.length === 0 ? (
                        <span className="text-slate-500">None</span>
                      ) : (
                        <div className="space-y-1">
                          {row.retrieved_sources.slice(0, 3).map((s, idx) => (
                            <div
                              key={idx}
                              className="rounded bg-[#070B14] px-2 py-1 text-[10px] text-slate-300"
                            >
                              {s.document_name} · p.{s.page_number}
                            </div>
                          ))}
                        </div>
                      )}
                    </td>
                    <td className="py-3 pr-3 text-right font-mono tabular-nums">
                      <div>P: {fmtScore(row.context_precision)}</div>
                      <div>R: {fmtScore(row.context_recall)}</div>
                    </td>
                    <td className="py-3 pr-3 text-right font-mono tabular-nums">
                      <div>F: {fmtScore(row.faithfulness)}</div>
                      <div>AR: {fmtScore(row.answer_relevancy)}</div>
                    </td>
                    <td className="py-3 text-right font-mono text-[11px] text-slate-400 tabular-nums">
                      <div>Ret: {fmtMs(row.retrieval_latency_ms)}</div>
                      <div>Rer: {fmtMs(row.reranking_latency_ms)}</div>
                      <div className="text-slate-200">Tot: {fmtMs(row.total_latency_ms)}</div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : (
        <div className="rounded-xl border border-dashed border-slate-800 p-10 text-center text-sm text-slate-400">
          No evaluation runs recorded yet. Index documents first and click “Run Evaluation” above.
        </div>
      )}
    </div>
  )
}
