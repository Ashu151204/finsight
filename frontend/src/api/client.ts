import type {
  ChatMessage,
  CompareResponse,
  ComputedRatio,
  ConversationSummary,
  DashboardSummary,
  DemoReportInfo,
  DocumentItem,
  EvaluationRun,
  FinancialMetric,
} from '../types'

const WORKSPACE_STORAGE_KEY = 'finsight_workspace_id'

export function getWorkspaceId(): string {
  const stored = localStorage.getItem(WORKSPACE_STORAGE_KEY)
  if (stored) return stored
  localStorage.setItem(WORKSPACE_STORAGE_KEY, 'default')
  return 'default'
}

export function setWorkspaceId(id: string): void {
  localStorage.setItem(WORKSPACE_STORAGE_KEY, id.trim() || 'default')
}

async function apiFetch<T>(url: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers || {})
  headers.set('X-Workspace-Id', getWorkspaceId())
  if (!(options.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }
  const resp = await fetch(url, { ...options, headers })
  const text = await resp.text()
  let data: unknown = null
  try {
    data = text ? JSON.parse(text) : null
  } catch {
    data = { detail: text }
  }
  if (!resp.ok) {
    const errObj = data as { detail?: string; retrieved_evidence?: unknown[]; retrieval_method?: string }
    const err = new Error(errObj?.detail || `Request failed (${resp.status})`) as Error & {
      status?: number
      payload?: unknown
    }
    err.status = resp.status
    err.payload = data
    throw err
  }
  return data as T
}

export const api = {
  getDashboardSummary: () => apiFetch<DashboardSummary>('/api/dashboard/summary'),
  listDocuments: (params?: { company?: string; financial_year?: string; document_type?: string }) => {
    const sp = new URLSearchParams()
    if (params?.company) sp.set('company', params.company)
    if (params?.financial_year) sp.set('financial_year', params.financial_year)
    if (params?.document_type) sp.set('document_type', params.document_type)
    const qs = sp.toString()
    return apiFetch<DocumentItem[]>(`/api/documents${qs ? `?${qs}` : ''}`)
  },
  uploadDocument: (formData: FormData) =>
    apiFetch<{ document: DocumentItem; metrics_extracted: number; message: string }>(
      '/api/documents/upload',
      { method: 'POST', body: formData },
    ),
  deleteDocument: (documentId: string) =>
    apiFetch<{ deleted: boolean; document_id: string }>(`/api/documents/${documentId}`, {
      method: 'DELETE',
    }),
  getAvailableDemo: () =>
    apiFetch<{
      demo_label: string
      reports: DemoReportInfo[]
      official_sources: Record<string, string>
    }>('/api/demo/available'),
  loadDemoReports: (filenames?: string[]) =>
    apiFetch<{
      loaded: Array<Record<string, unknown>>
      skipped: Array<{ filename: string; reason: string }>
      is_demo: boolean
    }>('/api/demo/load', {
      method: 'POST',
      body: JSON.stringify(filenames ?? null),
    }),
  listConversations: () => apiFetch<ConversationSummary[]>('/api/chat/conversations'),
  getConversationHistory: (conversationId: string) =>
    apiFetch<{ conversation_id: string; title: string; messages: ChatMessage[] }>(
      `/api/chat/history/${conversationId}`,
    ),
  queryChat: (payload: {
    question: string
    conversation_id?: string | null
    company?: string | null
    financial_year?: string | null
    document_type?: string | null
    document_ids?: string[] | null
    retrieval_mode?: string
  }) =>
    apiFetch<ChatMessage>('/api/chat/query', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getAnalyticsMetrics: (params?: { company?: string; financial_year?: string }) => {
    const sp = new URLSearchParams()
    if (params?.company) sp.set('company', params.company)
    if (params?.financial_year) sp.set('financial_year', params.financial_year)
    const qs = sp.toString()
    return apiFetch<{
      metrics: FinancialMetric[]
      ratios: ComputedRatio[]
      companies: string[]
      financial_years: string[]
    }>(`/api/analytics/metrics${qs ? `?${qs}` : ''}`)
  },
  extractMetrics: (documentId?: string, force = false) =>
    apiFetch<{ processed_documents: number; details: Array<Record<string, unknown>> }>(
      '/api/analytics/extract',
      {
        method: 'POST',
        body: JSON.stringify({ document_id: documentId || null, force }),
      },
    ),
  compareCompanies: (payload: {
    company_a: string
    company_b: string
    financial_year_a?: string | null
    financial_year_b?: string | null
  }) =>
    apiFetch<CompareResponse>('/api/analytics/compare', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  runEvaluation: (payload: {
    config_name: string
    retrieval_mode: string
    max_questions?: number | null
    use_llm_judge?: boolean
  }) =>
    apiFetch<EvaluationRun>('/api/evaluation/run', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getEvaluationResults: () => apiFetch<EvaluationRun[]>('/api/evaluation/results'),
}
