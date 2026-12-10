export interface DocumentItem {
  document_id: string
  workspace_id: string
  filename: string
  company: string
  financial_year: string
  document_type: string
  upload_timestamp: string
  processing_status: string
  error_message?: string | null
  page_count: number
  chunk_count: number
  content_hash: string
  file_size_bytes: number
  is_demo: boolean
}

export interface Citation {
  document_id?: string | null
  document_name: string
  company: string
  financial_year: string
  page_number: number
  supporting_text: string
  score?: number | null
}

export interface ChatMessage {
  message_id: string
  conversation_id: string
  question: string
  answer: string
  citations: Citation[]
  confidence: 'high' | 'medium' | 'low' | string
  insufficient_evidence: boolean
  retrieval_method: string
  latency_ms: Record<string, number>
  retrieved_chunks_count: number
  timestamp?: string
}

export interface ConversationSummary {
  conversation_id: string
  title: string
  created_at: string
  updated_at: string
  message_count: number
}

export interface FinancialMetric {
  metric_id: string
  document_id: string
  document_name?: string | null
  company: string
  financial_year: string
  metric_name: string
  metric_value: number | null
  unit: string
  currency: string
  accounting_period: string
  page_number: number
  source_text: string
  extraction_method: string
}

export interface ComputedRatio {
  company: string
  financial_year: string
  ratio_name: string
  value: number | null
  unit: string
  formula: string
  inputs: Record<string, unknown>
  source_documents: string[]
  warning?: string | null
}

export interface CompanySnapshot {
  company: string
  financial_year: string | null
  accounting_period?: string | null
  currency?: string | null
  unit?: string | null
  metrics: Record<string, number | null>
  ratios: Record<string, number | null>
  source_documents: string[]
}

export interface CompareResponse {
  company_a: CompanySnapshot
  company_b: CompanySnapshot
  warnings: string[]
}

export interface EvaluationResultItem {
  result_id: string
  question_id: string
  question: string
  expected_answer: string
  expected_source: string
  generated_answer: string
  retrieved_sources: Array<{
    document_name: string
    company: string
    financial_year: string
    page_number: number
    score: number
  }>
  faithfulness: number | null
  answer_relevancy: number | null
  context_precision: number | null
  context_recall: number | null
  retrieval_latency_ms: number | null
  reranking_latency_ms: number | null
  generation_latency_ms: number | null
  total_latency_ms: number | null
  retrieved_chunks_count: number
  insufficient_evidence: boolean
}

export interface EvaluationRun {
  run_id: string
  config_name: string
  retrieval_mode: string
  total_questions: number
  avg_faithfulness: number | null
  avg_answer_relevancy: number | null
  avg_context_precision: number | null
  avg_context_recall: number | null
  avg_retrieval_latency_ms: number | null
  avg_reranking_latency_ms: number | null
  avg_generation_latency_ms: number | null
  avg_total_latency_ms: number | null
  llm_judge_available: boolean
  notes?: string | null
  created_at: string
  results: EvaluationResultItem[]
}

export interface DashboardSummary {
  total_documents: number
  total_indexed_pages: number
  companies_covered: number
  total_questions_asked: number
  demo_documents_count: number
  companies: string[]
  recent_documents: DocumentItem[]
  recent_activity: Array<{
    message_id: string
    conversation_id: string
    question: string
    confidence: string
    insufficient_evidence: boolean
    retrieval_method: string
    timestamp: string
  }>
  suggested_questions: string[]
  llm_configured: boolean
  reranker_status: string
}

export interface DemoReportInfo {
  filename: string
  company: string
  financial_year: string
  document_type: string
  pages: number
}
