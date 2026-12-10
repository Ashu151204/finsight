from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    document_id: str
    workspace_id: str
    filename: str
    company: str
    financial_year: str
    document_type: str
    upload_timestamp: datetime
    processing_status: str
    error_message: Optional[str] = None
    page_count: int
    chunk_count: int
    content_hash: str
    file_size_bytes: int
    is_demo: bool = False

    model_config = {"from_attributes": True}


class DocumentUploadResponse(BaseModel):
    document: DocumentOut
    metrics_extracted: int = 0
    message: str


class Citation(BaseModel):
    document_id: Optional[str] = None
    document_name: str
    company: str
    financial_year: str
    page_number: int
    supporting_text: str
    score: Optional[float] = None


class ChatQueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    conversation_id: Optional[str] = None
    company: Optional[str] = None
    financial_year: Optional[str] = None
    document_type: Optional[str] = None
    document_ids: Optional[List[str]] = None
    retrieval_mode: Literal["hybrid_rerank", "hybrid_no_rerank", "dense_only", "bm25_only"] = "hybrid_rerank"


class ChatQueryResponse(BaseModel):
    conversation_id: str
    message_id: str
    question: str
    answer: str
    citations: List[Citation]
    confidence: Literal["high", "medium", "low"]
    insufficient_evidence: bool
    retrieval_method: str
    retrieved_chunks_count: int
    latency_ms: Dict[str, float]


class MessageOut(BaseModel):
    message_id: str
    conversation_id: str
    question: str
    answer: str
    citations: List[Citation]
    confidence: str
    insufficient_evidence: bool
    retrieval_method: str
    latency_ms: Dict[str, float]
    retrieved_chunks_count: int
    timestamp: datetime


class ConversationSummary(BaseModel):
    conversation_id: str
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int


class ConversationHistoryResponse(BaseModel):
    conversation_id: str
    title: str
    messages: List[MessageOut]


class FinancialMetricOut(BaseModel):
    metric_id: str
    document_id: str
    document_name: Optional[str] = None
    company: str
    financial_year: str
    metric_name: str
    metric_value: Optional[float] = None
    unit: str
    currency: str
    accounting_period: str
    page_number: int
    source_text: str
    extraction_method: str

    model_config = {"from_attributes": True}


class ComputedRatioOut(BaseModel):
    company: str
    financial_year: str
    ratio_name: str
    value: Optional[float] = None
    unit: str
    formula: str
    inputs: Dict[str, Any]
    source_documents: List[str] = Field(default_factory=list)
    warning: Optional[str] = None


class AnalyticsExtractRequest(BaseModel):
    document_id: Optional[str] = None
    force: bool = False


class AnalyticsMetricsResponse(BaseModel):
    metrics: List[FinancialMetricOut]
    ratios: List[ComputedRatioOut]
    companies: List[str]
    financial_years: List[str]


class CompareRequest(BaseModel):
    company_a: str
    company_b: str
    financial_year_a: Optional[str] = None
    financial_year_b: Optional[str] = None


class CompanySnapshot(BaseModel):
    company: str
    financial_year: Optional[str] = None
    accounting_period: Optional[str] = None
    currency: Optional[str] = None
    unit: Optional[str] = None
    metrics: Dict[str, Optional[float]]
    ratios: Dict[str, Optional[float]]
    source_documents: List[str] = Field(default_factory=list)


class CompareResponse(BaseModel):
    company_a: CompanySnapshot
    company_b: CompanySnapshot
    warnings: List[str] = Field(default_factory=list)


class EvaluationRunRequest(BaseModel):
    config_name: str = "hybrid_rerank"
    retrieval_mode: Literal["hybrid_rerank", "hybrid_no_rerank", "dense_only", "bm25_only"] = "hybrid_rerank"
    max_questions: Optional[int] = Field(default=None, ge=1, le=50)
    use_llm_judge: bool = True


class EvaluationResultItem(BaseModel):
    result_id: str
    question_id: str
    question: str
    expected_answer: str
    expected_source: str
    generated_answer: str
    retrieved_sources: List[Dict[str, Any]]
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_precision: Optional[float] = None
    context_recall: Optional[float] = None
    retrieval_latency_ms: Optional[float] = None
    reranking_latency_ms: Optional[float] = None
    generation_latency_ms: Optional[float] = None
    total_latency_ms: Optional[float] = None
    retrieved_chunks_count: int
    insufficient_evidence: bool


class EvaluationRunOut(BaseModel):
    run_id: str
    config_name: str
    retrieval_mode: str
    total_questions: int
    avg_faithfulness: Optional[float] = None
    avg_answer_relevancy: Optional[float] = None
    avg_context_precision: Optional[float] = None
    avg_context_recall: Optional[float] = None
    avg_retrieval_latency_ms: Optional[float] = None
    avg_reranking_latency_ms: Optional[float] = None
    avg_generation_latency_ms: Optional[float] = None
    avg_total_latency_ms: Optional[float] = None
    llm_judge_available: bool
    notes: Optional[str] = None
    created_at: datetime
    results: List[EvaluationResultItem] = Field(default_factory=list)


class DashboardSummaryResponse(BaseModel):
    total_documents: int
    total_indexed_pages: int
    companies_covered: int
    total_questions_asked: int
    demo_documents_count: int
    companies: List[str]
    recent_documents: List[DocumentOut]
    recent_activity: List[Dict[str, Any]]
    suggested_questions: List[str]
    llm_configured: bool
    reranker_status: str
