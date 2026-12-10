import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from app.db.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid.uuid4())


class Document(Base):
    __tablename__ = "documents"

    document_id = Column(String(64), primary_key=True, default=_uuid)
    workspace_id = Column(String(64), nullable=False, default="default", index=True)
    filename = Column(String(255), nullable=False)
    storage_path = Column(String(512), nullable=False)
    company = Column(String(128), nullable=False, index=True)
    financial_year = Column(String(32), nullable=False, index=True)
    document_type = Column(String(64), nullable=False, default="annual_report")
    upload_timestamp = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    processing_status = Column(String(32), nullable=False, default="processing")
    error_message = Column(Text, nullable=True)
    page_count = Column(Integer, nullable=False, default=0)
    chunk_count = Column(Integer, nullable=False, default=0)
    content_hash = Column(String(64), nullable=False, index=True)
    file_size_bytes = Column(Integer, nullable=False, default=0)
    is_demo = Column(Boolean, nullable=False, default=False)

    chunks = relationship(
        "DocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    metrics = relationship(
        "FinancialMetric",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    __table_args__ = (
        Index("ix_doc_workspace_hash", "workspace_id", "content_hash", unique=True),
    )


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    chunk_id = Column(String(64), primary_key=True, default=_uuid)
    document_id = Column(
        String(64),
        ForeignKey("documents.document_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    workspace_id = Column(String(64), nullable=False, default="default", index=True)
    chunk_text = Column(Text, nullable=False)
    embedding_reference = Column(String(128), nullable=False)
    page_number = Column(Integer, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    token_count = Column(Integer, nullable=False, default=0)
    metadata_json = Column(JSON, nullable=False, default=dict)

    document = relationship("Document", back_populates="chunks")


class FinancialMetric(Base):
    __tablename__ = "financial_metrics"

    metric_id = Column(String(64), primary_key=True, default=_uuid)
    document_id = Column(
        String(64),
        ForeignKey("documents.document_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    workspace_id = Column(String(64), nullable=False, default="default", index=True)
    company = Column(String(128), nullable=False, index=True)
    financial_year = Column(String(32), nullable=False, index=True)
    metric_name = Column(String(128), nullable=False, index=True)
    metric_value = Column(Float, nullable=True)
    unit = Column(String(32), nullable=False, default="million")
    currency = Column(String(16), nullable=False, default="USD")
    accounting_period = Column(String(64), nullable=False, default="FY")
    page_number = Column(Integer, nullable=False, default=1)
    source_text = Column(Text, nullable=False, default="")
    extraction_method = Column(String(32), nullable=False, default="deterministic")

    document = relationship("Document", back_populates="metrics")


class Conversation(Base):
    __tablename__ = "conversations"

    conversation_id = Column(String(64), primary_key=True, default=_uuid)
    workspace_id = Column(String(64), nullable=False, default="default", index=True)
    title = Column(String(255), nullable=False, default="New Research Thread")
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)

    messages = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.timestamp.asc()",
    )


class Message(Base):
    __tablename__ = "messages"

    message_id = Column(String(64), primary_key=True, default=_uuid)
    conversation_id = Column(
        String(64),
        ForeignKey("conversations.conversation_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    workspace_id = Column(String(64), nullable=False, default="default", index=True)
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    citations_json = Column(JSON, nullable=False, default=list)
    confidence = Column(String(16), nullable=False, default="low")
    insufficient_evidence = Column(Boolean, nullable=False, default=False)
    retrieval_method = Column(String(64), nullable=False, default="hybrid")
    latency_json = Column(JSON, nullable=False, default=dict)
    retrieved_chunks_count = Column(Integer, nullable=False, default=0)
    timestamp = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    conversation = relationship("Conversation", back_populates="messages")


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"

    run_id = Column(String(64), primary_key=True, default=_uuid)
    workspace_id = Column(String(64), nullable=False, default="default", index=True)
    config_name = Column(String(128), nullable=False, default="hybrid_rerank")
    retrieval_mode = Column(String(64), nullable=False, default="hybrid_rerank")
    total_questions = Column(Integer, nullable=False, default=0)
    avg_faithfulness = Column(Float, nullable=True)
    avg_answer_relevancy = Column(Float, nullable=True)
    avg_context_precision = Column(Float, nullable=True)
    avg_context_recall = Column(Float, nullable=True)
    avg_retrieval_latency_ms = Column(Float, nullable=True)
    avg_reranking_latency_ms = Column(Float, nullable=True)
    avg_generation_latency_ms = Column(Float, nullable=True)
    avg_total_latency_ms = Column(Float, nullable=True)
    llm_judge_available = Column(Boolean, nullable=False, default=False)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    results = relationship(
        "EvaluationResult",
        back_populates="run",
        cascade="all, delete-orphan",
    )


class EvaluationResult(Base):
    __tablename__ = "evaluation_results"

    result_id = Column(String(64), primary_key=True, default=_uuid)
    run_id = Column(
        String(64),
        ForeignKey("evaluation_runs.run_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    question_id = Column(String(64), nullable=False)
    question = Column(Text, nullable=False)
    expected_answer = Column(Text, nullable=False)
    expected_source = Column(String(255), nullable=False)
    generated_answer = Column(Text, nullable=False)
    retrieved_sources_json = Column(JSON, nullable=False, default=list)
    faithfulness = Column(Float, nullable=True)
    answer_relevancy = Column(Float, nullable=True)
    context_precision = Column(Float, nullable=True)
    context_recall = Column(Float, nullable=True)
    retrieval_latency_ms = Column(Float, nullable=True)
    reranking_latency_ms = Column(Float, nullable=True)
    generation_latency_ms = Column(Float, nullable=True)
    total_latency_ms = Column(Float, nullable=True)
    retrieved_chunks_count = Column(Integer, nullable=False, default=0)
    insufficient_evidence = Column(Boolean, nullable=False, default=False)

    run = relationship("EvaluationRun", back_populates="results")
