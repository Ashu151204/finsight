import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, UploadFile, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.config import BASE_DIR, Settings, get_settings
from app.db.database import SessionLocal, get_db
from app.db.models import Conversation, Document, EvaluationRun, FinancialMetric, Message
from app.schemas import (
    AnalyticsExtractRequest,
    AnalyticsMetricsResponse,
    ChatQueryRequest,
    ChatQueryResponse,
    Citation,
    CompanySnapshot,
    CompareRequest,
    CompareResponse,
    ComputedRatioOut,
    ConversationHistoryResponse,
    ConversationSummary,
    DashboardSummaryResponse,
    DocumentOut,
    DocumentUploadResponse,
    EvaluationResultItem,
    EvaluationRunOut,
    EvaluationRunRequest,
    FinancialMetricOut,
    MessageOut,
)
from app.services.evaluation import load_benchmark_dataset, run_benchmark_evaluation
from app.services.financial_extractor import (
    STANDARD_METRICS,
    compute_ratios_for_workspace,
    extract_and_store_metrics,
)
from app.services.ingestion import (
    DuplicateDocumentError,
    delete_document_completely,
    ingest_pdf_document,
)
from app.services.pdf_parser import PDFValidationError, ScannedPDFError, extract_pdf_pages
from app.services.rag_pipeline import (
    build_contextual_retrieval_query,
    generate_grounded_answer,
    normalize_query,
    retrieve_evidence,
)
from app.services.reranker import get_reranker

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

DEMO_REPORTS_DIR = BASE_DIR / "demo_reports"

SUGGESTED_QUESTIONS = [
    "What was NVIDIA's total revenue and operating income in fiscal year 2025?",
    "How did Microsoft's revenue, operating income, and net cash from operations grow from FY2024 to FY2026?",
    "Compare Apple's Products vs Services net sales breakdown in FY2024.",
    "What were Amazon's net product sales, net service sales, and operating income in 2025?",
    "What was Tesla's Q4 2027 vehicle delivery guidance in these reports?",
]


def get_workspace_id(
    x_workspace_id: Optional[str] = Header(default="default", alias="X-Workspace-Id")
) -> str:
    raw = (x_workspace_id or "default").strip()
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", raw)[:64]
    return cleaned or "default"


@router.get("/health")
def health_check(settings: Settings = Depends(get_settings)) -> Dict[str, Any]:
    reranker = get_reranker()
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "llm_configured": bool(settings.gemini_api_key),
        "embedding_model": settings.embedding_model,
        "reranker_status": reranker.status_label(),
        "database_backend": "postgresql" if "postgresql" in settings.database_url else "sqlite",
        "vector_store_mode": "remote" if settings.qdrant_url else "embedded",
    }


@router.get("/dashboard/summary", response_model=DashboardSummaryResponse)
def dashboard_summary(
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DashboardSummaryResponse:
    docs = (
        db.query(Document)
        .filter(Document.workspace_id == workspace_id)
        .order_by(Document.upload_timestamp.desc())
        .all()
    )
    indexed_docs = [d for d in docs if d.processing_status == "indexed"]
    companies = sorted({d.company for d in indexed_docs if d.company})
    total_pages = sum(d.page_count for d in indexed_docs)
    demo_count = sum(1 for d in indexed_docs if d.is_demo)
    total_questions = db.query(Message).filter(Message.workspace_id == workspace_id).count()

    recent_msgs = (
        db.query(Message)
        .filter(Message.workspace_id == workspace_id)
        .order_by(Message.timestamp.desc())
        .limit(6)
        .all()
    )
    activity = [
        {
            "message_id": m.message_id,
            "conversation_id": m.conversation_id,
            "question": m.question,
            "confidence": m.confidence,
            "insufficient_evidence": m.insufficient_evidence,
            "retrieval_method": m.retrieval_method,
            "timestamp": m.timestamp.isoformat(),
        }
        for m in recent_msgs
    ]

    reranker = get_reranker()
    return DashboardSummaryResponse(
        total_documents=len(indexed_docs),
        total_indexed_pages=total_pages,
        companies_covered=len(companies),
        total_questions_asked=total_questions,
        demo_documents_count=demo_count,
        companies=companies,
        recent_documents=[DocumentOut.model_validate(d) for d in docs[:6]],
        recent_activity=activity,
        suggested_questions=SUGGESTED_QUESTIONS,
        llm_configured=bool(settings.gemini_api_key),
        reranker_status=reranker.status_label(),
    )


# -------------------- Documents API --------------------


def _run_ingestion_worker(
    filename: str,
    file_bytes: bytes,
    company: Optional[str],
    financial_year: Optional[str],
    document_type: Optional[str],
    workspace_id: str,
    settings: Settings,
) -> tuple[DocumentOut, int]:
    """Run CPU-heavy PDF parsing and embedding inside a worker thread with its own DB session."""
    with SessionLocal() as worker_db:
        doc, metrics_count = ingest_pdf_document(
            db=worker_db,
            filename=filename,
            file_bytes=file_bytes,
            company=company,
            financial_year=financial_year,
            document_type=document_type,
            workspace_id=workspace_id,
            is_demo=False,
            settings=settings,
        )
        return DocumentOut.model_validate(doc), metrics_count


@router.post("/documents/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    company: Optional[str] = Form(default=None),
    financial_year: Optional[str] = Form(default=None),
    document_type: Optional[str] = Form(default=None),
    workspace_id: str = Depends(get_workspace_id),
    settings: Settings = Depends(get_settings),
) -> DocumentUploadResponse:
    file_bytes = await file.read()
    try:
        doc_out, metrics_count = await run_in_threadpool(
            _run_ingestion_worker,
            file.filename or "report.pdf",
            file_bytes,
            company,
            financial_year,
            document_type,
            workspace_id,
            settings,
        )
    except DuplicateDocumentError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    except ScannedPDFError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except PDFValidationError as exc:
        code = (
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
            if "maximum allowed size" in str(exc).lower()
            else status.HTTP_400_BAD_REQUEST
        )
        raise HTTPException(status_code=code, detail=str(exc))
    except Exception as exc:
        logger.exception("Unexpected document ingestion error")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Ingestion failed: {exc}")

    return DocumentUploadResponse(
        document=doc_out,
        metrics_extracted=metrics_count,
        message=(
            f"Indexed '{doc_out.filename}' as {doc_out.company} FY{doc_out.financial_year} ({doc_out.document_type}) "
            f"— {doc_out.page_count} pages, {doc_out.chunk_count} chunks, {metrics_count} financial metrics."
        ),
    )


@router.get("/documents", response_model=List[DocumentOut])
def list_documents(
    company: Optional[str] = Query(default=None),
    financial_year: Optional[str] = Query(default=None),
    document_type: Optional[str] = Query(default=None),
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
) -> List[DocumentOut]:
    q = db.query(Document).filter(Document.workspace_id == workspace_id)
    if company:
        q = q.filter(Document.company.ilike(company.strip()))
    if financial_year:
        q = q.filter(Document.financial_year == financial_year.strip())
    if document_type:
        q = q.filter(Document.document_type == document_type.strip())
    docs = q.order_by(Document.upload_timestamp.desc()).all()
    return [DocumentOut.model_validate(d) for d in docs]


@router.get("/documents/{document_id}", response_model=DocumentOut)
def get_document(
    document_id: str,
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
) -> DocumentOut:
    doc = (
        db.query(Document)
        .filter(Document.document_id == document_id, Document.workspace_id == workspace_id)
        .first()
    )
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return DocumentOut.model_validate(doc)


@router.delete("/documents/{document_id}")
def delete_document(
    document_id: str,
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    deleted = delete_document_completely(db=db, document_id=document_id, workspace_id=workspace_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return {"deleted": True, "document_id": document_id}


# -------------------- Demo Reports API --------------------


@router.get("/demo/available")
def list_available_demo_reports() -> Dict[str, Any]:
    manifest_path = DEMO_REPORTS_DIR / "manifest.json"
    items = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    return {
        "demo_label": "Demo Data (Official Company SEC 10-K / Annual Reports)",
        "reports": items,
        "official_sources": {
            "Apple": "https://investor.apple.com/sec-filings/",
            "Microsoft": "https://www.microsoft.com/en-us/investor/sec-filings",
            "NVIDIA": "https://investor.nvidia.com/financial-info/sec-filings/",
            "Amazon": "https://ir.aboutamazon.com/sec-filings/",
        },
    }


@router.post("/demo/load")
def load_demo_reports(
    filenames: Optional[List[str]] = None,
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> Dict[str, Any]:
    manifest_path = DEMO_REPORTS_DIR / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Demo reports bundle not found. Please upload PDF files directly.",
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if filenames:
        selected = [m for m in manifest if m["filename"] in filenames]
    else:
        selected = manifest

    loaded: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    for entry in selected:
        pdf_path = DEMO_REPORTS_DIR / entry["filename"]
        if not pdf_path.exists():
            skipped.append({"filename": entry["filename"], "reason": "File missing on disk"})
            continue
        try:
            doc, metrics_cnt = ingest_pdf_document(
                db=db,
                filename=entry["filename"],
                file_bytes=pdf_path.read_bytes(),
                company=entry["company"],
                financial_year=entry["financial_year"],
                document_type=entry.get("document_type", "annual_report"),
                workspace_id=workspace_id,
                is_demo=True,
                settings=settings,
            )
            loaded.append(
                {
                    "document_id": doc.document_id,
                    "filename": doc.filename,
                    "company": doc.company,
                    "financial_year": doc.financial_year,
                    "pages": doc.page_count,
                    "chunks": doc.chunk_count,
                    "metrics_extracted": metrics_cnt,
                }
            )
        except DuplicateDocumentError:
            skipped.append({"filename": entry["filename"], "reason": "Already indexed"})
        except Exception as exc:
            skipped.append({"filename": entry["filename"], "reason": str(exc)})

    return {"loaded": loaded, "skipped": skipped, "is_demo": True}


# -------------------- Chat & RAG API --------------------


@router.get("/chat/conversations", response_model=List[ConversationSummary])
def list_conversations(
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
) -> List[ConversationSummary]:
    convs = (
        db.query(Conversation)
        .filter(Conversation.workspace_id == workspace_id)
        .order_by(Conversation.updated_at.desc())
        .limit(30)
        .all()
    )
    out: List[ConversationSummary] = []
    for c in convs:
        cnt = db.query(Message).filter(Message.conversation_id == c.conversation_id).count()
        out.append(
            ConversationSummary(
                conversation_id=c.conversation_id,
                title=c.title,
                created_at=c.created_at,
                updated_at=c.updated_at,
                message_count=cnt,
            )
        )
    return out


@router.get("/chat/history/{conversation_id}", response_model=ConversationHistoryResponse)
def get_chat_history(
    conversation_id: str,
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
) -> ConversationHistoryResponse:
    conv = (
        db.query(Conversation)
        .filter(
            Conversation.conversation_id == conversation_id,
            Conversation.workspace_id == workspace_id,
        )
        .first()
    )
    if conv is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")

    msgs = (
        db.query(Message)
        .filter(Message.conversation_id == conversation_id)
        .order_by(Message.timestamp.asc())
        .all()
    )
    return ConversationHistoryResponse(
        conversation_id=conv.conversation_id,
        title=conv.title,
        messages=[
            MessageOut(
                message_id=m.message_id,
                conversation_id=m.conversation_id,
                question=m.question,
                answer=m.answer,
                citations=[Citation(**c) for c in (m.citations_json or [])],
                confidence=m.confidence,
                insufficient_evidence=m.insufficient_evidence,
                retrieval_method=m.retrieval_method,
                latency_ms=m.latency_json or {},
                retrieved_chunks_count=m.retrieved_chunks_count,
                timestamp=m.timestamp,
            )
            for m in msgs
        ],
    )


@router.post("/chat/query", response_model=ChatQueryResponse)
def query_rag(
    req: ChatQueryRequest,
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    conv: Optional[Conversation] = None
    if req.conversation_id:
        conv = (
            db.query(Conversation)
            .filter(
                Conversation.conversation_id == req.conversation_id,
                Conversation.workspace_id == workspace_id,
            )
            .first()
        )
        if conv is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    else:
        conv = Conversation(
            conversation_id=str(uuid.uuid4()),
            workspace_id=workspace_id,
            title=req.question.strip()[:90],
        )
        db.add(conv)
        db.commit()
        db.refresh(conv)

    history_rows = (
        db.query(Message)
        .filter(Message.conversation_id == conv.conversation_id)
        .order_by(Message.timestamp.asc())
        .all()
    )
    history_pairs = [(m.question, m.answer) for m in history_rows]

    normalized_q = normalize_query(req.question)
    retrieval_q = build_contextual_retrieval_query(normalized_q, history_pairs)

    trace = retrieve_evidence(
        db=db,
        question=retrieval_q,
        workspace_id=workspace_id,
        company=req.company,
        financial_year=req.financial_year,
        document_type=req.document_type,
        document_ids=req.document_ids,
        retrieval_mode=req.retrieval_mode,
        settings=settings,
    )

    try:
        rag_result, gen_latency_ms = generate_grounded_answer(
            question=normalized_q,
            trace=trace,
            history=history_pairs,
            settings=settings,
        )
    except RuntimeError as exc:
        # Expose real retrieved passages cleanly even when GEMINI_API_KEY is unset
        retrieved_preview = [
            {
                "document_id": c.payload.get("document_id"),
                "document_name": c.payload.get("source_filename"),
                "company": c.payload.get("company"),
                "financial_year": c.payload.get("financial_year"),
                "page_number": c.payload.get("page_number"),
                "supporting_text": c.text[:450],
                "score": round(float(c.rerank_score), 4),
            }
            for c in trace.chunks
        ]
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": str(exc),
                "conversation_id": conv.conversation_id,
                "retrieval_method": trace.retrieval_method,
                "retrieved_evidence": retrieved_preview,
                "latency_ms": {
                    "retrieval_ms": trace.retrieval_latency_ms,
                    "reranking_ms": trace.reranking_latency_ms,
                },
            },
        )
    except Exception as exc:
        logger.exception("Gemini LLM generation failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM generation error: {exc}",
        )

    total_ms = round(trace.retrieval_latency_ms + trace.reranking_latency_ms + gen_latency_ms, 2)
    latency_payload = {
        "retrieval_ms": trace.retrieval_latency_ms,
        "reranking_ms": trace.reranking_latency_ms,
        "generation_ms": gen_latency_ms,
        "total_ms": total_ms,
    }

    msg = Message(
        message_id=str(uuid.uuid4()),
        conversation_id=conv.conversation_id,
        workspace_id=workspace_id,
        question=normalized_q,
        answer=str(rag_result["answer"]),
        citations_json=rag_result["citations"],
        confidence=str(rag_result["confidence"]),
        insufficient_evidence=bool(rag_result["insufficient_evidence"]),
        retrieval_method=str(rag_result["retrieval_method"]),
        latency_json=latency_payload,
        retrieved_chunks_count=len(trace.chunks),
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)

    return ChatQueryResponse(
        conversation_id=conv.conversation_id,
        message_id=msg.message_id,
        question=msg.question,
        answer=msg.answer,
        citations=[Citation(**c) for c in (msg.citations_json or [])],
        confidence=msg.confidence,
        insufficient_evidence=msg.insufficient_evidence,
        retrieval_method=msg.retrieval_method,
        retrieved_chunks_count=msg.retrieved_chunks_count,
        latency_ms=latency_payload,
    )


# -------------------- Financial Analytics & Comparison API --------------------


@router.post("/analytics/extract")
def extract_metrics_endpoint(
    req: AnalyticsExtractRequest,
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> Dict[str, Any]:
    q = db.query(Document).filter(
        Document.workspace_id == workspace_id,
        Document.processing_status == "indexed",
    )
    if req.document_id:
        q = q.filter(Document.document_id == req.document_id)
    docs = q.all()
    if not docs:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No indexed documents found.")

    extracted_summary: List[Dict[str, Any]] = []
    for doc in docs:
        parsed = extract_pdf_pages(Path(doc.storage_path))
        rows = extract_and_store_metrics(db=db, doc=doc, pages=parsed.pages, settings=settings, force=req.force)
        extracted_summary.append(
            {"document_id": doc.document_id, "filename": doc.filename, "metrics_count": len(rows)}
        )
    return {"processed_documents": len(extracted_summary), "details": extracted_summary}


@router.get("/analytics/metrics", response_model=AnalyticsMetricsResponse)
def get_analytics_metrics(
    company: Optional[str] = Query(default=None),
    financial_year: Optional[str] = Query(default=None),
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
) -> AnalyticsMetricsResponse:
    all_docs = db.query(Document).filter(Document.workspace_id == workspace_id).all()
    docs_by_id = {d.document_id: d for d in all_docs}

    q = db.query(FinancialMetric).filter(FinancialMetric.workspace_id == workspace_id)
    if company:
        q = q.filter(FinancialMetric.company.ilike(company.strip()))
    if financial_year:
        q = q.filter(FinancialMetric.financial_year == financial_year.strip())
    metrics = q.order_by(FinancialMetric.company.asc(), FinancialMetric.financial_year.asc()).all()

    # For accurate YoY ratio calculation, fetch all workspace metrics (filtered after if needed)
    all_metrics = db.query(FinancialMetric).filter(FinancialMetric.workspace_id == workspace_id).all()
    ratios = compute_ratios_for_workspace(all_metrics, docs_by_id)
    if company:
        ratios = [r for r in ratios if r["company"].lower() == company.strip().lower()]
    if financial_year:
        ratios = [r for r in ratios if r["financial_year"] == financial_year.strip()]

    companies = sorted({m.company for m in all_metrics})
    years = sorted({m.financial_year for m in all_metrics})

    out_metrics = [
        FinancialMetricOut(
            metric_id=m.metric_id,
            document_id=m.document_id,
            document_name=docs_by_id[m.document_id].filename if m.document_id in docs_by_id else None,
            company=m.company,
            financial_year=m.financial_year,
            metric_name=m.metric_name,
            metric_value=m.metric_value,
            unit=m.unit,
            currency=m.currency,
            accounting_period=m.accounting_period,
            page_number=m.page_number,
            source_text=m.source_text,
            extraction_method=m.extraction_method,
        )
        for m in metrics
    ]

    return AnalyticsMetricsResponse(
        metrics=out_metrics,
        ratios=[ComputedRatioOut(**r) for r in ratios],
        companies=companies,
        financial_years=years,
    )


@router.post("/analytics/compare", response_model=CompareResponse)
def compare_companies(
    req: CompareRequest,
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
) -> CompareResponse:
    all_docs = db.query(Document).filter(Document.workspace_id == workspace_id).all()
    docs_by_id = {d.document_id: d for d in all_docs}
    all_metrics = db.query(FinancialMetric).filter(FinancialMetric.workspace_id == workspace_id).all()
    all_ratios = compute_ratios_for_workspace(all_metrics, docs_by_id)

    def _build_snapshot(comp_name: str, target_year: Optional[str]) -> CompanySnapshot:
        comp_metrics = [m for m in all_metrics if m.company.lower() == comp_name.strip().lower()]
        if not comp_metrics:
            return CompanySnapshot(
                company=comp_name,
                financial_year=target_year,
                metrics={m: None for m in STANDARD_METRICS},
                ratios={"Revenue Growth": None, "Operating Margin": None, "Net Profit Margin": None, "Debt-to-Equity": None},
            )
        avail_years = sorted({m.financial_year for m in comp_metrics})
        chosen_year = target_year if target_year in avail_years else avail_years[-1]
        yr_metrics = [m for m in comp_metrics if m.financial_year == chosen_year]

        metric_map: Dict[str, Optional[float]] = {m: None for m in STANDARD_METRICS}
        period = None
        currency = None
        unit = None
        src_docs: List[str] = []
        for m in yr_metrics:
            if metric_map.get(m.metric_name) is None or m.extraction_method == "deterministic":
                metric_map[m.metric_name] = m.metric_value
            if not period:
                period = m.accounting_period
            if not currency:
                currency = m.currency
            if not unit and m.unit != "per_share":
                unit = m.unit
            d = docs_by_id.get(m.document_id)
            if d and d.filename not in src_docs:
                src_docs.append(d.filename)

        ratio_map: Dict[str, Optional[float]] = {
            "Revenue Growth": None,
            "Operating Margin": None,
            "Net Profit Margin": None,
            "Debt-to-Equity": None,
        }
        for r in all_ratios:
            if r["company"].lower() == comp_name.strip().lower() and r["financial_year"] == chosen_year:
                ratio_map[r["ratio_name"]] = r["value"]

        return CompanySnapshot(
            company=yr_metrics[0].company if yr_metrics else comp_name,
            financial_year=chosen_year,
            accounting_period=period,
            currency=currency,
            unit=unit,
            metrics=metric_map,
            ratios=ratio_map,
            source_documents=src_docs,
        )

    snap_a = _build_snapshot(req.company_a, req.financial_year_a)
    snap_b = _build_snapshot(req.company_b, req.financial_year_b)

    warnings: List[str] = []
    if snap_a.financial_year != snap_b.financial_year:
        warnings.append(
            f"Reporting year mismatch: comparing {snap_a.company} FY{snap_a.financial_year} against {snap_b.company} FY{snap_b.financial_year}."
        )
    if snap_a.accounting_period and snap_b.accounting_period:
        # Flag fiscal calendar differences (e.g. Jan vs Sep vs Dec)
        month_a = re.search(r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)", snap_a.accounting_period, re.I)
        month_b = re.search(r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)", snap_b.accounting_period, re.I)
        if month_a and month_b and month_a.group(1).lower() != month_b.group(1).lower():
            warnings.append(
                f"Fiscal calendar mismatch: {snap_a.company} ({snap_a.accounting_period}) vs {snap_b.company} ({snap_b.accounting_period})."
            )
    if snap_a.currency and snap_b.currency and snap_a.currency != snap_b.currency:
        warnings.append(f"Currency difference: {snap_a.currency} vs {snap_b.currency}.")
    if snap_a.unit and snap_b.unit and snap_a.unit != snap_b.unit:
        warnings.append(f"Unit difference: {snap_a.unit} vs {snap_b.unit}.")
    if snap_a.company.lower() == "amazon" or snap_b.company.lower() == "amazon":
        warnings.append(
            "Accounting presentation note: Amazon includes Cost of Sales inside Total Operating Expenses, whereas Apple and NVIDIA present Cost of Revenue above Gross Margin."
        )

    return CompareResponse(company_a=snap_a, company_b=snap_b, warnings=warnings)


# -------------------- Evaluation API --------------------


@router.get("/evaluation/benchmark")
def get_benchmark_questions() -> Dict[str, Any]:
    return {"questions": load_benchmark_dataset()}


@router.post("/evaluation/run", response_model=EvaluationRunOut)
def run_evaluation_endpoint(
    req: EvaluationRunRequest,
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> EvaluationRunOut:
    try:
        run = run_benchmark_evaluation(
            db=db,
            workspace_id=workspace_id,
            config_name=req.config_name,
            retrieval_mode=req.retrieval_mode,
            max_questions=req.max_questions,
            use_llm_judge=req.use_llm_judge,
            settings=settings,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    return _serialize_evaluation_run(run)


@router.get("/evaluation/results", response_model=List[EvaluationRunOut])
def get_evaluation_results(
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
) -> List[EvaluationRunOut]:
    runs = (
        db.query(EvaluationRun)
        .filter(EvaluationRun.workspace_id == workspace_id)
        .order_by(EvaluationRun.created_at.desc())
        .limit(15)
        .all()
    )
    return [_serialize_evaluation_run(r) for r in runs]


def _serialize_evaluation_run(run: EvaluationRun) -> EvaluationRunOut:
    return EvaluationRunOut(
        run_id=run.run_id,
        config_name=run.config_name,
        retrieval_mode=run.retrieval_mode,
        total_questions=run.total_questions,
        avg_faithfulness=run.avg_faithfulness,
        avg_answer_relevancy=run.avg_answer_relevancy,
        avg_context_precision=run.avg_context_precision,
        avg_context_recall=run.avg_context_recall,
        avg_retrieval_latency_ms=run.avg_retrieval_latency_ms,
        avg_reranking_latency_ms=run.avg_reranking_latency_ms,
        avg_generation_latency_ms=run.avg_generation_latency_ms,
        avg_total_latency_ms=run.avg_total_latency_ms,
        llm_judge_available=run.llm_judge_available,
        notes=run.notes,
        created_at=run.created_at,
        results=[
            EvaluationResultItem(
                result_id=res.result_id,
                question_id=res.question_id,
                question=res.question,
                expected_answer=res.expected_answer,
                expected_source=res.expected_source,
                generated_answer=res.generated_answer,
                retrieved_sources=res.retrieved_sources_json or [],
                faithfulness=res.faithfulness,
                answer_relevancy=res.answer_relevancy,
                context_precision=res.context_precision,
                context_recall=res.context_recall,
                retrieval_latency_ms=res.retrieval_latency_ms,
                reranking_latency_ms=res.reranking_latency_ms,
                generation_latency_ms=res.generation_latency_ms,
                total_latency_ms=res.total_latency_ms,
                retrieved_chunks_count=res.retrieved_chunks_count,
                insufficient_evidence=res.insufficient_evidence,
            )
            for res in run.results
        ],
    )
