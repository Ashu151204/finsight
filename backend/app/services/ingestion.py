import logging
import re
import uuid
from pathlib import Path
from typing import Optional, Tuple

from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models import Document, DocumentChunk
from app.services.chunker import chunk_pages
from app.services.embeddings import get_embedding_service
from app.services.financial_extractor import extract_and_store_metrics
from app.services.pdf_parser import (
    PDFValidationError,
    compute_sha256_bytes,
    detect_pdf_metadata,
    extract_pdf_pages,
    validate_pdf_bytes,
)
from app.services.vector_store import get_vector_store

logger = logging.getLogger(__name__)


class DuplicateDocumentError(Exception):
    """Raised when an identical document hash is already indexed in the workspace."""


def _sanitize_filename(filename: str) -> str:
    base = Path(filename).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", base) or "document.pdf"


def ingest_pdf_document(
    db: Session,
    filename: str,
    file_bytes: bytes,
    company: Optional[str] = None,
    financial_year: Optional[str] = None,
    document_type: Optional[str] = None,
    workspace_id: str = "default",
    is_demo: bool = False,
    settings: Optional[Settings] = None,
) -> Tuple[Document, int]:
    """
    Execute the full 10-step document ingestion pipeline:
    1. Accept & sanitize PDF
    2. Validate type, magic header, size, and SHA-256 duplicate check
    3. Parse text page-by-page with PyMuPDF & clean headers/footers
    4. Page-aware chunking (~700 tokens, 120 overlap)
    5. Generate BGE-small-en-v1.5 embeddings
    6. Upsert vectors into Qdrant + chunk metadata in SQL database
    7. Extract structured financial metrics
    8. Mark document as indexed
    """
    settings = settings or get_settings()
    settings.ensure_directories()

    safe_name = _sanitize_filename(filename)
    validate_pdf_bytes(safe_name, file_bytes, settings.max_upload_bytes)
    content_hash = compute_sha256_bytes(file_bytes)

    existing = (
        db.query(Document)
        .filter(
            Document.workspace_id == workspace_id,
            Document.content_hash == content_hash,
        )
        .first()
    )
    if existing is not None:
        raise DuplicateDocumentError(
            f"Duplicate document detected: '{existing.filename}' (ID {existing.document_id}) "
            f"has identical content and is already {existing.processing_status}."
        )

    doc_id = str(uuid.uuid4())
    storage_path = Path(settings.upload_dir) / f"{doc_id}_{safe_name}"
    storage_path.write_bytes(file_bytes)

    doc: Optional[Document] = None
    try:
        parsed = extract_pdf_pages(storage_path, data=file_bytes)

        clean_company = (company or "").strip()
        clean_year = (financial_year or "").strip()
        clean_type = (document_type or "").strip()
        if not clean_company or not clean_year or not clean_type:
            auto_company, auto_year, auto_type = detect_pdf_metadata(
                pages=parsed.pages,
                filename=safe_name,
                gemini_api_key=settings.gemini_api_key,
                gemini_model=settings.gemini_model,
            )
            clean_company = clean_company or auto_company
            clean_year = clean_year or auto_year
            clean_type = clean_type or auto_type

        doc = Document(
            document_id=doc_id,
            workspace_id=workspace_id,
            filename=safe_name,
            storage_path=str(storage_path),
            company=clean_company,
            financial_year=clean_year,
            document_type=clean_type or "annual_report",
            processing_status="processing",
            page_count=0,
            chunk_count=0,
            content_hash=content_hash,
            file_size_bytes=len(file_bytes),
            is_demo=is_demo,
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)

        chunks = chunk_pages(
            pages=parsed.pages,
            document_id=doc.document_id,
            company=doc.company,
            financial_year=doc.financial_year,
            document_type=doc.document_type,
            source_filename=doc.filename,
            workspace_id=workspace_id,
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
        )
        if not chunks:
            raise PDFValidationError("No indexable text chunks could be created from this PDF.")

        embedder = get_embedding_service()
        vector_store = get_vector_store()

        texts = [c.chunk_text for c in chunks]
        vectors = embedder.embed_documents(texts)

        chunk_ids = [str(uuid.uuid4()) for _ in chunks]
        payloads = []
        for cid, chunk in zip(chunk_ids, chunks):
            payload = dict(chunk.metadata)
            payload["chunk_id"] = cid
            payload["chunk_text"] = chunk.chunk_text
            payloads.append(payload)

            db.add(
                DocumentChunk(
                    chunk_id=cid,
                    document_id=doc.document_id,
                    workspace_id=workspace_id,
                    chunk_text=chunk.chunk_text,
                    embedding_reference=f"qdrant:{settings.qdrant_collection}:{cid}",
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    token_count=chunk.token_count,
                    metadata_json=chunk.metadata,
                )
            )

        vector_store.upsert_chunks(chunk_ids=chunk_ids, vectors=vectors, payloads=payloads)

        doc.page_count = parsed.page_count
        doc.chunk_count = len(chunks)
        doc.processing_status = "indexed"
        doc.error_message = None
        db.commit()
        db.refresh(doc)

        metrics = extract_and_store_metrics(db=db, doc=doc, pages=parsed.pages, settings=settings)
        logger.info(
            "Indexed %s (%s %s): %d pages, %d chunks, %d metrics",
            doc.filename,
            doc.company,
            doc.financial_year,
            doc.page_count,
            doc.chunk_count,
            len(metrics),
        )
        return doc, len(metrics)

    except Exception as exc:
        logger.error("Ingestion failed for %s: %s", safe_name, exc)
        # Clean up any partial vectors/chunks/files on failure
        if doc is not None:
            try:
                get_vector_store().delete_document(doc.document_id, workspace_id=workspace_id)
            except Exception:
                pass
        db.rollback()
        failed_doc = db.query(Document).filter(Document.document_id == doc_id).first()
        if failed_doc is not None:
            db.delete(failed_doc)
            db.commit()
        if storage_path.exists():
            storage_path.unlink(missing_ok=True)
        raise


def delete_document_completely(
    db: Session, document_id: str, workspace_id: str = "default"
) -> bool:
    doc = (
        db.query(Document)
        .filter(
            Document.document_id == document_id,
            Document.workspace_id == workspace_id,
        )
        .first()
    )
    if doc is None:
        return False

    try:
        get_vector_store().delete_document(doc.document_id, workspace_id=workspace_id)
    except Exception as exc:
        logger.warning("Qdrant vector deletion warning for %s: %s", doc.document_id, exc)

    storage_path = Path(doc.storage_path)
    if storage_path.exists():
        storage_path.unlink(missing_ok=True)

    db.delete(doc)
    db.commit()
    return True
