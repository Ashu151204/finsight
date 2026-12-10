import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi
from sqlalchemy.orm import Session

from app.db.models import Document, DocumentChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[.\-_/][A-Za-z0-9]+)*%?")


def tokenize_financial_text(text: str) -> List[str]:
    """
    Financial-aware tokenizer that preserves numbers, percentages, fiscal terms
    (e.g., 'FY2025', '10-K', '27.0B', '13.5%'), and normalized lowercased tokens.
    """
    tokens: List[str] = []
    for match in _TOKEN_RE.findall(text.lower()):
        cleaned = match.strip("._-/")
        if cleaned:
            tokens.append(cleaned)
            # Also split hyphenated/slashed components so 'non-gaap' matches 'gaap'
            if "-" in cleaned or "/" in cleaned:
                for sub in re.split(r"[-/]", cleaned):
                    if sub:
                        tokens.append(sub)
    return tokens


@dataclass
class SparseHit:
    chunk_id: str
    score: float
    rank: int
    payload: Dict[str, object]


class BM25Retriever:
    """Database-backed BM25 sparse retriever scoped by workspace and metadata filters."""

    def search(
        self,
        db: Session,
        query: str,
        workspace_id: str = "default",
        top_k: int = 15,
        company: Optional[str] = None,
        financial_year: Optional[str] = None,
        document_type: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
    ) -> List[SparseHit]:
        q = (
            db.query(DocumentChunk, Document)
            .join(Document, DocumentChunk.document_id == Document.document_id)
            .filter(
                DocumentChunk.workspace_id == workspace_id,
                Document.processing_status == "indexed",
            )
        )
        if company:
            q = q.filter(Document.company.ilike(company.strip()))
        if financial_year:
            q = q.filter(Document.financial_year == financial_year.strip())
        if document_type:
            q = q.filter(Document.document_type == document_type.strip())
        if document_ids:
            q = q.filter(Document.document_id.in_(document_ids))

        rows: List[Tuple[DocumentChunk, Document]] = q.all()
        if not rows:
            return []

        tokenized_corpus = [tokenize_financial_text(chunk.chunk_text) for chunk, _ in rows]
        query_tokens = tokenize_financial_text(query)
        if not query_tokens:
            return []

        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(query_tokens)

        scored_indices = sorted(
            [(idx, float(sc)) for idx, sc in enumerate(scores) if sc > 0.0],
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]

        hits: List[SparseHit] = []
        for rank_idx, (row_idx, score) in enumerate(scored_indices, start=1):
            chunk, doc = rows[row_idx]
            payload = dict(chunk.metadata_json or {})
            payload.update(
                {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "workspace_id": chunk.workspace_id,
                    "company": doc.company,
                    "financial_year": doc.financial_year,
                    "document_type": doc.document_type,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    "source_filename": doc.filename,
                    "chunk_text": chunk.chunk_text,
                }
            )
            hits.append(
                SparseHit(
                    chunk_id=chunk.chunk_id,
                    score=score,
                    rank=rank_idx,
                    payload=payload,
                )
            )
        return hits
