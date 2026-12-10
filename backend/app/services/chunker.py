import logging
import re
from dataclasses import dataclass
from typing import Dict, List

import tiktoken

from app.services.pdf_parser import ExtractedPage

logger = logging.getLogger(__name__)


@dataclass
class ChunkRecord:
    chunk_text: str
    page_number: int
    chunk_index: int
    token_count: int
    metadata: Dict[str, object]


class TokenCounter:
    """Wrapper over tiktoken cl100k_base with regex fallback."""

    def __init__(self) -> None:
        try:
            self._enc = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self._enc = None

    def encode(self, text: str) -> List[int]:
        if self._enc is not None:
            return self._enc.encode(text, disallowed_special=())
        # Fallback word-piece approximation
        return [i for i, _ in enumerate(re.findall(r"\S+\s*", text))]

    def count(self, text: str) -> int:
        if self._enc is not None:
            return len(self._enc.encode(text, disallowed_special=()))
        return len(re.findall(r"\S+", text))

    def decode(self, tokens: List[int]) -> str:
        if self._enc is not None:
            return self._enc.decode(tokens)
        return ""


_COUNTER = TokenCounter()


def chunk_pages(
    pages: List[ExtractedPage],
    document_id: str,
    company: str,
    financial_year: str,
    document_type: str,
    source_filename: str,
    workspace_id: str = "default",
    chunk_size_tokens: int = 700,
    chunk_overlap_tokens: int = 120,
) -> List[ChunkRecord]:
    """
    Page-aware overlapping text chunker.
    Each chunk stays strictly within a single PDF page so citations always point
    to the exact original page number.
    """
    if chunk_size_tokens < 100:
        raise ValueError("chunk_size_tokens must be at least 100.")
    if chunk_overlap_tokens >= chunk_size_tokens:
        raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens.")

    chunks: List[ChunkRecord] = []
    global_idx = 0

    for page in pages:
        text = page.text.strip()
        if not text:
            continue

        total_tokens = _COUNTER.count(text)
        if total_tokens <= chunk_size_tokens:
            chunks.append(
                ChunkRecord(
                    chunk_text=text,
                    page_number=page.page_number,
                    chunk_index=global_idx,
                    token_count=total_tokens,
                    metadata={
                        "document_id": document_id,
                        "workspace_id": workspace_id,
                        "company": company,
                        "financial_year": financial_year,
                        "document_type": document_type,
                        "page_number": page.page_number,
                        "chunk_index": global_idx,
                        "source_filename": source_filename,
                    },
                )
            )
            global_idx += 1
            continue

        # Split by paragraphs/lines first to avoid breaking tables mid-row when possible,
        # then pack into token windows with overlap.
        if _COUNTER._enc is not None:
            token_ids = _COUNTER.encode(text)
            step = chunk_size_tokens - chunk_overlap_tokens
            start = 0
            while start < len(token_ids):
                end = min(start + chunk_size_tokens, len(token_ids))
                slice_text = _COUNTER.decode(token_ids[start:end]).strip()
                if slice_text:
                    chunks.append(
                        ChunkRecord(
                            chunk_text=slice_text,
                            page_number=page.page_number,
                            chunk_index=global_idx,
                            token_count=end - start,
                            metadata={
                                "document_id": document_id,
                                "workspace_id": workspace_id,
                                "company": company,
                                "financial_year": financial_year,
                                "document_type": document_type,
                                "page_number": page.page_number,
                                "chunk_index": global_idx,
                                "source_filename": source_filename,
                            },
                        )
                    )
                    global_idx += 1
                if end >= len(token_ids):
                    break
                start += step
        else:
            words = text.split()
            step = max(1, chunk_size_tokens - chunk_overlap_tokens)
            start = 0
            while start < len(words):
                end = min(start + chunk_size_tokens, len(words))
                slice_text = " ".join(words[start:end]).strip()
                if slice_text:
                    chunks.append(
                        ChunkRecord(
                            chunk_text=slice_text,
                            page_number=page.page_number,
                            chunk_index=global_idx,
                            token_count=end - start,
                            metadata={
                                "document_id": document_id,
                                "workspace_id": workspace_id,
                                "company": company,
                                "financial_year": financial_year,
                                "document_type": document_type,
                                "page_number": page.page_number,
                                "chunk_index": global_idx,
                                "source_filename": source_filename,
                            },
                        )
                    )
                    global_idx += 1
                if end >= len(words):
                    break
                start += step

    return chunks
