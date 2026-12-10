import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from app.core.config import get_settings
from app.services.sparse_retriever import tokenize_financial_text

logger = logging.getLogger(__name__)


@dataclass
class RerankCandidate:
    chunk_id: str
    text: str
    rrf_score: float
    dense_score: Optional[float]
    sparse_score: Optional[float]
    dense_rank: Optional[int]
    sparse_rank: Optional[int]
    payload: Dict[str, object]
    rerank_score: float = 0.0


class CrossEncoderReranker:
    """
    Cross-encoder reranker backed by fastembed TextCrossEncoder (BAAI/bge-reranker-base),
    with transparent fallback to lexical + RRF scoring if the cross-encoder cannot load.
    """

    def __init__(self, model_name: str) -> None:
        self.requested_model = model_name
        self.active_model: Optional[str] = None
        self.reranker_active: bool = False
        self._encoder = None
        self._load_error: Optional[str] = None
        self._init_model()

    def _init_model(self) -> None:
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            for candidate_model in [self.requested_model, "Xenova/ms-marco-MiniLM-L-6-v2"]:
                try:
                    logger.info("Loading cross-encoder reranker: %s", candidate_model)
                    self._encoder = TextCrossEncoder(model_name=candidate_model)
                    self.active_model = candidate_model
                    self.reranker_active = True
                    return
                except Exception as inner_exc:
                    logger.warning("Could not load %s: %s", candidate_model, inner_exc)
                    self._load_error = str(inner_exc)
        except Exception as exc:
            self._load_error = str(exc)
            logger.warning("Cross-encoder reranker unavailable; using fallback strategy: %s", exc)

    def status_label(self) -> str:
        if self.reranker_active and self.active_model:
            return f"cross_encoder:{self.active_model}"
        return "fallback:lexical_rrf"

    def rerank(
        self, query: str, candidates: List[RerankCandidate], top_k: int = 5
    ) -> Tuple[List[RerankCandidate], str]:
        if not candidates:
            return [], "none"

        if self.reranker_active and self._encoder is not None:
            try:
                docs = [c.text[:2400] for c in candidates]
                scores = list(self._encoder.rerank(query, docs))
                for cand, score in zip(candidates, scores):
                    cand.rerank_score = float(score)
                ranked = sorted(candidates, key=lambda c: c.rerank_score, reverse=True)[:top_k]
                return ranked, "cross_encoder"
            except Exception as exc:
                logger.warning("Cross-encoder inference failed, falling back: %s", exc)

        # Deterministic fallback strategy: combine normalized RRF score with exact financial token overlap
        q_tokens = set(tokenize_financial_text(query))
        max_rrf = max((c.rrf_score for c in candidates), default=1.0) or 1.0
        for cand in candidates:
            doc_tokens = set(tokenize_financial_text(cand.text))
            overlap = len(q_tokens & doc_tokens) / max(1, len(q_tokens))
            cand.rerank_score = 0.65 * (cand.rrf_score / max_rrf) + 0.35 * overlap
        ranked = sorted(candidates, key=lambda c: c.rerank_score, reverse=True)[:top_k]
        return ranked, "fallback_lexical_rrf"


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoderReranker:
    settings = get_settings()
    return CrossEncoderReranker(model_name=settings.reranker_model)
