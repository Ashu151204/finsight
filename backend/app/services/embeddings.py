import logging
from functools import lru_cache
from typing import List

from fastembed import TextEmbedding

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Wrapper around fastembed TextEmbedding (BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        logger.info("Loading embedding model: %s", model_name)
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        if not texts:
            return []
        if hasattr(self._model, "passage_embed"):
            vectors = list(self._model.passage_embed(texts, batch_size=batch_size))
        else:
            vectors = list(self._model.embed(texts, batch_size=batch_size))
        return [v.tolist() for v in vectors]

    def embed_query(self, query: str) -> List[float]:
        if hasattr(self._model, "query_embed"):
            vec = next(iter(self._model.query_embed(query)))
        else:
            vec = next(iter(self._model.embed([query])))
        return vec.tolist()


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    settings = get_settings()
    return EmbeddingService(model_name=settings.embedding_model)
