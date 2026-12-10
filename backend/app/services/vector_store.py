import logging
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.core.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class DenseHit:
    chunk_id: str
    score: float
    rank: int
    payload: Dict[str, object]


class QdrantVectorStore:
    """Qdrant vector store abstraction supporting both remote URL and local embedded storage."""

    def __init__(self, collection_name: str, vector_size: int, qdrant_url: str, qdrant_path: str) -> None:
        self.collection_name = collection_name
        self.vector_size = vector_size
        self._lock = threading.RLock()
        if qdrant_url:
            logger.info("Connecting to Qdrant server at %s", qdrant_url)
            self.client = QdrantClient(url=qdrant_url, timeout=30)
            self.mode = "remote"
        else:
            logger.info("Using embedded Qdrant storage at %s", qdrant_path)
            self.client = QdrantClient(path=qdrant_path)
            self.mode = "embedded"
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        with self._lock:
            collections = {c.name for c in self.client.get_collections().collections}
            if self.collection_name not in collections:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
                )

    def upsert_chunks(
        self,
        chunk_ids: List[str],
        vectors: List[List[float]],
        payloads: List[Dict[str, object]],
        batch_size: int = 64,
    ) -> None:
        if not chunk_ids:
            return
        points = [
            PointStruct(id=cid, vector=vec, payload=payload)
            for cid, vec, payload in zip(chunk_ids, vectors, payloads)
        ]
        for start in range(0, len(points), batch_size):
            with self._lock:
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points[start : start + batch_size],
                    wait=True,
                )

    def delete_document(self, document_id: str, workspace_id: Optional[str] = None) -> None:
        must = [FieldCondition(key="document_id", match=MatchValue(value=document_id))]
        if workspace_id:
            must.append(FieldCondition(key="workspace_id", match=MatchValue(value=workspace_id)))
        with self._lock:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=FilterSelector(filter=Filter(must=must)),
                wait=True,
            )

    def search(
        self,
        query_vector: List[float],
        workspace_id: str = "default",
        top_k: int = 15,
        company: Optional[str] = None,
        financial_year: Optional[str] = None,
        document_type: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
    ) -> List[DenseHit]:
        must = [FieldCondition(key="workspace_id", match=MatchValue(value=workspace_id))]
        if company:
            must.append(FieldCondition(key="company", match=MatchValue(value=company.strip())))
        if financial_year:
            must.append(FieldCondition(key="financial_year", match=MatchValue(value=financial_year.strip())))
        if document_type:
            must.append(FieldCondition(key="document_type", match=MatchValue(value=document_type.strip())))
        if document_ids:
            must.append(FieldCondition(key="document_id", match=MatchAny(any=document_ids)))

        query_filter = Filter(must=must)
        with self._lock:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
        hits: List[DenseHit] = []
        for idx, pt in enumerate(response.points, start=1):
            payload = dict(pt.payload or {})
            hits.append(
                DenseHit(
                    chunk_id=str(pt.id),
                    score=float(pt.score),
                    rank=idx,
                    payload=payload,
                )
            )
        return hits


@lru_cache(maxsize=1)
def get_vector_store() -> QdrantVectorStore:
    settings = get_settings()
    return QdrantVectorStore(
        collection_name=settings.qdrant_collection,
        vector_size=settings.embedding_dimension,
        qdrant_url=settings.qdrant_url,
        qdrant_path=settings.qdrant_path,
    )
