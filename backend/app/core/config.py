from functools import lru_cache
from pathlib import Path
from typing import List
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    app_name: str = "FinSight API"
    app_version: str = "1.0.0"

    # LLM
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    # Storage & Databases
    database_url: str = f"sqlite:///{(BASE_DIR / 'data' / 'finsight.db').as_posix()}"
    qdrant_url: str = ""
    qdrant_path: str = str(BASE_DIR / "data" / "qdrant_storage")
    qdrant_collection: str = "finsight_chunks"
    upload_dir: str = str(BASE_DIR / "data" / "uploads")

    # Embeddings & Reranking
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    embedding_dimension: int = 384

    # Chunking
    chunk_size_tokens: int = 700
    chunk_overlap_tokens: int = 120

    # Retrieval
    dense_top_k: int = 15
    sparse_top_k: int = 15
    rrf_k: int = 60
    rerank_top_k: int = 5
    min_rerank_score: float = -4.5
    min_rrf_score: float = 0.008

    # Security & Upload validation
    max_upload_mb: int = 100
    allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000"
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @model_validator(mode="after")
    def _resolve_relative_paths(self) -> "Settings":
        if self.qdrant_path.startswith("./") or self.qdrant_path.startswith(".\\"):
            self.qdrant_path = str((BASE_DIR / self.qdrant_path[2:]).resolve())
        if self.upload_dir.startswith("./") or self.upload_dir.startswith(".\\"):
            self.upload_dir = str((BASE_DIR / self.upload_dir[2:]).resolve())
        if self.database_url.startswith("sqlite:///./"):
            rel = self.database_url[len("sqlite:///./"):]
            self.database_url = f"sqlite:///{(BASE_DIR / rel).resolve().as_posix()}"
        return self

    def ensure_directories(self) -> None:
        Path(self.upload_dir).mkdir(parents=True, exist_ok=True)
        Path(self.qdrant_path).mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite:///"):
            db_path = Path(self.database_url.replace("sqlite:///", "", 1))
            db_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
