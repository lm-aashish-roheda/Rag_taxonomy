"""
Centralised configuration for the Taxonomy RAG pipeline.
All tunable knobs live here — no magic strings scattered across modules.
"""

from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # ── API Keys ──────────────────────────────────────────────────────────────
    openrouter_api_key: str = Field(..., env="OPENROUTER_API_KEY")

    # ── Stage 1: Retrieval model (embedding — unchanged) ──────────────────────
    # Only used for vectorstore build & FAISS search — not an LLM call.

    # ── Stage 2: Reranker — Gemini 2.5 Flash Lite ────────────────────────────
    # Receives all 20 retrieved chunks, returns the best `reranker_top_n`.
    # Fast and cheap — ideal for the reranking step.
    reranker_model: str = Field(
        default="google/gemini-2.5-flash",
        env="RERANKER_MODEL",
    )
    reranker_top_n: int = Field(
        default=7,
        env="RERANKER_TOP_N",
    )

    # ── Stage 3: Final classifier — Gemini 2.5 Flash ─────────────────────────
    # Receives the top-7 reranked chunks, returns one taxonomy hierarchy.
    final_model: str = Field(
        default="google/gemini-2.5-pro",
        env="FINAL_MODEL",
    )

    # ── Legacy field (kept so .env files don't break) ─────────────────────────
    # If you still have OPENROUTER_MODEL in your .env it is silently ignored.
    openrouter_model: str = Field(
        default="google/gemini-2.5-flash-lite",
        env="OPENROUTER_MODEL",
    )

    # ── Paths ─────────────────────────────────────────────────────────────────
    data_path: Path = Field(default=BASE_DIR / "data" / "table1.csv")
    vectorstore_dir: Path = Field(default=BASE_DIR / "vectorstore")

    # ── Embedding model ───────────────────────────────────────────────────────
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = 64

    # ── FAISS retrieval ───────────────────────────────────────────────────────
    # 20 candidates per query go to the reranker (Stage 2).
    retrieval_top_k: int = 25

    # ── LLM generation ────────────────────────────────────────────────────────
    llm_max_tokens: int = 512
    llm_temperature: float = 0.0
    llm_timeout_seconds: int = 30

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: str = "INFO"
    log_dir: Path = Field(default=BASE_DIR / "logs")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

    @property
    def faiss_index_path(self) -> Path:
        return self.vectorstore_dir / "index.faiss"

    @property
    def documents_path(self) -> Path:
        return self.vectorstore_dir / "documents.pkl"

    @property
    def metadata_path(self) -> Path:
        return self.vectorstore_dir / "metadata.pkl"


# Singleton — import `settings` everywhere instead of re-instantiating
settings = Settings()