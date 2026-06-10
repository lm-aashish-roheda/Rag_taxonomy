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
    # OpenRouter is the primary LLM gateway (supports Gemini, Claude, GPT, etc.)
    openrouter_api_key: str = Field(..., env="OPENROUTER_API_KEY")

    # ── LLM model (change this to switch providers) ───────────────────────────
    # Examples:
    #   "google/gemini-2.5-flash"
    #   "anthropic/claude-3-5-haiku"
    #   "openai/gpt-4o-mini"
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
    # 20 candidates per query. With multi-query retrieval in rag.py, the LLM
    # sees up to 40 deduplicated candidates — much richer context.
    retrieval_top_k: int = 10

    # ── LLM generation ────────────────────────────────────────────────────────
    llm_max_tokens: int = 512      # taxonomy paths are short — no need for 2048
    llm_temperature: float = 0.0  # fully deterministic for classification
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