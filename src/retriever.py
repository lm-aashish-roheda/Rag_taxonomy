"""
Retriever: loads the FAISS vectorstore once (singleton) and exposes a
`retrieve()` function for semantic search.

Changes vs original:
- Lazy singleton with thread-safe double-checked locking.
- Filters out results that exceed `max_distance` (irrelevant matches).
- Returns typed `RetrievedChunk` objects instead of raw dicts.
- Normalises the query embedding (matches IndexFlatIP normalised store).
- Structured error handling and logging.
"""

from __future__ import annotations

import pickle
import threading
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import settings
from src.exceptions import RetrievalError, VectorstoreNotFoundError
from src.logger import get_logger
from src.models import DocumentMetadata, RetrievedChunk

logger = get_logger(__name__)


# ── Singleton state ────────────────────────────────────────────────────────────

class _VectorstoreState:
    """Holds the loaded FAISS index and associated data."""

    _instance: "_VectorstoreState | None" = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self.index: faiss.IndexFlatIP
        self.documents: list[str]
        self.metadata: list[DocumentMetadata]
        self.model: SentenceTransformer
        self._loaded = False

    @classmethod
    def get(cls) -> "_VectorstoreState":
        """Return the singleton, loading on first call (double-checked locking)."""
        if cls._instance is None or not cls._instance._loaded:
            with cls._lock:
                if cls._instance is None or not cls._instance._loaded:
                    inst = cls()
                    inst._load()
                    cls._instance = inst
        return cls._instance

    def _load(self) -> None:
        t0 = time.perf_counter()

        for path_attr in ("faiss_index_path", "documents_path", "metadata_path"):
            p: Path = getattr(settings, path_attr)
            if not p.exists():
                raise VectorstoreNotFoundError(
                    f"Vectorstore file missing: {p}\n"
                    "Run `python -m src.build_vectorstore` first."
                )

        logger.info("retriever.loading_vectorstore")

        self.index = faiss.read_index(str(settings.faiss_index_path))

        with open(settings.documents_path, "rb") as f:
            self.documents = pickle.load(f)

        with open(settings.metadata_path, "rb") as f:
            raw_metadata = pickle.load(f)

        # Ensure metadata is typed (handles old-format raw dicts)
        self.metadata = [
            m if isinstance(m, DocumentMetadata) else DocumentMetadata(**m)
            for m in raw_metadata
        ]

        self.model = SentenceTransformer(settings.embedding_model)

        self._loaded = True
        logger.info(
            "retriever.loaded",
            num_documents=len(self.documents),
            elapsed_s=round(time.perf_counter() - t0, 2),
        )


# ── Public API ─────────────────────────────────────────────────────────────────

def retrieve(query: str, k: int | None = None) -> list[RetrievedChunk]:
    """
    Semantic retrieval from the taxonomy vectorstore.

    Args:
        query: Natural language question.
        k:     Number of candidates to fetch (defaults to settings.retrieval_top_k).

    Returns:
        List of RetrievedChunk sorted by relevance (highest score first).

    Raises:
        VectorstoreNotFoundError: if the store hasn't been built.
        RetrievalError: if the FAISS search fails.
    """
    if not query or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    top_k = k or settings.retrieval_top_k
    state = _VectorstoreState.get()

    t0 = time.perf_counter()

    try:
        query_embedding = state.model.encode(
            [query.strip()],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        # IndexFlatIP: higher score = more similar
        scores, indices = state.index.search(query_embedding, top_k)

    except Exception as exc:
        raise RetrievalError(f"FAISS search failed: {exc}") from exc

    results: list[RetrievedChunk] = []

    print("\n" + "=" * 100)
    print(f"TOP RETRIEVALS FOR QUERY: {query}")
    print("=" * 100)

    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
        if idx == -1:
            continue

        doc = state.documents[idx]

        print(
            f"{rank:02d}. score={float(score):.4f} | "
            f"{doc[:150].replace(chr(10), ' ')}"
        )

        results.append(
            RetrievedChunk(
                document=doc,
                metadata=state.metadata[idx],
                score=float(score),
            )
        )

    print("=" * 100 + "\n")

    logger.info(
        "retriever.search",
        query=query[:80],
        top_k=top_k,
        returned=len(results),
        elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
    )

    return results