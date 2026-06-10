"""
Build (or rebuild) the FAISS vectorstore from the taxonomy CSV.

Run once before serving:
    python -m src.build_vectorstore

Changes vs original:
- Atomic write: builds to a temp dir, then swaps → no partial/corrupted store.
- Uses settings-driven batch size for memory efficiency.
- Emits structured logs and timing.
- Uses IngestError / EmbeddingError for clean error surfaces.
"""

from __future__ import annotations

import pickle
import shutil
import tempfile
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import settings
from src.exceptions import EmbeddingError, IngestError
from src.ingest import load_and_ingest
from src.logger import configure_logging, get_logger

logger = get_logger(__name__)


def build_vectorstore(csv_path: Path | None = None) -> None:
    """
    Embed all taxonomy documents and persist the FAISS index + pickles.

    The write is atomic: we write to a temp directory, then rename into place.
    """
    configure_logging()
    t0 = time.perf_counter()

    # 1. Ingest ────────────────────────────────────────────────────────────────
    data = load_and_ingest(csv_path)
    documents, metadata = data.documents, data.metadata

    # 2. Embed ─────────────────────────────────────────────────────────────────
    logger.info(
        "vectorstore.embed_start",
        model=settings.embedding_model,
        num_documents=len(documents),
        batch_size=settings.embedding_batch_size,
    )

    try:
        model = SentenceTransformer(settings.embedding_model)
        embeddings: np.ndarray = model.encode(
            documents,
            batch_size=settings.embedding_batch_size,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True,   # cosine similarity via inner-product
        )
    except Exception as exc:
        raise EmbeddingError(f"Embedding failed: {exc}") from exc

    logger.info(
        "vectorstore.embed_done",
        shape=list(embeddings.shape),
        elapsed_s=round(time.perf_counter() - t0, 2),
    )

    # 3. Build FAISS index ────────────────────────────────────────────────────
    # IndexFlatIP (inner product) works correctly with normalised embeddings
    # and is equivalent to cosine similarity.
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype("float32"))

    # 4. Atomic write ─────────────────────────────────────────────────────────
    settings.vectorstore_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=settings.vectorstore_dir) as tmp:
        tmp_path = Path(tmp)

        faiss.write_index(index, str(tmp_path / "index.faiss"))

        with open(tmp_path / "documents.pkl", "wb") as f:
            pickle.dump(documents, f, protocol=pickle.HIGHEST_PROTOCOL)

        with open(tmp_path / "metadata.pkl", "wb") as f:
            pickle.dump(metadata, f, protocol=pickle.HIGHEST_PROTOCOL)

        # Swap temp files into the real vectorstore dir
        for fname in ("index.faiss", "documents.pkl", "metadata.pkl"):
            src = tmp_path / fname
            dst = settings.vectorstore_dir / fname
            shutil.move(str(src), str(dst))

    elapsed = round(time.perf_counter() - t0, 2)
    logger.info(
        "vectorstore.saved",
        path=str(settings.vectorstore_dir),
        elapsed_s=elapsed,
    )
    print(f"✓ Vectorstore built in {elapsed}s → {settings.vectorstore_dir}")


if __name__ == "__main__":
    build_vectorstore()