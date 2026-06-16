"""
RAG orchestrator — 3-stage taxonomy classifier.

Pipeline:
  Stage 1 — FAISS retrieve        : clean → embed → retrieve exactly 20
  Stage 2 — Gemini Flash Lite     : rerank 20 → best 5
  Stage 3 — Gemini Flash          : classify from 5 → 1 taxonomy path
"""

from __future__ import annotations

import re
import time

from src.exceptions import LLMError, RAGException, RetrievalError
from src.llm import generate_answer, rerank_chunks
from src.logger import get_logger
from src.models import RAGResponse, RetrievedChunk
from src.retriever import retrieve
from src.config import settings

logger = get_logger(__name__)

_MAX_CONTEXT_CHARS = 12_000

# Vendor prefixes and noise labels to strip before retrieval
_NOISE_PATTERNS = [
    r'^(Eyeota|Nielsen|Oracle|Experian|Lotame|LiveRamp)\s*-\s*',
    r'\b(Precision Audience|using a verified seed audience)\b',
    r'\b(non-US|TAFE)\b',
]

_SIGNAL_LABELS = [
    'Intent', 'Interest', 'Owner', 'Events', 'Demo',
    'APAC', 'Country', 'Site', 'Behavior', 'Purchase',
]


def _clean_for_retrieval(segment_name: str) -> str:
    """
    Strip vendor noise so FAISS embeds the clean semantic concept.

    "Eyeota - Demo - Precision Audience - Age - 29-35" → "Age 29-35"
    "Eyeota - B2B - Employment - Department - Database" → "B2B Employment Department Database"
    """
    text = segment_name.strip()
    for pattern in _NOISE_PATTERNS:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE).strip()
    tokens = [t.strip() for t in text.split(' - ') if t.strip()]
    tokens = [t for t in tokens if t not in _SIGNAL_LABELS]
    cleaned = ' '.join(tokens).strip() or segment_name.strip()

    # Guard: single short token is ambiguous — re-anchor with context
    if len(cleaned.split()) == 1 and len(cleaned) <= 14:
        raw_tokens = [t.strip() for t in text.split(' - ') if t.strip()]
        context_tokens = [t for t in raw_tokens if t not in _SIGNAL_LABELS and t != cleaned]
        if context_tokens:
            cleaned = context_tokens[-1] + ' ' + cleaned

    return cleaned


def _build_context(chunks: list[RetrievedChunk]) -> str:
    parts: list[str] = []
    total = 0
    for chunk in chunks:
        if total + len(chunk.document) > _MAX_CONTEXT_CHARS:
            break
        parts.append(chunk.document)
        total += len(chunk.document)
    return "\n\n---\n\n".join(parts)


def ask(
    query: str,
    segment_name: str = "",
    top_k: int | None = None,
) -> RAGResponse:
    """
    Full 3-stage RAG pipeline.

    Stage 1 — FAISS single query   → exactly 20 candidates
    Stage 2 — Gemini Flash Lite    → best 5 candidates
    Stage 3 — Gemini Flash         → 1 taxonomy path

    Args:
        query:        Segment description.
        segment_name: Segment label/title.
        top_k:        Override retrieval count (default 20).

    Returns:
        RAGResponse with taxonomy path answer and source chunks.
    """
    query = query.strip()
    if not query:
        raise ValueError("Query must not be empty.")

    seg_name = (segment_name or query).strip()
    k = top_k or settings.retrieval_top_k  # default 20

    t0 = time.perf_counter()
    logger.info("rag.ask_start", segment_name=seg_name[:120], query=query[:120])

    # ── Stage 1: Single FAISS query → exactly 20 ──────────────────────────────
    clean_query = _clean_for_retrieval(seg_name)
    chunks = retrieve(clean_query, k=k)

    if not chunks:
        logger.warning("rag.no_chunks", segment_name=seg_name)

    logger.info("rag.stage1_done", segment_name=seg_name[:80], num_chunks=len(chunks))

    # ── Stage 2: Gemini Flash Lite reranker → best 5 ──────────────────────────
    reranked = rerank_chunks(
        chunks=chunks,
        segment_name=seg_name,
        description=query,
        top_n=settings.reranker_top_n,  # default 5
    )

    logger.info("rag.stage2_done", segment_name=seg_name[:80], reranked_count=len(reranked))

    # ── Stage 3: Gemini Flash final classifier → 1 answer ─────────────────────
    context = _build_context(reranked)

    answer = generate_answer(
        query=query,
        context=context,
        segment_name=seg_name,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    logger.info(
        "rag.ask_done",
        segment_name=seg_name[:80],
        answer=answer,
        stage1_chunks=len(chunks),
        stage2_chunks=len(reranked),
        elapsed_s=elapsed,
    )

    return RAGResponse(
        query=query,
        answer=answer,
        sources=reranked,
        num_sources_used=len(reranked),
    )