"""
RAG orchestrator — production taxonomy classifier.

Key fix: vendor noise is stripped BEFORE retrieval so FAISS embeds
clean semantic concepts instead of noisy vendor strings.
Also adds a decomposed sub-query for age/number spans so the age
range parent node is always retrieved.
"""

from __future__ import annotations

import re
import time

from src.exceptions import LLMError, RAGException, RetrievalError
from src.llm import generate_answer
from src.logger import get_logger
from src.models import RAGResponse, RetrievedChunk
from src.retriever import retrieve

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
    Strip vendor noise from segment name so FAISS embeds the
    clean semantic concept rather than vendor-prefixed strings.

    "Eyeota - Demo - Precision Audience - Age - 29-35"
    → "Age 29-35"

    "Eyeota - CPG and FMCG - Interest - Beverage - Coffee"
    → "CPG and FMCG Beverage Coffee"
    """
    text = segment_name.strip()

    # Strip vendor prefix
    for pattern in _NOISE_PATTERNS:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE).strip()

    # Split on " - " and remove pure signal labels, rejoin meaningful tokens
    tokens = [t.strip() for t in text.split(' - ') if t.strip()]
    tokens = [t for t in tokens if t not in _SIGNAL_LABELS]

    return ' '.join(tokens).strip() or segment_name.strip()


def _age_query(segment_name: str) -> str | None:
    """
    If the segment contains an age range, return a plain-language
    query that retrieves the age range parent node reliably.

    "Age - 29-35" → "Demographic Age Range 25-29 30-34 35-39"
    "Age - 18+"   → "Demographic Age Range adults"
    """
    match = re.search(r'Age\s*[-–]\s*([\d\+\-]+)', segment_name, re.IGNORECASE)
    if not match:
        return None
    age_str = match.group(1).strip()
    return f"Demographic Age Range {age_str} years old audience"


def _generation_query(segment_name: str) -> str | None:
    """
    If the segment contains a generation label, return a query
    that retrieves the age range nodes.
    """
    gen_keywords = ['Gen Z', 'Gen Y', 'Gen X', 'Millennial', 'Baby Boomer',
                    'Post Millennial', 'Generation Z', 'Generation Y', 'Generation X']
    for kw in gen_keywords:
        if kw.lower() in segment_name.lower():
            return "Demographic Age Range years old audience"
    return None


def _deduplicate(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    seen: set[str] = set()
    unique: list[RetrievedChunk] = []
    for chunk in sorted(chunks, key=lambda c: c.score, reverse=True):
        uid = chunk.metadata.unique_id
        if uid not in seen:
            seen.add(uid)
            unique.append(chunk)
    return unique


def _build_context(chunks: list[RetrievedChunk]) -> str:
    parts: list[str] = []
    total = 0
    for chunk in chunks:
        if total + len(chunk.document) > _MAX_CONTEXT_CHARS:
            break
        parts.append(chunk.document)
        total += len(chunk.document)
    return "\n\n---\n\n".join(parts)


def _multi_retrieve(
    segment_name: str,
    description: str,
    top_k: int,
) -> list[RetrievedChunk]:
    """
    Run multiple targeted FAISS searches and merge results.

    Queries fired (deduplicated):
      1. Cleaned segment name  — vendor noise stripped, core concept only
      2. Description           — user-written description of the audience
      3. Age sub-query         — only if segment contains an age range
      4. Generation sub-query  — only if segment contains a generation label
    """
    all_chunks: list[RetrievedChunk] = []
    seen_queries: set[str] = set()

    def _run(q: str) -> None:
        q = q.strip()
        if not q or q in seen_queries:
            return
        seen_queries.add(q)
        results = retrieve(q, k=top_k)
        all_chunks.extend(results)

    # Query 1 — cleaned segment name (most important)
    _run(_clean_for_retrieval(segment_name))

    # Query 2 — description (human-written, usually clean)
    if description.strip() and description.strip().lower() != segment_name.strip().lower():
        _run(description.strip())

    # Query 3 — age decomposition if applicable
    age_q = _age_query(segment_name)
    if age_q:
        _run(age_q)

    # Query 4 — generation decomposition if applicable
    gen_q = _generation_query(segment_name)
    if gen_q:
        _run(gen_q)

    return _deduplicate(all_chunks)


def ask(
    query: str,
    segment_name: str = "",
    top_k: int | None = None,
) -> RAGResponse:
    """
    Full RAG pipeline: clean → multi-retrieve → deduplicate → generate.

    Args:
        query:        Segment description.
        segment_name: Segment label/title.
        top_k:        Override retrieval count per query.

    Returns:
        RAGResponse with taxonomy path answer and source chunks.
    """
    query = query.strip()
    if not query:
        raise ValueError("Query must not be empty.")

    seg_name = (segment_name or query).strip()
    k = top_k or 20

    t0 = time.perf_counter()
    logger.info("rag.ask_start", segment_name=seg_name[:120], query=query[:120])

    chunks = _multi_retrieve(
        segment_name=seg_name,
        description=query,
        top_k=k,
    )

    if not chunks:
        logger.warning("rag.no_chunks", segment_name=seg_name)

    context = _build_context(chunks)

    logger.debug(
        "rag.context_preview",
        segment_name=seg_name[:80],
        num_chunks=len(chunks),
        context_preview=context[:500],
    )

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
        num_chunks=len(chunks),
        elapsed_s=elapsed,
    )

    return RAGResponse(
        query=query,
        answer=answer,
        sources=chunks,
        num_sources_used=len(chunks),
    )