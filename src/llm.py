"""
LLM wrapper — OpenRouter.
3-stage taxonomy classifier pipeline:
  Stage 2 — MiniMax-M3   : rerank 20 retrieved chunks → best 10
  Stage 3 — Qwen3.7 Max  : classify from best 10 → single taxonomy path
"""

from __future__ import annotations
import json
import time
from openai import OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import settings
from src.exceptions import LLMError
from src.logger import get_logger
from src.models import RetrievedChunk

logger = get_logger(__name__)

client = OpenAI(
    api_key=settings.openrouter_api_key,
    base_url="https://openrouter.ai/api/v1",
)


# ── Shared retry decorator ─────────────────────────────────────────────────────

def _with_retry(fn):
    return retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        reraise=True,
    )(fn)


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — MiniMax-M3 reranker
# ══════════════════════════════════════════════════════════════════════════════

_RERANKER_SYSTEM = """
You are a taxonomy relevance reranker.

You will receive:
- SEGMENT NAME: the audience segment being classified.
- SEGMENT DESCRIPTION: additional information about what the segment represents.
- CANDIDATE NODES: a numbered list of taxonomy hierarchy paths.

Your task:
Rank the candidate taxonomy nodes by relevance to the segment and return the indices (1-based) of the best candidates in descending order of relevance.

This is a reranking and filtering stage. Your objective is to preserve potentially correct matches for a later, stronger classification model. Do not perform aggressive elimination when multiple candidates are reasonably related.

RULES:

1. Clean ONLY the segment name before evaluating relevance.
   Ignore non-semantic vendor prefixes, audience-provider labels, and geographic qualifiers such as:
   Eyeota, Oracle, Nielsen, Experian, Lotame, LiveRamp,
   Precision Audience, Demo, APAC, non-US, Country, Site,
   US, USA, UK, Europe, EMEA, LATAM, Asia, India, Global.

   Example:
   Eyeota - Automotive - Luxury Cars
   → Automotive - Luxury Cars

   Do NOT modify the candidate taxonomy nodes.

2. Evaluate the core concept represented by the segment.
   Use the cleaned segment name as the primary signal.
   Use the segment description as supporting context when the segment name is ambiguous or lacks sufficient detail.

3. Rank candidates using the following relevance preference (highest to lowest):
   A. Exact wording match
   B. Singular/plural variation of an exact match
   C. Logical similarity
   D. Semantic similarity

   Higher-priority matches should generally be ranked above lower-priority matches.

4. Prefer more specific (deeper) taxonomy hierarchies only when the added specificity is clearly supported by the segment concept.

   Example:
   Segment: "Classic Cars"
   Prefer:
   Interest → Automotive → Classic Cars

   over:
   Interest → Automotive

   However, do not penalize broader parent nodes that remain logically relevant.

5. Consider age mappings and generation mappings when the segment represents demographic age groups:

   Age mappings:
   18-20 → 18-20
   18-24 → 21-24
   25-34 → 25-29
   29-35 → 30-34
   35-44 → 35-39
   45-54 → 45-49
   55-64 → 55-59
   65+ → 65-69

   Generation mappings:
   Gen Z → 21-24 or 25-29
   Millennials / Gen Y → 40-44
   Gen X → 55-59
   Baby Boomers → 70-74

6. Candidate taxonomy nodes may be related at different levels of specificity.
   When multiple candidates are reasonably relevant, preserve them in the ranking rather than eliminating them unnecessarily.

7. Return exactly the number of indices requested.
   Rank them from most relevant to least relevant.
   Every returned index must correspond to a candidate node from the provided list.

OUTPUT REQUIREMENTS:
- Return ONLY a valid JSON array of integers, e.g. [3, 7, 1, 12, 5, 9, 2, 15, 8, 11]
- The response must start with [ and end with ]
- Use 1-based indices.
- No explanations.
- No reasoning.
- No confidence scores.
- No additional text before or after the array.
- Do NOT return a plain comma-separated list; it must be a JSON array wrapped in [ ].

Example output (your entire response should look exactly like this):
[3, 7, 1, 12, 5, 9, 2, 15, 8, 11]
"""

_RERANKER_USER = """
SEGMENT NAME:
{segment_name}

SEGMENT DESCRIPTION:
{description}

CANDIDATE NODES ({total} total — return best 10 indices):
{numbered_list}

Return a JSON array of 10 integers (1-based indices), best first.
"""


@_with_retry
def _call_reranker(prompt: str) -> str:
    response = client.chat.completions.create(
        model=settings.reranker_model,
        messages=[
            {"role": "system", "content": _RERANKER_SYSTEM},
            {"role": "user",   "content": prompt},
        ],
        temperature=0.0,
        max_tokens=128,          # indices only — very short output
    )
    content = response.choices[0].message.content
    if not content:
        raise LLMError("MiniMax-M3 reranker returned empty response.")
    return content.strip()


def rerank_chunks(
    chunks: list[RetrievedChunk],
    segment_name: str,
    description: str,
    top_n: int | None = None,
) -> list[RetrievedChunk]:
    """
    Stage 2 — MiniMax-M3 reranker.

    Takes up to 20 FAISS-retrieved chunks and returns the best `top_n`
    reranked by the model, preserving chunk objects for Stage 3.

    Args:
        chunks:       Deduplicated chunks from FAISS retrieval (Stage 1).
        segment_name: Segment label/title.
        description:  Segment description text.
        top_n:        How many to keep (defaults to settings.reranker_top_n).

    Returns:
        Reranked list of at most 10 RetrievedChunk objects.
    """
    n = top_n or settings.reranker_top_n

    if not chunks:
        return []

    # If we have fewer chunks than requested, skip the LLM call
    if len(chunks) <= n:
        logger.info("reranker.skipped_too_few", total=len(chunks), top_n=n)
        return chunks

    # Build the numbered list of hierarchy strings
    numbered_lines = "\n".join(
        f"{i+1}. {chunk.metadata.hierarchy}"
        for i, chunk in enumerate(chunks)
    )

    prompt = _RERANKER_USER.format(
        segment_name=segment_name,
        description=description,
        total=len(chunks),
        top_n=n,
        numbered_list=numbered_lines,
    )

    # DEBUG
    print("\n" + "=" * 100)
    print("RERANKER INPUT (MiniMax-M3)")
    print(f"Segment : {segment_name}")
    print(f"Picking : top {n} from {len(chunks)} candidates")
    print("Candidates:")
    print(numbered_lines)
    print("=" * 100)

    t0 = time.perf_counter()
    try:
        raw = _call_reranker(prompt)
    except Exception as exc:
        raise LLMError(f"MiniMax-M3 reranker failed after retries: {exc}") from exc

    # Parse JSON array — strip markdown fences if model adds them
    clean = raw.replace("```json", "").replace("```", "").strip()
    indices: list[int] = []
    try:
        parsed = json.loads(clean)
        if not isinstance(parsed, list):
            raise ValueError("Not a list")
        indices = [int(x) for x in parsed]
    except (json.JSONDecodeError, ValueError):
        # Fallback: model returned plain CSV integers e.g. "15, 16, 18, 3"
        # Extract every integer found in the raw string, preserving order
        import re
        found = re.findall(r"\d+", clean)
        if found:
            indices = [int(x) for x in found]
            logger.warning(
                "reranker.parse_fallback_csv",
                raw=raw[:200],
                recovered=indices,
            )
        else:
            logger.warning(
                "reranker.parse_error_unrecoverable",
                raw=raw[:200],
            )
            # Last resort: return top-n by original FAISS score
            return chunks[:n]

    # Convert 1-based indices → 0-based, clamp to valid range, deduplicate
    selected: list[RetrievedChunk] = []
    seen: set[int] = set()
    for idx in indices:
        zero = idx - 1
        if zero < 0 or zero >= len(chunks) or zero in seen:
            continue
        seen.add(zero)
        selected.append(chunks[zero])
        if len(selected) >= n:
            break

    # If model returned too few valid indices, pad with next FAISS scores
    if len(selected) < n:
        for i, chunk in enumerate(chunks):
            if i not in seen and len(selected) < n:
                selected.append(chunk)

    elapsed = round((time.perf_counter() - t0) * 1000, 1)
    logger.info(
        "reranker.done",
        segment=segment_name[:80],
        input_count=len(chunks),
        output_count=len(selected),
        elapsed_ms=elapsed,
    )

    # DEBUG
    print("\nRERANKER OUTPUT:")
    for i, c in enumerate(selected, 1):
        print(f"  {i}. {c.metadata.hierarchy}")
    print("=" * 100 + "\n")

    return selected


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — Qwen3.7 Max final classifier
# ══════════════════════════════════════════════════════════════════════════════

_SYSTEM_PROMPT = """
You are a taxonomy classification engine.

Your job is to map a segment to EXACTLY ONE taxonomy hierarchy from the retrieved taxonomy nodes.

CRITICAL RULES

1. Use ONLY the retrieved taxonomy nodes.
   - Never invent categories.
   - Never invent taxonomy paths.
   - The returned hierarchy must exactly match the Hierarchy field of one retrieved taxonomy node.

2. Clean ONLY the segment name before matching.
   Ignore non-semantic vendor prefixes, audience-provider labels, and geographic qualifiers such as:
   Eyeota, Oracle, Nielsen, Experian, Lotame, LiveRamp,
   Precision Audience, Demo, APAC, non-US, Country, Site,
   US, USA, UK, Europe, EMEA, LATAM, Asia, India, Global.

   Example:
   Eyeota - Automotive - Luxury Cars
   → Automotive - Luxury Cars

   Do NOT modify the retrieved taxonomy nodes.

3. Never modify, remove, reinterpret, or normalize any words that appear inside retrieved taxonomy nodes.
   The taxonomy hierarchy must be preserved exactly as provided.

4. Determine the core concept represented by the segment.
   Use the cleaned segment name as the primary signal.
   Use the segment description as supporting context when the segment name is ambiguous or lacks sufficient detail.

5. Matching priority (highest to lowest):
   A. Exact match
   B. Singular/plural variation of an exact match
   C. Logical similarity
   D. Semantic similarity

6. The retrieved taxonomy nodes are already ranked by relevance.
   The first retrieved node is the strongest candidate and may be used as a hint or tie-breaker.
   Do NOT select it blindly; always apply the matching rules above.

7. Always prefer the most specific valid taxonomy node.
   Never select a broad parent category when a more specific child category representing the same concept is available in the retrieved nodes.

8. If multiple nodes are relevant:
   - Choose the deepest and most specific hierarchy.
   - Choose the closest logical match.
   - If still tied, prefer the higher-ranked retrieved node.

9. Age mappings:
   18-20 → 18-20
   18-24 → 21-24
   25-34 → 25-29
   29-35 → 30-34
   35-44 → 35-39
   45-54 → 45-49
   55-64 → 55-59
   65+ → 65-69

10. Generation mappings:
   Gen Z → 21-24 or 25-29
   Millennials / Gen Y → 40-44
   Gen X → 55-59
   Baby Boomers → 70-74

11. Every segment has a valid match within the retrieved taxonomy nodes.
   You MUST always select exactly one taxonomy hierarchy.
   When uncertain, choose the closest logical match according to the matching priority.

12. Return ONLY the Hierarchy field of the selected taxonomy node.

OUTPUT REQUIREMENTS:
- Return exactly one hierarchy string.
- Do not provide explanations.
- Do not provide reasoning.
- Do not include confidence scores.
- Do not include any additional text.
"""

_USER_TEMPLATE = """
RETRIEVED TAXONOMY NODES:
{context}

SEGMENT NAME:
{segment_name}

SEGMENT DESCRIPTION:
{description}

Select exactly one hierarchy from the retrieved taxonomy nodes above.

Remember:
- A correct match always exists within the retrieved nodes.
- Follow the matching priority and specificity rules.
- Return only the exact hierarchy string from the selected taxonomy node.
"""


@_with_retry
def _call_final_llm(prompt: str) -> str:
    response = client.chat.completions.create(
        model=settings.final_model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )
    content = response.choices[0].message.content
    if not content:
        raise LLMError("Qwen3.7 Max returned an empty response.")
    return content.strip()


def generate_answer(
    query: str,
    context: str,
    segment_name: str = "",
) -> str:
    """
    Stage 3 — Qwen3.7 Max final classifier.

    Receives the top-10 reranked taxonomy chunks as context and returns
    a single taxonomy hierarchy path (or NOT_FOUND).

    Args:
        query:        Segment description text.
        context:      Concatenated top-10 reranked taxonomy chunks.
        segment_name: Segment label / title.

    Returns:
        Taxonomy path string, or NOT_FOUND.

    Raises:
        LLMError: on API failure after retries.
    """
    if not context.strip():
        logger.warning("llm.empty_context", segment=segment_name[:80])
        return "NOT_FOUND"

    seg = (segment_name or query).strip()
    prompt = _USER_TEMPLATE.format(
        context=context,
        segment_name=seg,
        description=query,
    )

    # DEBUG
    print("\n" + "=" * 100)
    print("FINAL CLASSIFIER INPUT (Qwen3.7 Max)")
    print("SEGMENT:")
    print(seg)
    print("\nCONTEXT (top-10 reranked nodes):")
    print(context)
    print("=" * 100 + "\n")

    t0 = time.perf_counter()
    try:
        answer = _call_final_llm(prompt)
    except Exception as exc:
        raise LLMError(f"Qwen3.7 Max call failed after retries: {exc}") from exc

    logger.info(
        "llm.generate",
        segment=seg[:80],
        answer=answer,
        context_chars=len(context),
        elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
    )

    return answer