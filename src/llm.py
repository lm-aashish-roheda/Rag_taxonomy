"""
LLM wrapper — OpenRouter.
Professional RAG-based taxonomy classifier.
"""

from __future__ import annotations
import time
import json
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

logger = get_logger(__name__)

client = OpenAI(
    api_key=settings.openrouter_api_key,
    base_url="https://openrouter.ai/api/v1",
)

_SYSTEM_PROMPT = """
You are a taxonomy classification engine.

Your job is to map a segment to EXACTLY ONE taxonomy hierarchy from the retrieved taxonomy nodes.

CRITICAL RULES

1. Use ONLY the retrieved taxonomy nodes.
   Never invent categories.
   Never invent taxonomy paths.

2. Clean ONLY the segment name.
   Ignore vendor prefixes and audience-provider labels such as:
   Eyeota, Oracle, Nielsen, Experian, Lotame, LiveRamp,
   Precision Audience, Demo, APAC, non-US, Country, Site.

3. NEVER modify, remove, reinterpret, or normalize words that appear inside retrieved taxonomy nodes.

4. Determine the core concept represented by the segment.

5. Matching priority (highest to lowest):
   A. Exact match
   B. Singular/plural match
   C. Direct keyword containment
   D. Brand/product mapping
   E. Semantic similarity

6. If the segment term appears directly within a retrieved taxonomy node,
   ALWAYS prefer that node over broader semantic matches.

   Examples:
   Database -> Databases
   Table -> Tables
   Laptop -> Laptops
   SUV -> SUVs

7. Prefer the most specific valid taxonomy node.

8. If multiple nodes are relevant:
   - choose the closest semantic match
   - choose the deepest / most specific hierarchy

9. Age mappings:
   18-20 -> 18-20
   18-24 -> 21-24
   25-34 -> 25-29
   29-35 -> 30-34
   35-44 -> 35-39
   45-54 -> 45-49
   55-64 -> 55-59
   65+ -> 65-69

10. Generations:
   Gen Z -> 21-24 or 25-29
   Millennials / Gen Y -> 40-44
   Gen X -> 55-59
   Baby Boomers -> 70-74

11. Return ONLY the Hierarchy field of the selected taxonomy node.

Return NOT_FOUND only if none of the retrieved nodes are reasonably related.

Output:
Hierarchy only
or
NOT_FOUND

No explanations.
No reasoning.
No extra text.
"""
_USER_TEMPLATE = """
RETRIEVED TAXONOMY NODES:
{context}

SEGMENT NAME:
{segment_name}

SEGMENT DESCRIPTION:
{description}

Select the single best taxonomy hierarchy.
Return only the hierarchy.
"""


@retry(
    retry=retry_if_exception_type(Exception),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _call_llm(prompt: str) -> str:
    response = client.chat.completions.create(
        model=settings.openrouter_model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )
    content = response.choices[0].message.content
    if not content:
        raise LLMError("OpenRouter returned an empty response.")
    return content.strip()


def generate_answer(
    query: str,
    context: str,
    segment_name: str = "",
) -> str:
    """
    Classify one segment into a taxonomy path.

    Args:
        query:        Segment description text.
        context:      Concatenated retrieved taxonomy chunks.
        segment_name: Segment label / title.

    Returns:
        Taxonomy path string from the retrieved context, or NOT_FOUND.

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

    t0 = time.perf_counter()

    # DEBUG: inspect retrieval
    print("\n" + "=" * 100)
    print("SEGMENT:")
    print(seg)

    print("\nRETRIEVED CONTEXT:")
    print(context)

    print("=" * 100 + "\n")

    try:
        answer = _call_llm(prompt)
    except Exception as exc:
        raise LLMError(f"LLM call failed after retries: {exc}") from exc

    logger.info(
        "llm.generate",
        segment=seg[:80],
        answer=answer,
        context_chars=len(context),
        elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
    )

    return answer