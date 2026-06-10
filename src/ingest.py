"""
Ingestion: reads the taxonomy CSV and produces (documents, metadata) pairs.

Changes vs original:
- Validates CSV schema on load instead of silently producing empty fields.
- Strips/normalises whitespace to avoid embedding noise.
- Returns typed lists so callers don't need to inspect raw dicts.
- Raises IngestError on failure — no bare exceptions.
"""

from __future__ import annotations

import pandas as pd
from pathlib import Path
from typing import NamedTuple

from src.config import settings
from src.exceptions import IngestError
from src.logger import get_logger
from src.models import DocumentMetadata

logger = get_logger(__name__)

REQUIRED_COLUMNS = {
    "Tier 1", "Tier 2", "Tier 3", "Tier 4", "Tier 5", "Tier 6",
    "Condensed Name (1st, 2nd, Last Tier)",
    "Unique ID", "Parent ID", "*Extension Notes",
}

TIER_COLS = ["Tier 1", "Tier 2", "Tier 3", "Tier 4", "Tier 5", "Tier 6"]


class IngestedData(NamedTuple):
    documents: list[str]
    metadata: list[DocumentMetadata]


def _build_document(row: pd.Series) -> tuple[str, DocumentMetadata]:
    """Convert one CSV row into a (document_text, metadata) pair."""

    tiers = [
        str(row[col]).strip()
        for col in TIER_COLS
        if pd.notna(row[col]) and str(row[col]).strip()
    ]
    hierarchy = " -> ".join(tiers)

    notes = (
        str(row["*Extension Notes"]).strip()
        if pd.notna(row["*Extension Notes"])
        else ""
    )

    category = str(row["Condensed Name (1st, 2nd, Last Tier)"]).strip()
    unique_id = str(row["Unique ID"]).strip()
    parent_id = (
        str(row["Parent ID"]).strip()
        if pd.notna(row["Parent ID"])
        else None
    )

    # Richer document text → better semantic embeddings
    text = (
        f"Category Name: {category}\n"
        f"Hierarchy: {hierarchy}\n"
        f"Unique ID: {unique_id}\n"
        f"Notes: {notes}"
    ).strip()

    meta = DocumentMetadata(
        unique_id=unique_id,
        parent_id=parent_id,
        category=category,
        hierarchy=hierarchy,
    )

    return text, meta


def load_and_ingest(csv_path: Path | None = None) -> IngestedData:
    """
    Load the taxonomy CSV and return ready-to-embed documents + metadata.

    Args:
        csv_path: Override the default path from settings (useful in tests).

    Returns:
        IngestedData(documents, metadata)

    Raises:
        IngestError: if the file is missing, unreadable, or has schema issues.
    """
    path = csv_path or settings.data_path

    logger.info("ingest.start", path=str(path))

    if not path.exists():
        raise IngestError(f"CSV not found: {path}")

    try:
        df = pd.read_csv(path, dtype=str)
    except Exception as exc:
        raise IngestError(f"Failed to read CSV: {exc}") from exc

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise IngestError(f"CSV is missing required columns: {missing}")

    documents: list[str] = []
    metadata: list[DocumentMetadata] = []
    errors = 0

    for idx, row in df.iterrows():
        try:
            text, meta = _build_document(row)
            documents.append(text)
            metadata.append(meta)
        except Exception as exc:
            logger.warning("ingest.row_error", row_index=idx, error=str(exc))
            errors += 1

    if not documents:
        raise IngestError("No documents were produced from the CSV.")

    logger.info(
        "ingest.complete",
        total_rows=len(df),
        documents_created=len(documents),
        errors=errors,
    )

    return IngestedData(documents=documents, metadata=metadata)