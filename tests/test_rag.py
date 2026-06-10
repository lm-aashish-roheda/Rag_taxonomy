"""
Unit + integration tests for the Taxonomy RAG pipeline.

Run:
    pytest tests/ -v
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.exceptions import IngestError, LLMError, RetrievalError
from src.models import DocumentMetadata, RAGResponse, RetrievedChunk


# ── Fixtures ───────────────────────────────────────────────────────────────────

SAMPLE_CSV_DATA = {
    "Tier 1": ["Animals", "Animals"],
    "Tier 2": ["Mammals", "Birds"],
    "Tier 3": ["Dogs", "Parrots"],
    "Tier 4": [None, None],
    "Tier 5": [None, None],
    "Tier 6": [None, None],
    "Condensed Name (1st, 2nd, Last Tier)": ["Animals > Mammals > Dogs", "Animals > Birds > Parrots"],
    "Unique ID": ["001", "002"],
    "Parent ID": [None, None],
    "*Extension Notes": ["Domestic dogs", "Tropical parrots"],
}


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    df = pd.DataFrame(SAMPLE_CSV_DATA)
    path = tmp_path / "table1.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        document="Category Name: Animals > Mammals > Dogs\nHierarchy: Animals -> Mammals -> Dogs",
        metadata=DocumentMetadata(
            unique_id="001",
            parent_id=None,
            category="Animals > Mammals > Dogs",
            hierarchy="Animals -> Mammals -> Dogs",
        ),
        score=0.95,
    )


# ── Ingest tests ───────────────────────────────────────────────────────────────

class TestIngest:
    def test_happy_path(self, sample_csv: Path) -> None:
        from src.ingest import load_and_ingest

        data = load_and_ingest(sample_csv)

        assert len(data.documents) == 2
        assert len(data.metadata) == 2
        assert "Dogs" in data.documents[0]
        assert data.metadata[0].unique_id == "001"

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        from src.ingest import load_and_ingest

        with pytest.raises(IngestError, match="CSV not found"):
            load_and_ingest(tmp_path / "nonexistent.csv")

    def test_missing_columns_raises(self, tmp_path: Path) -> None:
        from src.ingest import load_and_ingest

        bad_csv = tmp_path / "bad.csv"
        pd.DataFrame({"col1": [1]}).to_csv(bad_csv, index=False)

        with pytest.raises(IngestError, match="missing required columns"):
            load_and_ingest(bad_csv)

    def test_whitespace_stripped(self, sample_csv: Path) -> None:
        from src.ingest import load_and_ingest

        data = load_and_ingest(sample_csv)

        for doc in data.documents:
            assert not doc.startswith(" ")
            assert not doc.endswith(" ")


# ── Model tests ────────────────────────────────────────────────────────────────

class TestModels:
    def test_retrieved_chunk_valid(self, sample_chunk: RetrievedChunk) -> None:
        assert sample_chunk.score == pytest.approx(0.95)
        assert sample_chunk.metadata.unique_id == "001"

    def test_rag_response_valid(self, sample_chunk: RetrievedChunk) -> None:
        resp = RAGResponse(
            query="What are dogs?",
            answer="Dogs are mammals.",
            sources=[sample_chunk],
            num_sources_used=1,
        )
        assert resp.num_sources_used == 1


# ── RAG orchestrator tests ─────────────────────────────────────────────────────

class TestRAG:
    def test_ask_returns_response(self, sample_chunk: RetrievedChunk) -> None:
        with (
            patch("src.rag.retrieve", return_value=[sample_chunk]),
            patch("src.rag.generate_answer", return_value="Dogs are canines."),
        ):
            from src.rag import ask

            resp = ask("Tell me about dogs")

        assert isinstance(resp, RAGResponse)
        assert resp.answer == "Dogs are canines."
        assert resp.num_sources_used == 1

    def test_blank_query_raises(self) -> None:
        from src.rag import ask

        with pytest.raises(ValueError, match="must not be empty"):
            ask("   ")

    def test_deduplication(self, sample_chunk: RetrievedChunk) -> None:
        """Same unique_id appearing twice should collapse to one result."""
        from src.rag import _deduplicate

        duplicated = [sample_chunk, sample_chunk]
        result = _deduplicate(duplicated)

        assert len(result) == 1

    def test_no_context_returns_graceful_message(self) -> None:
        with (
            patch("src.rag.retrieve", return_value=[]),
            patch("src.rag.generate_answer", return_value="No relevant categories found."),
        ):
            from src.rag import ask

            resp = ask("xyzzy gibberish query")

        assert "No relevant" in resp.answer or resp.num_sources_used == 0


# ── LLM tests ─────────────────────────────────────────────────────────────────

class TestLLM:
    def test_empty_context_returns_fallback(self) -> None:
        from src.llm import generate_answer

        result = generate_answer("What is X?", context="")

        assert "could not find" in result.lower()

    def test_llm_error_on_api_failure(self) -> None:
        with patch("src.llm._call_gemini", side_effect=Exception("API down")):
            from src.llm import generate_answer

            with pytest.raises(LLMError, match="LLM call failed"):
                generate_answer("query", context="some context")