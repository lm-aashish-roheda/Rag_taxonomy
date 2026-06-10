"""
Taxonomy RAG — public API surface.

    from src import ask, RAGResponse
"""

from src.rag import ask
from src.models import RAGResponse, RetrievedChunk, DocumentMetadata
from src.exceptions import (
    RAGException,
    VectorstoreNotFoundError,
    IngestError,
    EmbeddingError,
    LLMError,
    RetrievalError,
)

__all__ = [
    "ask",
    "RAGResponse",
    "RetrievedChunk",
    "DocumentMetadata",
    "RAGException",
    "VectorstoreNotFoundError",
    "IngestError",
    "EmbeddingError",
    "LLMError",
    "RetrievalError",
]