"""
Domain-specific exceptions for the Taxonomy RAG pipeline.
Catching broad Exception everywhere is an anti-pattern — callers should know
exactly what can go wrong.
"""


class RAGException(Exception):
    """Base class for all RAG pipeline errors."""


class VectorstoreNotFoundError(RAGException):
    """Raised when the FAISS index or pickle files are missing."""


class IngestError(RAGException):
    """Raised when CSV parsing or document creation fails."""


class EmbeddingError(RAGException):
    """Raised when the embedding model fails to encode text."""


class LLMError(RAGException):
    """Raised when the Gemini API call fails or returns an unexpected response."""


class RetrievalError(RAGException):
    """Raised when FAISS search fails."""