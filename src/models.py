"""
Typed data contracts for the pipeline.
Pydantic models catch bad data early and make IDE autocomplete useful.
"""

from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    unique_id: str
    parent_id: Optional[str] = None
    category: str
    hierarchy: str


class RetrievedChunk(BaseModel):
    document: str
    metadata: DocumentMetadata
    score: float = Field(..., description="L2 distance — lower is better")


class RAGResponse(BaseModel):
    query: str
    answer: str
    sources: list[RetrievedChunk]
    num_sources_used: int