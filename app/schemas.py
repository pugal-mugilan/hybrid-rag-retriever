# app/schemas.py
"""
Pydantic schemas for the hybrid-rag-retriever HTTP API.

These define the tool contract that septa (and any other agent) will
depend on. Changing these fields is a breaking API change.
"""

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """Incoming search request from an agent client."""

    query: str = Field(
        ...,
        description="Natural language search query.",
        min_length=1,
    )
    top_k: int = Field(
        5,
        description="Number of results to return. Defaults to 5.",
        ge=1,
        le=50,
    )


class SearchResult(BaseModel):
    """A single retrieved chunk."""

    chunk_id: str = Field(
        ...,
        description="Unique identifier for this chunk in the corpus.",
    )
    text: str = Field(
        ...,
        description="The full text content of the chunk.",
    )
    score: float = Field(
        ...,
        description=(
            "Relevance score after hybrid fusion and reranking. "
            "Higher = more relevant. Scale is not calibrated across queries."
        ),
    )


class SearchResponse(BaseModel):
    """Response envelope for /search."""

    results: list[SearchResult] = Field(
        ...,
        description="Retrieved chunks, ordered most-relevant first.",
    )
    query: str = Field(
        ...,
        description="Echo of the original query, for logging/debugging.",
    )