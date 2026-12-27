# app/main.py
"""
FastAPI service wrapping the HybridRetriever.

Loads BM25 + Qdrant + reranker once at startup, then serves search
requests over HTTP. Called by septa (and any other agent client).

Run:
    uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.schemas import SearchRequest, SearchResponse, SearchResult
from src.hybrid_retriver import HybridRetriever


# Shared state populated at startup, read by every endpoint.
# Using a dict (instead of a bare global) makes the intent obvious
# and avoids the `global` keyword inside lifespan.
retriever_state: dict = {"retriever": None}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs at startup (before yield) and shutdown (after yield).

    Startup:
        - Load chunks from disk (data/chunks.jsonl)
        - Build BM25 index in memory (~seconds)
        - Connect to Qdrant (does NOT re-index — vectors already persisted
          from `python -m src.index` run)
        - Assemble HybridRetriever with reranker enabled

    Shutdown: nothing to clean up.
    """
    from src.corpus_loader import load_chunks
    from src.bm25_retriever import BM25Retriever
    from src.dense_retrival import DenseRetriever

    print("Loading chunks from disk...")
    chunks = load_chunks()
    print(f"  {len(chunks)} chunks loaded")

    print("Building BM25 index...")
    bm25 = BM25Retriever()
    bm25.index(chunks)
    print("  BM25 ready")

    print("Connecting to Qdrant (using persisted vectors)...")
    dense = DenseRetriever()
    dense.chunks = chunks  # for consistency; query() reads from Qdrant payloads
    print("  Dense retriever ready")

    print("Assembling HybridRetriever (with reranker)...")
    retriever = HybridRetriever(use_reranker=True)
    retriever.bm25 = bm25       # reuse the BM25 we just indexed
    retriever.dense = dense     # reuse the Dense we just connected
    print("  HybridRetriever ready. Service accepting requests.")

    retriever_state["retriever"] = retriever

    yield  # ← service runs here

    print("Shutting down.")

# ── App ──────────────────────────────────────────────────────────
app = FastAPI(
    title="hybrid-rag-retriever",
    description=(
        "Hybrid retrieval service. Combines BM25 sparse retrieval, "
        "dense embedding retrieval via Qdrant, RRF fusion, and "
        "cross-encoder reranking. Designed to be called by LLM agents."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Endpoints ────────────────────────────────────────────────────
@app.get("/health")
def health():
    """Liveness check. Returns 503 if retriever isn't loaded yet."""
    if retriever_state["retriever"] is None:
        raise HTTPException(status_code=503, detail="retriever not loaded")
    return {"status": "ok"}


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    """
    Search the indexed corpus and return the most relevant chunks.

    Pipeline: BM25 + dense retrieval → RRF fusion → cross-encoder reranking
    → top-k results.
    """
    retriever = retriever_state["retriever"]
    if retriever is None:
        raise HTTPException(status_code=503, detail="retriever not loaded")

    # HybridRetriever.query() returns list of (chunk_dict, score) tuples
    raw_results = retriever.query(req.query, top_k=req.top_k)

    # Transform to our API shape
    results = [
        SearchResult(
            chunk_id=chunk["chunk_id"],
            text=chunk["text"],
            score=float(score),
        )
        for chunk, score in raw_results
    ]

    return SearchResponse(query=req.query, results=results)