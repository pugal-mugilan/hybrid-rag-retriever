"""
Hybrid Retriever — RRF fusion of BM25 + Dense, then cross-encoder reranking.

Two-stage pipeline:
  Stage 1: Retrieve top-N candidates from BM25 and Dense separately,
           fuse with Reciprocal Rank Fusion (RRF).
  Stage 2: Rerank the fused candidates with a cross-encoder for
           final relevance scoring.
"""

from sentence_transformers import CrossEncoder

from src.bm25_retriever import BM25Retriever
from src.dense_retrival import DenseRetriever

RERANKER_MODEL = "BAAI/bge-reranker-base"


def reciprocal_rank_fusion(result_lists, k=60):
    """
    Combine multiple ranked lists using RRF.

    For each document, RRF score = sum of 1/(k + rank) across all lists.

    Args:
        result_lists: list of lists, each containing (chunk_dict, score) tuples
        k: smoothing constant (default 60)

    Returns:
        list of (chunk_dict, rrf_score) tuples, sorted by rrf_score descending
    """
    scores = {}       # chunk_id → rrf_score
    chunk_map = {}    # chunk_id → chunk_dict

    for results in result_lists:
        for rank, (chunk, _score) in enumerate(results, start=1):
            cid = chunk["chunk_id"]
            chunk_map[cid] = chunk
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)

    # Sort by RRF score descending
    sorted_ids = sorted(scores, key=scores.get, reverse=True)
    return [(chunk_map[cid], scores[cid]) for cid in sorted_ids]


class HybridRetriever:
    """
    Hybrid retriever with .index() / .query() interface.

    Args:
        qdrant_url: URL of the Qdrant server
        use_reranker: whether to apply cross-encoder reranking (default True)
        candidate_k: how many candidates to retrieve from each retriever
                     before fusion (default 20)
    """

    def __init__(self, qdrant_url="http://localhost:6333",
                 use_reranker=True, candidate_k=20):
        self.bm25 = BM25Retriever()
        self.dense = DenseRetriever(qdrant_url=qdrant_url)
        self.use_reranker = use_reranker
        self.candidate_k = candidate_k
        self.reranker = None

        if self.use_reranker:
            self.reranker = CrossEncoder(RERANKER_MODEL)

    def index(self, chunks):
        """Index chunks into both BM25 and Dense retrievers."""
        print("Indexing BM25...")
        self.bm25.index(chunks)
        print("Indexing Dense (Qdrant)...")
        self.dense.index(chunks)

    def query(self, query_text, top_k=5):
        """
        Retrieve top-k chunks using hybrid fusion + reranking.

        Step 1: Get top candidate_k from BM25 and Dense separately
        Step 2: Fuse with RRF
        Step 3: Rerank fused candidates with cross-encoder (if enabled)
        Step 4: Return top_k

        Args:
            query_text: natural language query string
            top_k: number of final results to return

        Returns:
            list of (chunk_dict, score) tuples, sorted by score descending
        """
        # Stage 1: Retrieve candidates from both
        bm25_results = self.bm25.query(query_text, top_k=self.candidate_k)
        dense_results = self.dense.query(query_text, top_k=self.candidate_k)

        # Stage 2: Fuse with RRF
        fused = reciprocal_rank_fusion([bm25_results, dense_results])

        if not self.use_reranker or self.reranker is None:
            return fused[:top_k]

        # Stage 3: Rerank with cross-encoder
        pairs = [(query_text, chunk["text"]) for chunk, _score in fused]
        rerank_scores = self.reranker.predict(pairs)

        # Attach reranker scores and sort
        reranked = [
            (chunk, float(rerank_score))
            for (chunk, _rrf_score), rerank_score in zip(fused, rerank_scores)
        ]
        reranked.sort(key=lambda x: x[1], reverse=True)

        return reranked[:top_k]