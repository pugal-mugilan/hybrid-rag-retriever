"""
Evaluation Harness — Recall@5 and MRR across all retrievers.

Usage:
    python -m src.evaluate

Expects:
    - Qdrant running (docker compose up -d)
    - data/chunks.jsonl exists (run corpus_loader first)
    - evaluation/test_queries.json has 20 labeled queries
"""

import json
import time

from src.corpus_loader import load_chunks
from src.bm25_retriever import BM25Retriever
from src.dense_retrival import DenseRetriever
from src.hybrid_retriver import HybridRetriever


def recall_at_k(results, gold_question_id, k=5):
    """
    Binary: is the gold question_id in the top-k results?

    Args:
        results: list of (chunk_dict, score) tuples
        gold_question_id: the correct question_id
        k: cutoff

    Returns:
        1 if found, 0 if not
    """
    top_k = results[:k]
    for chunk, _score in top_k:
        if chunk["question_id"] == gold_question_id:
            return 1
    return 0


def reciprocal_rank(results, gold_question_id, k=5):
    """
    1/position of the first correct result in top-k.

    Args:
        results: list of (chunk_dict, score) tuples
        gold_question_id: the correct question_id
        k: cutoff

    Returns:
        1/rank if found, 0.0 if not
    """
    top_k = results[:k]
    for i, (chunk, _score) in enumerate(top_k, start=1):
        if chunk["question_id"] == gold_question_id:
            return 1.0 / i
    return 0.0


def load_test_queries(path="evaluation/test_queries.json"):
    """
    Load labeled test queries.

    Expected format:
    [
        {
            "query": "how to read a CSV file in Python",
            "gold_question_id": 12345678
        },
        ...
    ]
    """
    with open(path) as f:
        return json.load(f)


def evaluate_retriever(retriever, name, test_queries, k=5):
    """
    Run one retriever against all test queries, print per-query results.

    Returns:
        dict with 'recall_at_5', 'mrr', 'avg_latency_ms'
    """
    recalls = []
    rrs = []
    latencies = []

    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    for q in test_queries:
        query_text = q["query"]
        gold_id = q["gold_question_id"]

        start = time.time()
        results = retriever.query(query_text, top_k=k)
        elapsed_ms = (time.time() - start) * 1000

        r = recall_at_k(results, gold_id, k)
        rr = reciprocal_rank(results, gold_id, k)

        recalls.append(r)
        rrs.append(rr)
        latencies.append(elapsed_ms)

        status = f"pos={int(1/rr)}" if rr > 0 else "MISS"
        print(f"  [{status:>6}] {query_text[:60]}")

    avg_recall = sum(recalls) / len(recalls)
    avg_mrr = sum(rrs) / len(rrs)
    avg_latency = sum(latencies) / len(latencies)

    print(f"\n  Recall@{k}: {avg_recall:.3f}")
    print(f"  MRR:       {avg_mrr:.3f}")
    print(f"  Latency:   {avg_latency:.1f}ms avg")

    return {
        "recall_at_5": avg_recall,
        "mrr": avg_mrr,
        "avg_latency_ms": avg_latency,
    }


def main():
    # Load data
    print("Loading chunks...")
    chunks = load_chunks()
    print(f"  {len(chunks)} chunks loaded")

    print("Loading test queries...")
    test_queries = load_test_queries()
    print(f"  {len(test_queries)} queries loaded")

    # --- BM25 ---
    bm25 = BM25Retriever()
    bm25.index(chunks)
    bm25_metrics = evaluate_retriever(bm25, "BM25", test_queries)

    # --- Dense ---
    dense = DenseRetriever()
    # Skip re-indexing if Qdrant already has the data
    # (index once, query many times)
    dense.chunks = chunks
    dense_metrics = evaluate_retriever(dense, "Dense (Qdrant)", test_queries)

    # --- Hybrid (RRF only, no reranker) ---
    hybrid_no_rerank = HybridRetriever(use_reranker=False)
    hybrid_no_rerank.bm25 = bm25          # reuse already-indexed BM25
    hybrid_no_rerank.dense = dense         # reuse already-indexed Dense
    hybrid_no_rerank_metrics = evaluate_retriever(
        hybrid_no_rerank, "Hybrid (RRF only)", test_queries
    )

    # --- Hybrid (RRF + Reranker) ---
    hybrid_full = HybridRetriever(use_reranker=True)
    hybrid_full.bm25 = bm25
    hybrid_full.dense = dense
    hybrid_full_metrics = evaluate_retriever(
        hybrid_full, "Hybrid (RRF + Reranker)", test_queries
    )

    # Summary table
    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Retriever':<25} {'Recall@5':>10} {'MRR':>10} {'Latency':>10}")
    print(f"  {'-'*55}")
    for name, m in [
        ("BM25", bm25_metrics),
        ("Dense", dense_metrics),
        ("Hybrid (RRF)", hybrid_no_rerank_metrics),
        ("Hybrid (RRF+Rerank)", hybrid_full_metrics),
    ]:
        print(f"  {name:<25} {m['recall_at_5']:>10.3f} {m['mrr']:>10.3f} {m['avg_latency_ms']:>8.1f}ms")


if __name__ == "__main__":
    main()