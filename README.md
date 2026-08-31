# Hybrid RAG Retriever

A hybrid retrieval system combining BM25 (sparse), dense embeddings (semantic), and cross-encoder reranking for production-quality document retrieval.

Evaluated on 648,755 chunks from the Stack Overflow Python dataset (`koutch/stackoverflow_python`).

> Built as part of an AI/ML engineering curriculum — Week 13: Embeddings + Vector DBs + Hybrid Retrieval.

## Architecture

```
User query
    │
    ├──→ BM25Retriever (keyword matching)     ──→ ranked list 1
    │                                                │
    ├──→ DenseRetriever (Qdrant + embeddings) ──→ ranked list 2
    │                                                │
    │                                    Reciprocal Rank Fusion
    │                                         (k=60)
    │                                                │
    └──→ CrossEncoder reranker (BAAI/bge-reranker-base)
                        │
                  final top-k results
```

**Stage 1 — Retrieval:** BM25 and Dense retrieve top-20 candidates each, independently.
BM25 uses term frequency, IDF, and length normalization. Dense uses `all-MiniLM-L6-v2`
embeddings stored in Qdrant (HNSW index, cosine similarity).

**Stage 2 — Fusion:** Reciprocal Rank Fusion combines both ranked lists.
RRF score = Σ 1/(k + rank) across lists, with k=60.

**Stage 3 — Reranking:** A cross-encoder (`BAAI/bge-reranker-base`) reads each
query-document pair together and outputs a relevance score. This is the most
accurate but slowest stage.

## Eval Results

20 randomly sampled queries, gold labels from corpus (no retriever bias).

| Retriever           | Recall@5 | MRR   | Avg Latency |
|---------------------|----------|-------|-------------|
| BM25                | 0.900    | 0.817 | 6,004ms     |
| Dense (Qdrant)      | 0.700    | 0.617 | 108ms       |
| Hybrid (RRF)        | 0.950    | 0.854 | 6,095ms     |
| Hybrid (RRF+Rerank) | 1.000    | 0.967 | 18,882ms    |

Each layer adds value: BM25 and Dense miss different queries. RRF covers both.
The reranker pushes nearly every correct answer to position 1.

See [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md) for detailed breakdown of when
each retriever wins and why.

## Quick Start

### Prerequisites

- Python 3.10+
- Docker (for Qdrant)

### Setup

```bash
# Clone and install
git clone https://github.com/pugal-mugilan/hybrid-rag-retriever.git
cd hybrid-rag-retriever
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Start Qdrant
docker compose up -d

# Generate corpus chunks
python -m src.corpus_loader

# Index into Qdrant (slow on CPU — ~10hrs for 648K chunks)
python -m src.index

# Build evaluation queries
python build_test_queries.py

# Run evaluation
python -m src.evaluate
```

## Project Structure

```
hybrid-rag-retriever/
├── src/
│   ├── bm25_retriever.py      # BM25 sparse retrieval (from scratch)
│   ├── dense_retriever.py     # Dense retrieval (sentence-transformers + Qdrant)
│   ├── hybrid_retriever.py    # RRF fusion + cross-encoder reranking
│   ├── corpus_loader.py       # Dataset loading, dedup, chunking
│   ├── evaluate.py            # Recall@5, MRR eval harness
│   └── index.py               # One-time Qdrant indexing script
├── evaluation/
│   └── test_queries.json      # 20 labeled test queries
├── build_test_queries.py      # Test query generation (unbiased sampling)
├── FAILURE_ANALYSIS.md        # Detailed retriever comparison
├── docker-compose.yml         # Qdrant container
└── requirements.txt
```

## Key Design Decisions

- **Built from scratch before using libraries.** BM25 implemented manually
  (TF saturation, IDF, length normalization) to understand the algorithm
  before relying on `rank_bm25`.

- **Common `.index()` / `.query()` interface** across all retrievers.
  Each returns `(chunk_dict, score)` tuples, making them composable.

- **`use_reranker` flag** on HybridRetriever enables A/B comparison
  between RRF-only and RRF+Reranker in the same eval run.

- **Unbiased evaluation.** Gold labels created by random corpus sampling,
  not by any retriever — avoids circular evaluation bias.

## Limitations

- Dense index is partial (~68% of corpus) due to CPU-only embedding.
  GPU would complete indexing in minutes instead of hours.
- BM25 latency (6s) is high because it scores all 648K chunks in Python.
  A C++ implementation or inverted index would drop this to milliseconds.
- Test set is small (20 queries). Production evaluation would use hundreds
  or thousands of labeled queries.
- Cross-encoder reranker latency (19s) is too slow for real-time use.
  Distillation or smaller models would be needed for production.