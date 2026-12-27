# Known Failures & Performance Issues

## [2026-12-22] BM25 query latency — 21-22s per request

**Symptom:** POST /search takes 21-22 seconds per query regardless of query length or top_k.

**Diagnosed:** Not a warmup issue (second query also 21s). Not a Qdrant issue (dense is fast). Bottleneck is BM25 scoring every one of ~648K chunks against the query in pure Python.

**Workaround:** Septa bumped its retriever HTTP timeout from 15s to 60s so queries complete.

**Fix (Week 15/16 optimization):**
- Build an inverted index: map each term → list of (doc_id, tf) pairs
- At query time, only score documents containing at least one query term
- Expected speedup: 100-1000x (most queries touch <1% of the corpus)
- Alternative: switch to `rank_bm25` library's BM25Okapi (C-optimized)
- Alternative: use Qdrant's built-in BM25 support (merged in late 2024) and drop the Python BM25 class entirely

**Why not fix now:** Blocks Week 14 agent build. Deferred to the evals + observability phase (Week 15/16) where we'll have proper latency measurements to validate the improvement.