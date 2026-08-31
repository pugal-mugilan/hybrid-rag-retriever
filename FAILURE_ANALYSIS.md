# Failure Analysis

Evaluation of 20 randomly sampled queries against 648,755 chunks from the
Stack Overflow Python dataset (`koutch/stackoverflow_python`).

**Note:** Dense retriever operated on a partial index (~439K of 648K chunks,
~68%) due to CPU-only embedding constraints. Some Dense misses may be
attributable to missing chunks rather than retrieval quality.

## Summary

| Retriever           | Recall@5 | MRR   | Avg Latency |
|---------------------|----------|-------|-------------|
| BM25                | 0.900    | 0.817 | 6,004ms     |
| Dense (Qdrant)      | 0.700    | 0.617 | 108ms       |
| Hybrid (RRF)        | 0.950    | 0.854 | 6,095ms     |
| Hybrid (RRF+Rerank) | 1.000    | 0.967 | 18,882ms    |

---

## BM25 Wins (5 cases where BM25 found the answer, Dense missed)

### 1. "assistance troubleshooting a python/cherrypy error"
- **BM25:** pos=1 | **Dense:** MISS
- **Why BM25 won:** The query contains exact keywords — "cherrypy" and "error"
  — that are rare in the corpus. BM25's IDF component gives high weight to rare
  terms, making this an easy exact match. Dense likely missed because
  "troubleshooting" and "cherrypy error" may not map to a nearby region in
  embedding space, or the gold chunk was outside the indexed 68%.

### 2. "finding string in a list and return it index or -1"
- **BM25:** pos=2 | **Dense:** MISS
- **Why BM25 won:** Direct keyword overlap on "string", "list", "index", "-1".
  The query is phrased exactly how the Stack Overflow question was titled.
  Dense embeddings may struggle with the specific "-1" token, which carries
  important meaning here (sentinel return value) but is not semantically rich.

### 3. "Function of Numpy Array with if-statement"
- **BM25:** pos=1 | **Dense:** MISS
- **Why BM25 won:** "Numpy", "Array", "if-statement" are exact technical
  terms. BM25 matches them directly. Dense might generalize "if-statement"
  to a broader concept of conditionals, diluting the match against the
  specific numpy context.

### 4. "Web scrapping using urllib2"
- **BM25:** pos=1 | **Dense:** MISS
- **Why BM25 won:** "urllib2" is a specific library name. BM25 treats it as a
  rare token with high IDF. Dense embeddings may not differentiate well between
  urllib, urllib2, urllib3, and requests — they're all "HTTP library" in
  embedding space.

### 5. "Call a method in an instance that a calling class implements"
- **BM25:** pos=1 | **Dense:** MISS
- **Why BM25 won:** The phrasing is unusual and specific. BM25 matches the
  exact word sequence. Dense may interpret this as a generic OOP question
  about method calls, returning many similar but wrong results.

### Pattern: BM25 wins when...
- The query contains **rare technical terms** (library names, specific tokens)
- The query uses **exact phrasing** matching the original Stack Overflow title
- Specific tokens carry disproportionate meaning (like "-1" as a sentinel value)

---

## Dense Wins (3 cases where Dense found the answer, BM25 missed or ranked lower)

**Note:** Only 3 clear Dense wins were observed. This is partly because the
Dense index was incomplete (68% of corpus). With a full index, more Dense
wins would likely surface.

### 1. "Django + Postfix"
- **BM25:** MISS | **Dense:** pos=3
- **Why Dense won:** The query is just two words — "Django" and "Postfix".
  BM25 needs term overlap, but "Django" appears in thousands of documents,
  making it low-IDF and unhelpful for ranking. "Postfix" alone isn't enough
  to surface the right document. Dense understands the *combination* — a
  question about email delivery configuration in Django — and can match
  documents that discuss this topic even without exact keyword overlap.

### 2. "How can you use Python to fill out HTML forms that also have JavaScript"
- **BM25:** pos=3 | **Dense:** pos=2
- **Why Dense won:** This query involves multiple concepts — Python, HTML forms,
  and JavaScript interaction. BM25 matches individual keywords but can't
  understand the *relationship* between them (using Python to automate JS-heavy
  forms). Dense captures the combined semantic meaning, surfacing documents
  about browser automation and form interaction.

### 3. "Why does python multiprocessing pickle objects to pass objects"
- **BM25:** pos=2 | **Dense:** pos=1
- **Why Dense won:** The query asks "why" — a conceptual question about
  serialization in multiprocessing. Dense embeddings capture that this is a
  question about inter-process communication and serialization, not just a
  keyword search for "multiprocessing" + "pickle". Dense understands intent;
  BM25 matches words.

### Pattern: Dense wins when...
- The query is **short or ambiguous** (few keywords for BM25 to work with)
- The query is **conceptual** ("why does X happen") rather than exact-match
- The answer requires understanding **relationships between concepts**, not
  just individual keyword presence

---

## Key Takeaways

1. **Neither retriever is sufficient alone.** BM25 and Dense fail on different
   queries — their strengths are complementary.

2. **Hybrid RRF fills gaps.** Combining both raised Recall@5 from 0.90 (BM25)
   and 0.70 (Dense) to 0.95. The union of their results catches what either
   alone misses.

3. **The cross-encoder reranker is the decisive layer.** It pushed Recall to
   1.000 and MRR to 0.967 by actually reading query-document pairs together.
   It rescued the one query that even RRF missed ("Python converting date/time
   string with a timezone offset").

4. **Speed-accuracy tradeoff is real.** Dense alone: 108ms. BM25: 6s (on 648K
   in-memory). Hybrid+Reranker: 19s. Production systems tune this tradeoff
   based on latency budgets.

5. **Incomplete indexing is a real production problem.** The Dense retriever's
   partial index (68%) caused avoidable misses. In production, index
   completeness monitoring and re-indexing pipelines are essential.