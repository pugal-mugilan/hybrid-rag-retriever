"""
Unbiased test query builder.

Samples random chunks from the corpus and uses their question titles
as queries. No retriever is involved in selection — fair for all.

Usage:
    python build_test_queries.py
"""

import json
import random
import re

from src.corpus_loader import load_chunks


def extract_title(text):
    """Pull the 'Question: ...' title from a chunk."""
    match = re.match(r"Question:\s*(.+?)(?:\n|$)", text)
    if match:
        return match.group(1).strip()
    return None


def main():
    print("Loading chunks...")
    chunks = load_chunks()
    print(f"  {len(chunks)} chunks loaded\n")

    # Only keep chunk_index=0 (first chunk of each question)
    # so we get unique questions, not duplicate chunks
    first_chunks = [c for c in chunks if c["chunk_index"] == 0]
    print(f"  {len(first_chunks)} unique questions\n")

    random.seed(99)
    random.shuffle(first_chunks)

    test_queries = []
    seen_ids = set()

    for chunk in first_chunks:
        if len(test_queries) >= 20:
            break

        title = extract_title(chunk["text"])
        if not title:
            continue

        # Skip very short or unclear titles
        if len(title) < 15:
            continue

        # Skip duplicates
        qid = chunk["question_id"]
        if qid in seen_ids:
            continue
        seen_ids.add(qid)

        test_queries.append({
            "query": title,
            "gold_question_id": qid,
        })
        print(f"  [{len(test_queries):>2}/20] {title[:70]}")

    output_path = "evaluation/test_queries.json"
    with open(output_path, "w") as f:
        json.dump(test_queries, f, indent=2)

    print(f"\nDone! Saved {len(test_queries)} queries to {output_path}")


if __name__ == "__main__":
    main()