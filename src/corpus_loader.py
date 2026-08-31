"""
Corpus Loader — Stack Overflow Python dataset

Loads from HuggingFace, deduplicates by question_id, combines
title + question + best answer into one text, chunks, and saves as JSONL.

Usage:
    python -m src.corpus_loader
"""

import json
import os
import re
from datasets import load_dataset


def clean_text(text):
    """Remove HTML tags and normalize whitespace."""
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)       # strip HTML tags
    text = re.sub(r"\s+", " ", text).strip()    # collapse whitespace
    return text


def deduplicate(dataset):
    """Keep one row per question_id — the one with the highest answer_score."""
    best = {}
    for row in dataset:
        qid = row["question_id"]
        score = row["answer_score"] if row["answer_score"] is not None else 0
        if qid not in best or score > best[qid]["answer_score"]:
            best[qid] = row
    return list(best.values())


def combine_fields(row):
    """Combine title + question_body + best answer_body into one string."""
    title = clean_text(row.get("title", ""))
    question = clean_text(row.get("question_body", ""))
    answer = clean_text(row.get("answer_body", ""))

    parts = []
    if title:
        parts.append(f"Question: {title}")
    if question:
        parts.append(f"Details: {question}")
    if answer:
        parts.append(f"Answer: {answer}")

    return "\n\n".join(parts)


def chunk_text(text, chunk_size=400, overlap=80):
    """
    Split text into overlapping chunks by word count.

    Args:
        text: the full document text
        chunk_size: max words per chunk
        overlap: words shared between consecutive chunks

    Returns:
        list of chunk strings
    """
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def load_and_chunk(output_dir="data"):
    """
    Full pipeline: load dataset → deduplicate → combine → chunk → save JSONL.

    Returns:
        list of chunk dicts with keys: chunk_id, question_id, chunk_index, text
    """
    print("Loading Stack Overflow Python dataset...")
    dataset = load_dataset("koutch/stackoverflow_python", split="train")
    print(f"  Raw rows: {len(dataset)}")

    print("Deduplicating by question_id...")
    unique_rows = deduplicate(dataset)
    print(f"  Unique questions: {len(unique_rows)}")

    print("Combining fields and chunking...")
    all_chunks = []
    for row in unique_rows:
        combined = combine_fields(row)
        if not combined.strip():
            continue

        chunks = chunk_text(combined)
        qid = row["question_id"]

        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "chunk_id": f"{qid}_{i}",
                "question_id": qid,
                "chunk_index": i,
                "text": chunk,
            })

    print(f"  Total chunks: {len(all_chunks)}")

    # Save to JSONL
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "chunks.jsonl")
    with open(output_path, "w") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk) + "\n")

    print(f"  Saved to {output_path}")
    return all_chunks


def load_chunks(path="data/chunks.jsonl"):
    """Read chunks from JSONL file."""
    chunks = []
    with open(path) as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


if __name__ == "__main__":
    load_and_chunk()