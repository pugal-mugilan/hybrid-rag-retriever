"""
One-time indexing script — embeds all chunks and inserts into Qdrant.

Usage:
    docker compose up -d
    python -m src.index
"""

from src.corpus_loader import load_chunks
from src.dense_retrival import DenseRetriever


def main():
    print("Loading chunks...")
    chunks = load_chunks()
    print(f"  {len(chunks)} chunks loaded\n")

    print("Indexing into Qdrant (this will take a while)...")
    dense = DenseRetriever()
    dense.index(chunks)
    print("\nDone! Qdrant is ready for queries.")


if __name__ == "__main__":
    main()