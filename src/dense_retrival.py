"""
Dense Retriever — Semantic search with sentence-transformers + Qdrant.

Encodes chunks into embeddings and stores them in Qdrant for
fast approximate nearest neighbor search.
"""

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
)

COLLECTION_NAME = "stackoverflow_chunks"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
BATCH_SIZE = 256


class DenseRetriever:
    """
    Dense retriever with .index() / .query() interface.

    Args:
        qdrant_url: URL of the Qdrant server (default localhost:6333)
    """

    def __init__(self, qdrant_url="http://localhost:6333"):
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.client = QdrantClient(url=qdrant_url)
        self.chunks = []

    def index(self, chunks):
        """
        Embed all chunks and insert into Qdrant.

        Args:
            chunks: list of dicts with 'chunk_id' and 'text' keys
        """
        self.chunks = chunks

        # Create collection (delete first if exists)
        collections = [c.name for c in self.client.get_collections().collections]
        if COLLECTION_NAME in collections:
            self.client.delete_collection(COLLECTION_NAME)

        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=EMBEDDING_DIM,
                distance=Distance.COSINE,
            ),
        )

        # Embed and insert in batches
        texts = [c["text"] for c in chunks]

        for start in range(0, len(texts), BATCH_SIZE):
            end = start + BATCH_SIZE
            batch_texts = texts[start:end]
            batch_chunks = chunks[start:end]

            embeddings = self.model.encode(batch_texts, show_progress_bar=False)

            points = [
                PointStruct(
                    id=start + i,
                    vector=emb.tolist(),
                    payload={
                        "chunk_id": chunk["chunk_id"],
                        "question_id": chunk["question_id"],
                        "text": chunk["text"],
                    },
                )
                for i, (emb, chunk) in enumerate(zip(embeddings, batch_chunks))
            ]

            self.client.upsert(
                collection_name=COLLECTION_NAME,
                points=points,
            )

        print(f"  Indexed {len(chunks)} chunks into Qdrant")

    def query(self, query_text, top_k=5):
        """
        Retrieve top-k chunks by semantic similarity.

        Args:
            query_text: natural language query string
            top_k: number of results to return

        Returns:
            list of (chunk_dict, score) tuples, sorted by score descending
        """
        query_embedding = self.model.encode(query_text).tolist()

        results = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding,
            limit=top_k,
        ).points

        return [
            (
                {
                    "chunk_id": hit.payload["chunk_id"],
                    "question_id": hit.payload["question_id"],
                    "text": hit.payload["text"],
                },
                hit.score,
            )
            for hit in results
        ]