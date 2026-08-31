"""
BM25 Sparse Retriever

Keyword-based retrieval using term frequency, inverse document
frequency, and document length normalization.
"""

import math
import re
import string

# Common English stopwords
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for",
    "from", "has", "he", "in", "is", "it", "its", "of", "on", "or",
    "she", "that", "the", "to", "was", "were", "will", "with", "this",
    "they", "not", "are", "have", "had", "do", "does", "did", "been",
    "can", "could", "would", "should", "may", "might", "i", "you",
    "we", "my", "your", "our", "what", "how", "which", "when", "where",
    "who", "why", "if", "no", "so", "up", "out", "about", "just",
    "than", "then", "also", "into", "each", "all", "their", "there",
}


def tokenize(text):
    """Lowercase → strip punctuation → remove stopwords."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    return [t for t in tokens if t not in STOPWORDS]


class BM25Retriever:
    """
    BM25 retriever with .index() / .query() interface.

    Args:
        k1: term frequency saturation parameter (default 1.5)
        b: length normalization parameter (default 0.75)
    """

    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.chunks = []          # raw chunk dicts
        self.doc_tokens = []      # tokenized version of each chunk
        self.doc_lengths = []     # word count of each chunk
        self.avg_dl = 0.0         # average document length
        self.df = {}              # document frequency per term
        self.N = 0                # total number of documents

    def index(self, chunks):
        """
        Build BM25 index from chunk dicts.

        Args:
            chunks: list of dicts with at least a 'text' key
        """
        self.chunks = chunks
        self.N = len(chunks)

        # Tokenize each document
        self.doc_tokens = [tokenize(c["text"]) for c in chunks]
        self.doc_lengths = [len(t) for t in self.doc_tokens]
        self.avg_dl = sum(self.doc_lengths) / self.N if self.N > 0 else 0

        # Compute document frequency for each term
        self.df = {}
        for tokens in self.doc_tokens:
            unique_terms = set(tokens)
            for term in unique_terms:
                self.df[term] = self.df.get(term, 0) + 1

    def _score(self, query_tokens, doc_index):
        """Compute BM25 score for one document against a tokenized query."""
        score = 0.0
        doc_tokens = self.doc_tokens[doc_index]
        dl = self.doc_lengths[doc_index]

        # Term frequencies for this document
        tf_map = {}
        for t in doc_tokens:
            tf_map[t] = tf_map.get(t, 0) + 1

        for term in query_tokens:
            if term not in tf_map:
                continue

            tf = tf_map[term]
            df = self.df.get(term, 0)

            # IDF: log((N - df + 0.5) / (df + 0.5) + 1)
            idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1)

            # TF with saturation and length normalization
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * (dl / self.avg_dl))
            score += idf * (numerator / denominator)

        return score

    def query(self, query_text, top_k=5):
        """
        Retrieve top-k chunks for a query.

        Args:
            query_text: natural language query string
            top_k: number of results to return

        Returns:
            list of (chunk_dict, score) tuples, sorted by score descending
        """
        query_tokens = tokenize(query_text)

        scores = []
        for i in range(self.N):
            s = self._score(query_tokens, i)
            if s > 0:
                scores.append((i, s))

        # Sort by score descending, take top_k
        scores.sort(key=lambda x: x[1], reverse=True)
        top = scores[:top_k]

        return [(self.chunks[i], score) for i, score in top]