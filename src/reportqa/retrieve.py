"""Step 2: find the chunks most relevant to a question.

Two retrievers with the same interface, so we can compare them in the eval:

- TfidfRetriever: classic keyword matching. Scores chunks by shared words,
  weighting rare words higher. No model download, very fast, but misses
  paraphrases ("revenue" vs "sales").
- EmbeddingRetriever: a small neural model turns each chunk and the question
  into a vector of 384 numbers that captures meaning. Similar meaning gives
  vectors pointing in a similar direction, which we measure with cosine
  similarity. Handles paraphrases.

Both keep everything in memory with NumPy. For a handful of reports
(a few thousand chunks) that is fast enough; a vector database would only
be needed at much larger scale.
"""

import numpy as np

from . import config
from .ingest import Chunk


class TfidfRetriever:
    def __init__(self, chunks: list[Chunk]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def search(self, question: str, k: int = config.TOP_K) -> list[tuple[Chunk, float]]:
        q = self.vectorizer.transform([question])
        scores = (self.matrix @ q.T).toarray().ravel()  # TF-IDF rows are already length 1, so this is cosine similarity
        return top_k(self.chunks, scores, k)


class EmbeddingRetriever:
    def __init__(self, chunks: list[Chunk]):
        from sentence_transformers import SentenceTransformer  # imported here: heavy, only load when used

        self.chunks = chunks
        self.model = SentenceTransformer(config.EMBEDDING_MODEL)
        # normalize_embeddings=True makes every vector length 1,
        # so a plain dot product equals cosine similarity.
        self.vectors = self.model.encode(
            [c.text for c in chunks], normalize_embeddings=True, show_progress_bar=False
        )

    def search(self, question: str, k: int = config.TOP_K) -> list[tuple[Chunk, float]]:
        q = self.model.encode([question], normalize_embeddings=True)[0]
        scores = self.vectors @ q
        return top_k(self.chunks, scores, k)


def top_k(chunks: list[Chunk], scores: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
    """Return the k highest-scoring chunks, best first."""
    best = np.argsort(-scores)[:k]
    return [(chunks[i], float(scores[i])) for i in best]


def make_retriever(chunks: list[Chunk], kind: str = config.RETRIEVER):
    if kind == "tfidf":
        return TfidfRetriever(chunks)
    if kind == "embeddings":
        return EmbeddingRetriever(chunks)
    raise ValueError(f"Unknown retriever {kind!r}; use 'embeddings' or 'tfidf'")
