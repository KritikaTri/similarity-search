"""Semantic search using sentence embeddings and exact cosine similarity."""

from collections.abc import Iterable

from . import SearchResult, cosine_similarity


class SemanticSearchIndex:
    """Encode documents once and rank them against an encoded query."""

    def __init__(self, documents: Iterable[str], model=None):
        self.documents = list(documents)
        if model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise ImportError(
                    "Semantic search requires the optional dependency: "
                    "pip install 'similarity-search[semantic]'"
                ) from error
            model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.model = model
        self._vectors = list(model.encode(self.documents)) if self.documents else []
        if len(self._vectors) != len(self.documents):
            raise ValueError("embedding model returned the wrong number of document vectors")

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        """Return the closest documents, including zero and negative scores."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if not query.strip() or not self.documents:
            return []
        query_vector = self.model.encode([query])[0]
        results = [
            SearchResult(index, text, cosine_similarity(query_vector, vector))
            for index, (text, vector) in enumerate(zip(self.documents, self._vectors))
        ]
        return sorted(results, key=lambda result: (-result.score, result.index))[:limit]