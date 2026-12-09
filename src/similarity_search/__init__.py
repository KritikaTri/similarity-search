"""Cosine similarity and a small TF-IDF text search index."""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math
import re


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Return cosine similarity; a zero vector has similarity zero."""
    if len(left) != len(right):
        raise ValueError("vectors must have the same dimension")
    if any(not math.isfinite(value) for value in (*left, *right)):
        raise ValueError("vector values must be finite")
    left_norm = math.hypot(*left)
    right_norm = math.hypot(*right)
    if not left_norm or not right_norm:
        return 0.0
    return math.fsum((a / left_norm) * (b / right_norm) for a, b in zip(left, right))


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


@dataclass(frozen=True)
class SearchResult:
    index: int
    text: str
    score: float


class SearchIndex:
    """Rank documents by cosine similarity of their TF-IDF vectors."""

    def __init__(self, documents: Iterable[str]):
        self.documents = list(documents)
        counts = [Counter(_tokens(document)) for document in self.documents]
        document_frequency = Counter(token for document in counts for token in document)
        self._vocabulary = sorted(document_frequency)
        self._idf = {
            token: math.log((1 + len(counts)) / (1 + frequency)) + 1
            for token, frequency in document_frequency.items()
        }
        self._vectors = [self._vectorize(document) for document in counts]

    def _vectorize(self, counts: Counter[str]) -> list[float]:
        return [counts[token] * self._idf[token] for token in self._vocabulary]

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        """Return positive-scoring matches, ordered by score then input order."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        query_vector = self._vectorize(Counter(_tokens(query)))
        results = [
            SearchResult(index, text, cosine_similarity(query_vector, vector))
            for index, (text, vector) in enumerate(zip(self.documents, self._vectors))
        ]
        results = [result for result in results if result.score > 0]
        return sorted(results, key=lambda result: (-result.score, result.index))[:limit]