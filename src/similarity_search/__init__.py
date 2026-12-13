"""Cosine similarity and a small TF-IDF text search index."""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
import re


def cosine_similarity(
    left: Sequence[float] | Mapping[str, float],
    right: Sequence[float] | Mapping[str, float],
) -> float:
    """Return cosine similarity; a zero vector has similarity zero."""
    left_is_sparse = isinstance(left, Mapping)
    if left_is_sparse != isinstance(right, Mapping):
        raise ValueError("both vectors must use the same representation")
    if left_is_sparse:
        left_values = tuple(left.values())
        right_values = tuple(right.values())
        if any(not math.isfinite(value) for value in (*left_values, *right_values)):
            raise ValueError("vector values must be finite")
        left_norm = math.hypot(*left_values)
        right_norm = math.hypot(*right_values)
        dot_product = math.fsum(
            (left[token] / left_norm) * (right[token] / right_norm)
            for token in left.keys() & right.keys()
        ) if left_norm and right_norm else 0.0
    else:
        if len(left) != len(right):
            raise ValueError("vectors must have the same dimension")
        if any(not math.isfinite(value) for value in (*left, *right)):
            raise ValueError("vector values must be finite")
        left_norm = math.hypot(*left)
        right_norm = math.hypot(*right)
        dot_product = math.fsum((a / left_norm) * (b / right_norm) for a, b in zip(left, right)) if left_norm and right_norm else 0.0
    if not left_norm or not right_norm:
        return 0.0
    return dot_product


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

    def _vectorize(self, counts: Counter[str]) -> dict[str, float]:
        return {
            token: count * self._idf[token]
            for token, count in counts.items()
            if token in self._idf
        }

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