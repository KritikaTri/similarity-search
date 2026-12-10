"""Rerank retrieved candidates with a cross-encoder."""

import math

from . import SearchResult


class RerankedSearch:
    """Retrieve candidates, then score each query-document pair together."""

    def __init__(self, index, model=None, *, candidate_limit=20):
        if candidate_limit < 1:
            raise ValueError("candidate_limit must be at least 1")
        if model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as error:
                raise ImportError("Reranking requires pip install 'similarity-search[semantic]'") from error
            model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.index = index
        self.model = model
        self.candidate_limit = candidate_limit

    def search(self, query, limit=5):
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if not query.strip():
            return []
        candidates = self.index.search(query, limit=max(limit, self.candidate_limit))
        if not candidates:
            return []
        scores = list(self.model.predict([(query, result.text) for result in candidates]))
        if len(scores) != len(candidates) or any(not math.isfinite(float(score)) for score in scores):
            raise ValueError("reranker must return one finite score per candidate")
        results = [
            SearchResult(candidate.index, candidate.text, float(score))
            for candidate, score in zip(candidates, scores)
        ]
        return sorted(results, key=lambda result: (-result.score, result.index))[:limit]