"""Combine lexical and semantic search with reciprocal rank fusion."""

from . import SearchIndex, SearchResult
from .semantic import SemanticSearchIndex


class HybridSearchIndex:
    """Fuse the rankings of TF-IDF and semantic search over the same documents."""

    def __init__(self, documents, model=None, *, candidate_limit=50, rank_constant=60, semantic_index=None):
        if candidate_limit < 1 or rank_constant < 0:
            raise ValueError("candidate_limit must be positive and rank_constant must be nonnegative")
        documents = list(documents)
        self.lexical = SearchIndex(documents)
        self.semantic = semantic_index if semantic_index is not None else SemanticSearchIndex(documents, model)
        self.candidate_limit = candidate_limit
        self.rank_constant = rank_constant

    def search(self, query, limit=5):
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if not query.strip():
            return []
        scores = {}
        texts = {}
        depth = max(limit, self.candidate_limit)
        for index in (self.lexical, self.semantic):
            for rank, result in enumerate(index.search(query, limit=depth), start=1):
                scores[result.index] = scores.get(result.index, 0.0) + 1.0 / (self.rank_constant + rank)
                texts[result.index] = result.text
        results = [SearchResult(index, texts[index], score) for index, score in scores.items()]
        return sorted(results, key=lambda result: (-result.score, result.index))[:limit]