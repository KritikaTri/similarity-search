"""Approximate semantic search with an HNSW index."""

from . import SearchResult
from .semantic import SemanticSearchIndex


class ANNSearchIndex:
    """Index sentence embeddings with hnswlib for approximate cosine search."""

    def __init__(self, documents, model=None, *, ef_search=50, max_connections=16):
        if ef_search < 1:
            raise ValueError("ef_search must be at least 1")
        if isinstance(max_connections, bool) or not isinstance(max_connections, int) or max_connections < 2:
            raise ValueError("max_connections must be an integer of at least 2")
        try:
            import hnswlib
            import numpy as np
        except ImportError as error:
            raise ImportError("ANN search requires pip install 'similarity-search[ann]'") from error

        semantic = SemanticSearchIndex(documents, model)
        self.documents = semantic.documents
        self.model = semantic.model
        self._index = None
        self._dimension = 0
        if self.documents:
            vectors = np.asarray(semantic._vectors, dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[1] == 0 or not np.isfinite(vectors).all():
                raise ValueError("document embeddings must be finite nonempty vectors of equal dimension")
            if np.any(np.linalg.norm(vectors, axis=1) == 0):
                raise ValueError("document embeddings must not be zero vectors")
            self._dimension = vectors.shape[1]
            self._index = hnswlib.Index(space="cosine", dim=self._dimension)
            self._index.init_index(
                max_elements=len(self.documents), ef_construction=200,
                M=max_connections, random_seed=42,
            )
            self._index.add_items(vectors, np.arange(len(self.documents)))
            self._index.set_ef(ef_search)

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if not query.strip() or self._index is None:
            return []
        import numpy as np

        vector = np.asarray(self.model.encode([query]), dtype=np.float32)
        if vector.shape != (1, self._dimension) or not np.isfinite(vector).all() or not np.any(vector):
            raise ValueError("query embedding must be a finite nonzero vector of the indexed dimension")
        labels, distances = self._index.knn_query(vector, k=min(limit, len(self.documents)))
        results = [
            SearchResult(int(label), self.documents[int(label)], 1.0 - float(distance))
            for label, distance in zip(labels[0], distances[0])
        ]
        return sorted(results, key=lambda result: (-result.score, result.index))