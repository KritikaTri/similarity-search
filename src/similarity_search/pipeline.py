"""Combine persistent semantic search, keyword search, and reranking."""

import hashlib
import json

from . import SearchResult
from .hybrid import HybridSearchIndex
from .rerank import RerankedSearch
from .vector_store import VectorStore


class _StoredSemanticIndex:
    def __init__(self, store, documents):
        self.store = store
        encoded = json.dumps(documents, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.dataset = hashlib.sha256(encoded).hexdigest()
        ids = [f"{self.dataset}:{index}" for index in range(len(documents))]
        self.indices = {identifier: index for index, identifier in enumerate(ids)}
        if documents:
            store.upsert(ids, documents, [{"dataset": self.dataset} for document in documents])

    def search(self, query, limit=5):
        if not self.indices:
            return []
        return [
            SearchResult(self.indices[result.id], result.text, result.score)
            for result in self.store.search(query, limit=limit, where={"dataset": self.dataset})
        ]


class SearchPipeline:
    """Use Chroma retrieval, TF-IDF rank fusion, and cross-encoder reranking."""

    def __init__(self, documents, path, embedding_model, reranker=None, *, candidate_limit=20):
        documents = list(documents)
        self.store = VectorStore(path, embedding_model)
        semantic = _StoredSemanticIndex(self.store, documents)
        self.hybrid = HybridSearchIndex(documents, semantic_index=semantic)
        self.reranked = RerankedSearch(self.hybrid, reranker, candidate_limit=candidate_limit)

    def search(self, query, limit=5):
        return self.reranked.search(query, limit=limit)