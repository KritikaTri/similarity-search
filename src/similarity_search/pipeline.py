"""Combine persistent semantic search, keyword search, and reranking."""

import hashlib

from . import SearchResult
from .hybrid import HybridSearchIndex
from .rerank import RerankedSearch
from .vector_store import VectorStore


class _StoredSemanticIndex:
    def __init__(self, store, documents, document_ids=None, namespace="default"):
        if not isinstance(namespace, str) or not namespace:
            raise ValueError("namespace must be a nonempty string")
        self.store = store
        self.namespace = namespace
        document_ids = list(document_ids) if document_ids is not None else [str(index) for index in range(len(documents))]
        if len(document_ids) != len(documents) or any(not isinstance(identifier, str) or not identifier for identifier in document_ids):
            raise ValueError("provide one nonempty string ID per document")
        if len(set(document_ids)) != len(document_ids):
            raise ValueError("document IDs must be unique within a namespace")

        ids = [f"{namespace}:{identifier}" for identifier in document_ids]
        self.indices = {identifier: index for index, identifier in enumerate(ids)}
        hashes = [hashlib.sha256(document.encode("utf-8")).hexdigest() for document in documents]
        existing = store.get_metadata({"namespace": namespace})
        changed_indices = [
            index for index, identifier in enumerate(ids)
            if existing.get(identifier, {}).get("content_hash") != hashes[index]
        ]
        stale_ids = existing.keys() - self.indices.keys()
        store.delete(stale_ids)
        if changed_indices:
            store.upsert(
                [ids[index] for index in changed_indices],
                [documents[index] for index in changed_indices],
                [
                    {"namespace": namespace, "content_hash": hashes[index]}
                    for index in changed_indices
                ],
            )

    def search(self, query, limit=5):
        if not self.indices:
            return []
        return [
            SearchResult(self.indices[result.id], result.text, result.score)
            for result in self.store.search(query, limit=limit, where={"namespace": self.namespace})
        ]


class SearchPipeline:
    """Use Chroma retrieval, TF-IDF rank fusion, and cross-encoder reranking."""

    def __init__(
        self, documents, path, embedding_model, reranker=None, *, candidate_limit=20,
        document_ids=None, namespace="default",
    ):
        documents = list(documents)
        self.store = VectorStore(path, embedding_model)
        semantic = _StoredSemanticIndex(self.store, documents, document_ids, namespace)
        self.hybrid = HybridSearchIndex(documents, semantic_index=semantic)
        self.reranked = RerankedSearch(self.hybrid, reranker, candidate_limit=candidate_limit)

    def search(self, query, limit=5):
        return self.reranked.search(query, limit=limit)