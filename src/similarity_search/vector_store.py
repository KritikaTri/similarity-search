"""Persistent semantic search with a local Chroma collection."""

from dataclasses import dataclass


@dataclass(frozen=True)
class StoredResult:
    id: str
    text: str
    score: float
    metadata: dict


class VectorStore:
    """Store documents and embeddings in a local persistent Chroma database."""

    def __init__(self, path, model, collection="documents"):
        try:
            import chromadb
        except ImportError as error:
            raise ImportError("Vector storage requires pip install 'similarity-search[vector-db]'") from error
        self.model = model
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def upsert(self, ids, documents, metadatas=None):
        ids, documents = list(ids), list(documents)
        if not ids or len(ids) != len(documents) or len(set(ids)) != len(ids):
            raise ValueError("provide equal nonempty lists of unique IDs and documents")
        if metadatas is not None and len(metadatas) != len(ids):
            raise ValueError("provide one metadata dictionary per document")
        embeddings = self.model.encode(documents)
        self.collection.upsert(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)

    def get_metadata(self, where):
        result = self.collection.get(where=where, include=["metadatas"])
        return dict(zip(result["ids"], result["metadatas"]))

    def delete(self, ids):
        ids = list(ids)
        if ids:
            self.collection.delete(ids=ids)

    def search(self, query, limit=5, where=None):
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if not query.strip() or self.collection.count() == 0:
            return []
        result = self.collection.query(
            query_embeddings=self.model.encode([query]), n_results=limit, where=where,
            include=["documents", "distances", "metadatas"],
        )
        return [
            StoredResult(identifier, text, 1.0 - float(distance), metadata or {})
            for identifier, text, distance, metadata in zip(
                result["ids"][0], result["documents"][0], result["distances"][0], result["metadatas"][0]
            )
        ]