"""Persist and filter semantic search results with Chroma."""

import tempfile

from sentence_transformers import SentenceTransformer
from similarity_search.vector_store import VectorStore


def main():
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    with tempfile.TemporaryDirectory() as path:
        store = VectorStore(path, model)
        store.upsert(
            ["vehicle", "food"],
            ["A mechanic repairs an automobile engine.", "A chef prepares dinner."],
            [{"category": "vehicle"}, {"category": "food"}],
        )
        reopened = VectorStore(path, model)
        for result in reopened.search("car repair", where={"category": "vehicle"}):
            print(f"{result.score:.3f}  {result.id}  {result.text}")


if __name__ == "__main__":
    main()