import importlib.util
import tempfile
import unittest

from similarity_search.vector_store import VectorStore
from tests.support import ExampleEmbeddingModel


@unittest.skipUnless(importlib.util.find_spec("chromadb"), "chromadb is not installed")
class VectorStoreTests(unittest.TestCase):
    def test_persistence_filtering_and_upsert(self):
        with tempfile.TemporaryDirectory() as path:
            store = VectorStore(path, ExampleEmbeddingModel())
            store.upsert(["one", "two"], ["automobile", "ocean"], [{"kind": "vehicle"}, {"kind": "water"}])
            reopened = VectorStore(path, ExampleEmbeddingModel())
            results = reopened.search("car", where={"kind": "vehicle"})
            self.assertEqual([result.id for result in results], ["one"])
            self.assertAlmostEqual(results[0].score, 1.0, places=5)
            reopened.upsert(["one"], ["ocean"], [{"kind": "water"}])
            self.assertEqual(reopened.search("car", where={"kind": "vehicle"}), [])
            self.assertEqual(reopened.collection.count(), 2)

    def test_empty_and_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as path:
            store = VectorStore(path, ExampleEmbeddingModel())
            self.assertEqual(store.search("car"), [])
            self.assertEqual(store.search(" "), [])
            with self.assertRaises(ValueError):
                store.search("car", limit=0)
            with self.assertRaises(ValueError):
                store.upsert(["one", "one"], ["car", "ocean"])
            with self.assertRaises(ValueError):
                store.upsert(["one"], ["car"], [])