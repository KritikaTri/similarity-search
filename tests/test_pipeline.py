import importlib.util
import tempfile
import unittest

from similarity_search.pipeline import SearchPipeline
from similarity_search.vector_store import VectorStore
from tests.support import ExampleEmbeddingModel


@unittest.skipUnless(importlib.util.find_spec("chromadb"), "chromadb is not installed")
class SearchPipelineTests(unittest.TestCase):
    class Reranker:
        def predict(self, pairs):
            return [0.0 for pair in pairs]

    def test_persistent_hybrid_reranking_and_namespace_isolation(self):
        class Reranker:
            def predict(self, pairs):
                return [2.0 if document == "automobile" else 0.0 for query, document in pairs]

        with tempfile.TemporaryDirectory() as path:
            first = SearchPipeline(
                ["car", "automobile"], path, ExampleEmbeddingModel(), Reranker(),
                document_ids=["car", "auto"], namespace="vehicles",
            )
            self.assertEqual(first.search("car", limit=1)[0].text, "automobile")
            second = SearchPipeline(["ocean"], path, ExampleEmbeddingModel(), Reranker(), namespace="water")
            self.assertEqual([result.text for result in second.search("car")], ["ocean"])
            reopened = SearchPipeline(
                ["car", "automobile"], path, ExampleEmbeddingModel(), Reranker(),
                document_ids=["car", "auto"], namespace="vehicles",
            )
            self.assertEqual(reopened.search("car", limit=1)[0].text, "automobile")

    def test_reuses_unchanged_embeddings_and_updates_only_changed_documents(self):
        with tempfile.TemporaryDirectory() as path:
            initial_model = ExampleEmbeddingModel()
            SearchPipeline(
                ["car", "ocean"], path, initial_model, self.Reranker(),
                document_ids=["vehicle", "water"],
            )
            self.assertEqual(initial_model.calls, [["car", "ocean"]])

            unchanged_model = ExampleEmbeddingModel()
            SearchPipeline(
                ["car", "ocean"], path, unchanged_model, self.Reranker(),
                document_ids=["vehicle", "water"],
            )
            self.assertEqual(unchanged_model.calls, [])

            changed_model = ExampleEmbeddingModel()
            SearchPipeline(
                ["car", "automobile"], path, changed_model, self.Reranker(),
                document_ids=["vehicle", "water"],
            )
            self.assertEqual(changed_model.calls, [["automobile"]])

    def test_removes_stale_documents_and_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as path:
            SearchPipeline(
                ["car", "ocean"], path, ExampleEmbeddingModel(), self.Reranker(),
                document_ids=["car", "water"],
            )
            SearchPipeline(
                ["car"], path, ExampleEmbeddingModel(), self.Reranker(),
                document_ids=["car"],
            )
            remaining = VectorStore(path, ExampleEmbeddingModel()).get_metadata({"namespace": "default"})
            self.assertEqual(set(remaining), {"default:car"})
            with self.assertRaises(ValueError):
                SearchPipeline(
                    ["car", "ocean"], path, ExampleEmbeddingModel(), self.Reranker(),
                    document_ids=["same", "same"],
                )