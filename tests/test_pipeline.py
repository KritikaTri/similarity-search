import importlib.util
import tempfile
import unittest

from similarity_search.pipeline import SearchPipeline
from tests.support import ExampleEmbeddingModel


@unittest.skipUnless(importlib.util.find_spec("chromadb"), "chromadb is not installed")
class SearchPipelineTests(unittest.TestCase):
    def test_persistent_hybrid_reranking_and_dataset_isolation(self):
        class Reranker:
            def predict(self, pairs):
                return [2.0 if document == "automobile" else 0.0 for query, document in pairs]

        with tempfile.TemporaryDirectory() as path:
            first = SearchPipeline(["car", "automobile"], path, ExampleEmbeddingModel(), Reranker())
            self.assertEqual(first.search("car", limit=1)[0].text, "automobile")
            second = SearchPipeline(["ocean"], path, ExampleEmbeddingModel(), Reranker())
            self.assertEqual([result.text for result in second.search("car")], ["ocean"])
            reopened = SearchPipeline(["car", "automobile"], path, ExampleEmbeddingModel(), Reranker())
            self.assertEqual(reopened.search("car", limit=1)[0].text, "automobile")