import unittest

from similarity_search.semantic import SemanticSearchIndex
from tests.support import ExampleEmbeddingModel


class SemanticSearchTests(unittest.TestCase):
    def test_ranking_and_document_embeddings_are_reused(self):
        model = ExampleEmbeddingModel()
        index = SemanticSearchIndex(["ocean", "automobile"], model)
        results = index.search("car", limit=1)
        self.assertEqual([(result.index, result.text) for result in results], [(1, "automobile")])
        self.assertAlmostEqual(results[0].score, 1.0)
        index.search("car")
        self.assertEqual(model.calls, [["ocean", "automobile"], ["car"], ["car"]])

    def test_empty_query_documents_and_invalid_limit(self):
        model = ExampleEmbeddingModel()
        self.assertEqual(SemanticSearchIndex([], model).search("car"), [])
        index = SemanticSearchIndex(["ocean"], model)
        self.assertEqual(index.search("  "), [])
        with self.assertRaises(ValueError):
            index.search("car", limit=0)

    def test_model_must_return_a_vector_per_document(self):
        class InvalidModel:
            def encode(self, texts):
                return []

        with self.assertRaises(ValueError):
            SemanticSearchIndex(["car"], InvalidModel())