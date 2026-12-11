import importlib.util
import math
import unittest

from similarity_search.ann import ANNSearchIndex
from tests.support import ExampleEmbeddingModel


@unittest.skipUnless(importlib.util.find_spec("hnswlib"), "hnswlib is not installed")
class ANNSearchTests(unittest.TestCase):
    def test_ranking_and_limit(self):
        index = ANNSearchIndex(["ocean", "automobile"], ExampleEmbeddingModel())
        results = index.search("car", limit=10)
        self.assertEqual([result.index for result in results], [1, 0])
        self.assertAlmostEqual(results[0].score, 1.0, places=5)
        self.assertEqual(len(index.search("car", limit=1)), 1)

    def test_empty_and_invalid_inputs(self):
        model = ExampleEmbeddingModel()
        self.assertEqual(ANNSearchIndex([], model).search("car"), [])
        index = ANNSearchIndex(["ocean"], model)
        self.assertEqual(index.search(" "), [])
        with self.assertRaises(ValueError):
            index.search("car", limit=0)
        with self.assertRaises(ValueError):
            ANNSearchIndex(["ocean"], model, ef_search=0)
        with self.assertRaises(ValueError):
            ANNSearchIndex(["ocean"], model, max_connections=1)

    def test_configurable_hnsw_connections(self):
        index = ANNSearchIndex(["ocean", "automobile"], ExampleEmbeddingModel(), max_connections=8)
        self.assertEqual(index._index.M, 8)
        self.assertEqual(index.search("car", limit=1)[0].text, "automobile")

    def test_rejects_zero_and_nonfinite_embeddings(self):
        class InvalidModel:
            def __init__(self, vector):
                self.vector = vector

            def encode(self, texts):
                return [self.vector for text in texts]

        for vector in ([0.0, 0.0], [math.nan, 1.0]):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                ANNSearchIndex(["car"], InvalidModel(vector))