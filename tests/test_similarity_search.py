import math
import unittest

from similarity_search import SearchIndex, cosine_similarity
from similarity_search.semantic import SemanticSearchIndex


class CosineSimilarityTests(unittest.TestCase):
    def test_identical_orthogonal_and_opposite_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1, 2], [1, 2]), 1.0)
        self.assertEqual(cosine_similarity([1, 0], [0, 1]), 0.0)
        self.assertEqual(cosine_similarity([1, 0], [-1, 0]), -1.0)

    def test_zero_and_empty_vectors(self):
        self.assertEqual(cosine_similarity([0, 0], [1, 1]), 0.0)
        self.assertEqual(cosine_similarity([], []), 0.0)

    def test_dimension_mismatch_and_nonfinite_values(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1], [1, 2])
        for value in (math.inf, -math.inf, math.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                cosine_similarity([value], [1])


class SearchIndexTests(unittest.TestCase):
    def setUp(self):
        self.index = SearchIndex(["Red apple apple", "Blue ocean", "Green apple"])

    def test_ranking_and_limit(self):
        results = self.index.search("red apple", limit=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].index, 0)
        self.assertGreater(results[0].score, 0)

    def test_case_punctuation_and_ties(self):
        index = SearchIndex(["APPLE!", "apple", "pear"])
        self.assertEqual([result.index for result in index.search("Apple?")], [0, 1])

    def test_no_matches_and_empty_documents(self):
        self.assertEqual(self.index.search("unknown"), [])
        self.assertEqual(self.index.search(""), [])
        self.assertEqual(SearchIndex([]).search("apple"), [])
        self.assertEqual(SearchIndex([""]).search("apple"), [])

    def test_invalid_limit(self):
        with self.assertRaises(ValueError):
            self.index.search("apple", limit=0)


class ExampleEmbeddingModel:
    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        vectors = {"car": [1.0, 0.0], "automobile": [1.0, 0.0], "ocean": [0.0, 1.0]}
        return [vectors[text] for text in texts]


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


if __name__ == "__main__":
    unittest.main()