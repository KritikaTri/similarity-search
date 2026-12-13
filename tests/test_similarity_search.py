from collections import Counter
import math
import unittest

from similarity_search import SearchIndex, cosine_similarity


class CosineSimilarityTests(unittest.TestCase):
    def test_identical_orthogonal_and_opposite_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1, 2], [1, 2]), 1.0)
        self.assertEqual(cosine_similarity([1, 0], [0, 1]), 0.0)
        self.assertEqual(cosine_similarity([1, 0], [-1, 0]), -1.0)

    def test_zero_and_empty_vectors(self):
        self.assertEqual(cosine_similarity([0, 0], [1, 1]), 0.0)
        self.assertEqual(cosine_similarity([], []), 0.0)
        self.assertEqual(cosine_similarity({}, {"apple": 1.0}), 0.0)

    def test_sparse_vectors_use_shared_dimensions(self):
        self.assertAlmostEqual(
            cosine_similarity({"apple": 3.0, "pear": 4.0}, {"pear": 5.0, "plum": 12.0}),
            4 / 13,
        )

    def test_dense_and_sparse_vectors_cannot_be_mixed(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1.0, 0.0], {"apple": 1.0})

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

    def test_tfidf_vectors_store_only_present_terms(self):
        index = SearchIndex(["apple banana", "apple", "ocean"])
        self.assertEqual(index._vectors[0].keys(), {"apple", "banana"})
        self.assertLess(len(index._vectors[0]), len(index._vocabulary))
        self.assertEqual(index._vectorize(Counter({"unknown": 1})), {})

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


if __name__ == "__main__":
    unittest.main()