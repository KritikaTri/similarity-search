import math
import unittest

from similarity_search.metrics import mean_reciprocal_rank, ndcg_at_k, recall_at_k


class RetrievalMetricTests(unittest.TestCase):
    def test_recall_at_k_counts_relevant_documents_found(self):
        retrieved = ["a", "noise", "b"]
        relevant = {"a", "b", "c"}
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 2), 1 / 3)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 3), 2 / 3)

    def test_recall_at_k_handles_no_hits_and_duplicate_results(self):
        self.assertEqual(recall_at_k(["x", "x"], {"a", "b"}, 2), 0.0)
        self.assertEqual(recall_at_k(["a", "a"], {"a", "b"}, 2), 0.5)

    def test_mean_reciprocal_rank_averages_first_relevant_positions(self):
        rankings = [["noise", "a"], ["b", "noise"], ["noise"]]
        relevant = [{"a"}, {"b"}, {"c"}]
        self.assertAlmostEqual(mean_reciprocal_rank(rankings, relevant), (0.5 + 1.0 + 0.0) / 3)

    def test_ndcg_at_k_matches_discounted_gain_formula(self):
        expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
        self.assertAlmostEqual(ndcg_at_k(["noise", "a", "b"], {"a", "b"}, 3), expected)

    def test_ndcg_at_k_is_one_for_ideal_order_and_respects_cutoff(self):
        self.assertAlmostEqual(ndcg_at_k(["a", "b", "noise"], {"a", "b"}, 3), 1.0)
        self.assertAlmostEqual(ndcg_at_k(["noise", "a"], {"a"}, 1), 0.0)

    def test_ndcg_does_not_count_duplicate_relevant_documents_twice(self):
        expected = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
        self.assertAlmostEqual(ndcg_at_k(["a", "a", "b"], {"a", "b"}, 3), expected)

    def test_invalid_cutoff_and_empty_relevance_are_rejected(self):
        for metric in (recall_at_k, ndcg_at_k):
            with self.subTest(metric=metric.__name__), self.assertRaises(ValueError):
                metric([], {"a"}, 0)
            with self.subTest(metric=metric.__name__), self.assertRaises(ValueError):
                metric([], set(), 1)

    def test_mrr_requires_matching_nonempty_query_sets(self):
        with self.assertRaises(ValueError):
            mean_reciprocal_rank([], [])
        with self.assertRaises(ValueError):
            mean_reciprocal_rank([["a"]], [])
        with self.assertRaises(ValueError):
            mean_reciprocal_rank([["a"]], [set()])


if __name__ == "__main__":
    unittest.main()