import importlib.util
import unittest

from similarity_search import SearchResult


@unittest.skipUnless(importlib.util.find_spec("sentence_transformers"), "sentence-transformers is not installed")
class AblationTests(unittest.TestCase):
    def test_exact_neighbor_recall_uses_top_k_set_overlap(self):
        from examples.ablation import exact_neighbor_recall

        approximate = [["a", "x"], ["d", "c"]]
        exact = [["a", "b"], ["c", "d"]]
        self.assertEqual(exact_neighbor_recall(approximate, exact), 0.75)
        self.assertEqual(exact_neighbor_recall([["a", "a"]], [["a", "b"]]), 0.5)

    def test_exact_neighbor_recall_rejects_missing_rankings(self):
        from examples.ablation import exact_neighbor_recall

        for approximate, exact in (([], []), ([[]], []), ([[]], [[]])):
            with self.subTest(approximate=approximate, exact=exact), self.assertRaises(ValueError):
                exact_neighbor_recall(approximate, exact)

    def test_evaluate_maps_indexes_to_ids_and_computes_metrics(self):
        from examples.ablation import evaluate

        class Index:
            def search(self, query, limit):
                return [SearchResult(1, "beta", 1.0), SearchResult(0, "alpha", 0.5)][:limit]

        queries = [{"text": "query", "relevant_document_ids": ["b"]}]
        scores = evaluate(Index(), queries, ["a", "b"], 2, 1)
        self.assertEqual(scores["rankings"], [["b", "a"]])
        self.assertEqual(scores["mrr"], 1.0)
        self.assertEqual(scores["recall"], 1.0)
        self.assertEqual(scores["ndcg"], 1.0)


if __name__ == "__main__":
    unittest.main()