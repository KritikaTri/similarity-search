import unittest

from similarity_search.hybrid import HybridSearchIndex


class HybridSearchTests(unittest.TestCase):
    def test_fuses_lexical_and_semantic_ranks(self):
        class Model:
            def encode(self, texts):
                return [[1.0, 0.0] if text in ("car", "automobile", "car manual") else [0.0, 1.0] for text in texts]

        index = HybridSearchIndex(["ocean", "automobile", "car manual"], Model())
        results = index.search("car")
        self.assertEqual(results[0].text, "car manual")
        self.assertGreater(results[0].score, results[1].score)
        self.assertEqual(len(index.search("car", limit=1)), 1)
        self.assertEqual(index.search(" "), [])
        with self.assertRaises(ValueError):
            index.search("car", limit=0)
        with self.assertRaises(ValueError):
            HybridSearchIndex([], Model(), candidate_limit=0)