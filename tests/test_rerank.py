import math
import unittest

from similarity_search import SearchResult
from similarity_search.rerank import RerankedSearch


class RerankedSearchTests(unittest.TestCase):
    def test_reranks_candidates_and_limits_results(self):
        class Index:
            def search(self, query, limit):
                self.limit = limit
                return [SearchResult(0, "first", 0.9), SearchResult(1, "second", 0.8)]

        class Model:
            def predict(self, pairs):
                return [0.1, 0.9]

        index = Index()
        search = RerankedSearch(index, Model(), candidate_limit=2)
        self.assertEqual(search.search("query", limit=1)[0].index, 1)
        self.assertEqual(index.limit, 2)
        self.assertEqual(search.search(" "), [])
        with self.assertRaises(ValueError):
            search.search("query", limit=0)

    def test_rejects_bad_scores_and_handles_no_candidates(self):
        class Index:
            def __init__(self, results):
                self.results = results

            def search(self, query, limit):
                return self.results

        class Model:
            def predict(self, pairs):
                return [math.nan]

        self.assertEqual(RerankedSearch(Index([]), Model()).search("query"), [])
        with self.assertRaises(ValueError):
            RerankedSearch(Index([SearchResult(0, "text", 0.5)]), Model()).search("query")