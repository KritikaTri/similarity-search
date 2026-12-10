import importlib.util
import math
import tempfile
import unittest

from similarity_search import SearchIndex, SearchResult, cosine_similarity
from similarity_search.semantic import SemanticSearchIndex
from similarity_search.ann import ANNSearchIndex
from similarity_search.hybrid import HybridSearchIndex
from similarity_search.rerank import RerankedSearch
from similarity_search.pipeline import SearchPipeline
from similarity_search.vector_store import VectorStore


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

    def test_rejects_zero_and_nonfinite_embeddings(self):
        class InvalidModel:
            def __init__(self, vector):
                self.vector = vector

            def encode(self, texts):
                return [self.vector for text in texts]

        for vector in ([0.0, 0.0], [math.nan, 1.0]):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                ANNSearchIndex(["car"], InvalidModel(vector))


@unittest.skipUnless(importlib.util.find_spec("chromadb"), "chromadb is not installed")
class VectorStoreTests(unittest.TestCase):
    def test_persistence_filtering_and_upsert(self):
        with tempfile.TemporaryDirectory() as path:
            store = VectorStore(path, ExampleEmbeddingModel())
            store.upsert(["one", "two"], ["automobile", "ocean"], [{"kind": "vehicle"}, {"kind": "water"}])
            reopened = VectorStore(path, ExampleEmbeddingModel())
            results = reopened.search("car", where={"kind": "vehicle"})
            self.assertEqual([result.id for result in results], ["one"])
            self.assertAlmostEqual(results[0].score, 1.0, places=5)
            reopened.upsert(["one"], ["ocean"], [{"kind": "water"}])
            self.assertEqual(reopened.search("car", where={"kind": "vehicle"}), [])
            self.assertEqual(reopened.collection.count(), 2)

    def test_empty_and_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as path:
            store = VectorStore(path, ExampleEmbeddingModel())
            self.assertEqual(store.search("car"), [])
            self.assertEqual(store.search(" "), [])
            with self.assertRaises(ValueError):
                store.search("car", limit=0)
            with self.assertRaises(ValueError):
                store.upsert(["one", "one"], ["car", "ocean"])
            with self.assertRaises(ValueError):
                store.upsert(["one"], ["car"], [])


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


if __name__ == "__main__":
    unittest.main()