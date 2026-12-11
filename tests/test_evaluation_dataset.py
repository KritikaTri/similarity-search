import json
from pathlib import Path
import unittest


class EvaluationDatasetTests(unittest.TestCase):
    def test_dataset_size_ids_and_relevance_labels(self):
        dataset_path = Path(__file__).parents[1] / "evaluation" / "search_dataset.json"
        dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
        documents = dataset["documents"]
        queries = dataset["queries"]
        document_ids = {document["id"] for document in documents}

        self.assertEqual(len(documents), 36)
        self.assertEqual(len(queries), 18)
        self.assertEqual(len(document_ids), len(documents))
        self.assertEqual(len({query["id"] for query in queries}), len(queries))
        for query in queries:
            self.assertTrue(query["text"].strip())
            self.assertTrue(query["relevant_document_ids"])
            self.assertLessEqual(set(query["relevant_document_ids"]), document_ids)


if __name__ == "__main__":
    unittest.main()