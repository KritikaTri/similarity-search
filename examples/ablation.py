"""Compare search methods on the labeled evaluation dataset."""

import argparse
import json
from pathlib import Path
import statistics
import time

from sentence_transformers import CrossEncoder, SentenceTransformer

from similarity_search import SearchIndex
from similarity_search.ann import ANNSearchIndex
from similarity_search.hybrid import HybridSearchIndex
from similarity_search.metrics import mean_reciprocal_rank, ndcg_at_k, recall_at_k
from similarity_search.rerank import RerankedSearch
from similarity_search.semantic import SemanticSearchIndex


def evaluate(index, queries, document_ids, k, repeats):
    rankings = []
    query_latencies = []

    index.search(queries[0]["text"], limit=k)
    for query in queries:
        elapsed_runs = []
        results = []
        for _ in range(repeats):
            started = time.perf_counter()
            results = index.search(query["text"], limit=k)
            elapsed_runs.append(time.perf_counter() - started)
        rankings.append([document_ids[result.index] for result in results])
        query_latencies.append(statistics.fmean(elapsed_runs))

    relevant_by_query = [query["relevant_document_ids"] for query in queries]
    return {
        "mrr": mean_reciprocal_rank(rankings, relevant_by_query),
        "recall": statistics.fmean(
            recall_at_k(ranking, relevant, k)
            for ranking, relevant in zip(rankings, relevant_by_query)
        ),
        "ndcg": statistics.fmean(
            ndcg_at_k(ranking, relevant, k)
            for ranking, relevant in zip(rankings, relevant_by_query)
        ),
        "latency_ms": statistics.fmean(query_latencies) * 1000,
    }


def main():
    parser = argparse.ArgumentParser(description="Ablate search methods on the labeled mini dataset.")
    parser.add_argument("--dataset", type=Path, default=Path("evaluation/search_dataset.json"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.k < 1 or args.repeats < 1:
        parser.error("--k and --repeats must be positive integers")

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    documents = dataset["documents"]
    queries = dataset["queries"]
    texts = [document["text"] for document in documents]
    document_ids = [document["id"] for document in documents]

    embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    hybrid = HybridSearchIndex(texts, model=embedding_model)
    methods = [
        ("TF-IDF", SearchIndex(texts)),
        ("Semantic", SemanticSearchIndex(texts, embedding_model)),
        ("ANN (HNSW)", ANNSearchIndex(texts, embedding_model)),
        ("Hybrid (RRF)", hybrid),
        ("Hybrid + rerank", RerankedSearch(hybrid, reranker_model)),
    ]

    print(f"Dataset: {len(documents)} documents, {len(queries)} queries; k={args.k}; repeats={args.repeats}")
    print("Index/model loading excluded; latency is warmed mean query time.")
    print("| Method | MRR@k | Recall@k | nDCG@k | Latency (ms/query) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, index in methods:
        scores = evaluate(index, queries, document_ids, args.k, args.repeats)
        print(
            f"| {name} | {scores['mrr']:.3f} | {scores['recall']:.3f} "
            f"| {scores['ndcg']:.3f} | {scores['latency_ms']:.2f} |"
        )


if __name__ == "__main__":
    main()