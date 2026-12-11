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
        "rankings": rankings,
    }


def exact_neighbor_recall(approximate_rankings, exact_rankings):
    """Average per-query overlap with the exact top-k neighbor set."""
    if not exact_rankings or len(approximate_rankings) != len(exact_rankings):
        raise ValueError("provide matching nonempty lists of query rankings")
    if any(not ranking for ranking in exact_rankings):
        raise ValueError("exact neighbor rankings must not be empty")
    return statistics.fmean(
        len(set(approximate) & set(exact)) / len(set(exact))
        for approximate, exact in zip(approximate_rankings, exact_rankings)
    )


def run_experiments(texts, document_ids, queries, k, repeats):
    model_names = [
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/paraphrase-MiniLM-L3-v2",
    ]
    print(f"Dataset: {len(texts)} documents, {len(queries)} queries; k={k}; repeats={repeats}")
    print("Query latencies include encoding; model loading and index construction are excluded.")
    print("Exact-neighbor recall is top-k set overlap with exhaustive cosine search, not labeled recall.")

    for model_name in model_names:
        print(f"\n## Bi-encoder: {model_name}", flush=True)
        model = SentenceTransformer(model_name)
        exact_index = SemanticSearchIndex(texts, model)
        exact_scores = evaluate(exact_index, queries, document_ids, k, repeats)
        print("| Method | MRR@k | Labeled recall@k | nDCG@k | Latency (ms/query) |")
        print("| --- | ---: | ---: | ---: | ---: |")
        print(
            f"| Exact semantic | {exact_scores['mrr']:.3f} | {exact_scores['recall']:.3f} "
            f"| {exact_scores['ndcg']:.3f} | {exact_scores['latency_ms']:.2f} |"
        )

        if model_name == model_names[0]:
            print("\n### HNSW parameter sweep")
            print("| M | ef_search | Exact-neighbor recall@k | Labeled recall@k | MRR@k | Latency (ms/query) |")
            print("| ---: | ---: | ---: | ---: | ---: | ---: |")
            for max_connections in (4, 8, 16):
                for ef_search in (5, 10, 50):
                    index = ANNSearchIndex(
                        texts, model, ef_search=ef_search, max_connections=max_connections,
                    )
                    scores = evaluate(index, queries, document_ids, k, repeats)
                    neighbor_recall = exact_neighbor_recall(scores["rankings"], exact_scores["rankings"])
                    print(
                        f"| {max_connections} | {ef_search} | {neighbor_recall:.3f} "
                        f"| {scores['recall']:.3f} | {scores['mrr']:.3f} | {scores['latency_ms']:.2f} |",
                        flush=True,
                    )

            print("\n### Hybrid RRF parameter sweep")
            print("| rank_constant | MRR@k | Labeled recall@k | nDCG@k | Latency (ms/query) |")
            print("| ---: | ---: | ---: | ---: | ---: |")
            for rank_constant in (0, 10, 30, 60, 100):
                hybrid = HybridSearchIndex(texts, semantic_index=exact_index, rank_constant=rank_constant)
                scores = evaluate(hybrid, queries, document_ids, k, repeats)
                print(
                    f"| {rank_constant} | {scores['mrr']:.3f} | {scores['recall']:.3f} "
                    f"| {scores['ndcg']:.3f} | {scores['latency_ms']:.2f} |",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description="Ablate search methods on the labeled mini dataset.")
    parser.add_argument("--dataset", type=Path, default=Path("evaluation/search_dataset.json"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--experiments", action="store_true", help="run HNSW, RRF, and bi-encoder sweeps")
    args = parser.parse_args()
    if args.k < 1 or args.repeats < 1:
        parser.error("--k and --repeats must be positive integers")

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    documents = dataset["documents"]
    queries = dataset["queries"]
    texts = [document["text"] for document in documents]
    document_ids = [document["id"] for document in documents]

    if args.experiments:
        run_experiments(texts, document_ids, queries, args.k, args.repeats)
        return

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