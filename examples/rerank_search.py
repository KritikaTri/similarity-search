"""Retrieve hybrid candidates and rerank them with a cross-encoder."""

from similarity_search.hybrid import HybridSearchIndex
from similarity_search.rerank import RerankedSearch


def main():
    documents = [
        "A mechanic repairs an automobile engine.",
        "A car manual explains maintenance.",
        "A chef prepares dinner in a restaurant.",
    ]
    hybrid = HybridSearchIndex(documents)
    reranked = RerankedSearch(hybrid)
    for name, index in (("Hybrid", hybrid), ("Reranked", reranked)):
        print(f"\n{name} results for: car repair")
        for result in index.search("car repair", limit=3):
            print(f"  {result.score:.4f}  {result.text}")


if __name__ == "__main__":
    main()