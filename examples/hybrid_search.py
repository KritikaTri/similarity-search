"""Compare lexical, semantic, and fused search rankings."""

from similarity_search.hybrid import HybridSearchIndex


def main():
    documents = [
        "A mechanic repairs an automobile engine.",
        "A car manual explains maintenance.",
        "A chef prepares dinner in a restaurant.",
    ]
    index = HybridSearchIndex(documents)
    for name, search in (("TF-IDF", index.lexical), ("Semantic", index.semantic), ("Hybrid", index)):
        print(f"\n{name} results for: car repair")
        for result in search.search("car repair", limit=3):
            print(f"  {result.score:.4f}  {result.text}")


if __name__ == "__main__":
    main()