"""Compare lexical and semantic search on the same small collection."""

from similarity_search import SearchIndex
from similarity_search.semantic import SemanticSearchIndex


def main():
    documents = [
        "A mechanic repairs an automobile engine.",
        "A chef prepares dinner in a restaurant.",
        "A bicycle is parked outside the library.",
    ]
    query = "car repair"
    for name, index in (
        ("TF-IDF", SearchIndex(documents)),
        ("Semantic", SemanticSearchIndex(documents)),
    ):
        print(f"\n{name} results for: {query}")
        results = index.search(query, limit=3)
        if not results:
            print("  No matches")
        for result in results:
            print(f"  {result.score:.3f}  {result.text}")


if __name__ == "__main__":
    main()