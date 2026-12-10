"""Compare exact cosine search with approximate HNSW search."""

from similarity_search.ann import ANNSearchIndex
from similarity_search.semantic import SemanticSearchIndex


def main():
    documents = [
        "A mechanic repairs an automobile engine.",
        "A chef prepares dinner in a restaurant.",
        "A bicycle is parked outside the library.",
    ]
    exact = SemanticSearchIndex(documents)
    approximate = ANNSearchIndex(documents, model=exact.model)
    for name, index in (("Exact", exact), ("HNSW", approximate)):
        print(f"\n{name} results for: car repair")
        for result in index.search("car repair", limit=3):
            print(f"  {result.score:.3f}  {result.text}")


if __name__ == "__main__":
    main()