"""Search a text file with persistent hybrid search and reranking."""

import argparse
from pathlib import Path

from sentence_transformers import SentenceTransformer
from similarity_search.pipeline import SearchPipeline


def main():
    parser = argparse.ArgumentParser(description="Search documents using Chroma, TF-IDF, and reranking.")
    parser.add_argument("file", type=Path, help="UTF-8 file containing one document per line")
    parser.add_argument("query", help="search query")
    parser.add_argument("--database", default=".similarity-db", help="directory for the persistent Chroma database")
    parser.add_argument("--top-k", type=int, default=5, help="maximum number of results")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    try:
        documents = args.file.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        parser.exit(2, f"error reading {args.file}: {error}\n")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    pipeline = SearchPipeline(documents, args.database, model)
    results = pipeline.search(args.query, limit=args.top_k)
    if not results:
        print("No matching documents.")
    for result in results:
        print(f"{result.score:.4f}\t{result.index + 1}\t{result.text}")


if __name__ == "__main__":
    main()