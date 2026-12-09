"""Command-line interface for searching a text file."""

import argparse
from pathlib import Path

from . import SearchIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Search one document per line using TF-IDF and cosine similarity.")
    parser.add_argument("file", type=Path, help="UTF-8 text file containing one document per line")
    parser.add_argument("query", help="text to search for")
    parser.add_argument("--top-k", type=int, default=5, help="maximum number of results (default: 5)")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    try:
        documents = args.file.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        parser.exit(2, f"error reading {args.file}: {error}\n")

    results = SearchIndex(documents).search(args.query, args.top_k)
    if not results:
        print("No matching documents.")
        return
    for result in results:
        print(f"{result.score:.4f}\t{result.index + 1}\t{result.text}")


if __name__ == "__main__":
    main()