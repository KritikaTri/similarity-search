# Similarity Search

A small Python library and command-line tool for ranking text documents using TF-IDF and cosine similarity. It has no runtime dependencies.

## Setup

Requires Python 3.10 or later.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Search documents

Provide a UTF-8 file with one document per line and a query:

```sh
similarity-search examples/documents.txt "document search" --top-k 3
```

Each result displays its similarity score, one-based line number, and text. Documents with no matching terms are omitted. An empty query or a query with no known terms returns no matches.

## Python API

```python
from similarity_search import SearchIndex, cosine_similarity

print(cosine_similarity([1, 0], [1, 1]))  # approximately 0.7071

index = SearchIndex(["red apple", "blue ocean", "apple pie"])
for result in index.search("apple", limit=2):
    print(result.index, result.score, result.text)
```

`SearchResult.index` is zero-based. Ties are returned in their original document order. Vectors must have equal dimensions and finite values; the similarity of a zero vector is defined as zero.

## How it works

Cosine similarity is the dot product divided by the product of the vector lengths:

```text
cosine(a, b) = (a . b) / (||a|| * ||b||)
```

For text, words are case-folded and tokenized using Unicode word characters. Term frequency is the number of occurrences in a document; inverse document frequency is `log((1 + document_count) / (1 + document_frequency)) + 1`. The query is weighted using the same vocabulary and IDF as the documents, then ranked by cosine similarity.

This is lexical search, not semantic embedding search: it matches shared words rather than their meaning. The index stores dense vectors in memory, so it is best suited to small document collections.

## Tests

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```