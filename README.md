# Similarity Search

A small Python library and command-line tool for ranking text documents using TF-IDF, embeddings, and cosine similarity. The basic TF-IDF search has no runtime dependencies; semantic search is optional.

## Project Map

| Topic | Implementation | Example | Tests |
| --- | --- | --- | --- |
| Cosine similarity and TF-IDF | [Core search](src/similarity_search/__init__.py) | [CLI](src/similarity_search/__main__.py) | [Core tests](tests/test_similarity_search.py) |
| Semantic search | [Semantic index](src/similarity_search/semantic.py) | [Semantic example](examples/semantic_search.py) | [Semantic tests](tests/test_semantic.py) |
| Approximate search | [HNSW index](src/similarity_search/ann.py) | [ANN example](examples/ann_search.py) | [ANN tests](tests/test_ann.py) |
| Vector database | [Chroma store](src/similarity_search/vector_store.py) | [Store example](examples/vector_store.py) | [Store tests](tests/test_vector_store.py) |
| Hybrid search | [Hybrid index](src/similarity_search/hybrid.py) | [Hybrid example](examples/hybrid_search.py) | [Hybrid tests](tests/test_hybrid.py) |
| Reranking | [Reranker](src/similarity_search/rerank.py) | [Reranking example](examples/rerank_search.py) | [Reranking tests](tests/test_rerank.py) |
| Combined workflow | [Pipeline](src/similarity_search/pipeline.py) | [Full search example](examples/full_search.py) | [Pipeline tests](tests/test_pipeline.py) |

## Architecture

```mermaid
%%{init: {"theme": "dark", "themeVariables": {"fontFamily": "Trebuchet MS", "fontSize": "15px"}}}%%
flowchart LR
    User([User]) -->|query| CLI
    File[(Text documents)] -->|one document per line| CLI

    subgraph Project[Similarity Search]
        direction TB
        CLI["Command-line interface<br/>full_search.py"]

        subgraph Pipeline[Combined search pipeline]
            direction LR
            Lexical["TF-IDF index<br/>keyword search"]
            Embeddings["Sentence Transformer<br/>document and query embeddings"]
            Chroma[("Chroma<br/>persistent vector database<br/>HNSW + cosine distance")]
            Fusion["Hybrid search<br/>reciprocal rank fusion"]
            Rerank["Cross-encoder<br/>reranking"]

            Lexical -->|keyword candidates| Fusion
            Embeddings -->|vectors| Chroma
            Chroma -->|semantic candidates| Fusion
            Fusion -->|combined candidates| Rerank
        end

        CLI -->|documents and query| Lexical
        CLI -->|documents and query| Embeddings
        CLI -->|query| Rerank

        subgraph Separate[Standalone examples]
            direction LR
            Exact["Exact semantic search<br/>cosine similarity"]
            ANN["Approximate search<br/>hnswlib / HNSW"]
        end
    end

    Rerank -->|ranked results| Results([Search results])
```

The diagram shows the combined workflow. Exact semantic search and the `hnswlib` ANN index are also available as separate examples; the combined pipeline uses Chroma's vector index instead.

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

## Semantic search

Install the optional embedding model dependencies and run the comparison:

```sh
python -m pip install -e '.[semantic]'
python examples/semantic_search.py
```

The first run downloads the `sentence-transformers/all-MiniLM-L6-v2` model and requires internet access. This model is optimized for English. The example compares TF-IDF with semantic search for a query whose words differ from a relevant document. Results depend on the embedding model; they are not guaranteed to capture every relationship.

`SemanticSearchIndex` encodes documents once, encodes each query, and ranks all documents by cosine similarity. It returns up to `limit` results, including zero or negative scores, so an application can apply its own relevance threshold. Like the TF-IDF index, this exact search is intended for small collections.

```python
from similarity_search.semantic import SemanticSearchIndex

index = SemanticSearchIndex(["A mechanic repairs an automobile.", "A chef cooks dinner."])
for result in index.search("car repair", limit=2):
    print(result.score, result.text)
```

## Approximate nearest neighbors

HNSW uses a graph to find approximate nearest neighbors without comparing every document. It trades some recall for speed on larger collections; the tiny example below is for understanding the API, not benchmarking speed.

```sh
python -m pip install -e '.[ann]'
python examples/ann_search.py
```

`ANNSearchIndex` uses `hnswlib` with cosine distance and returns similarity scores (`1 - distance`). Its `ef_search` parameter controls the search effort: higher values generally improve recall at the cost of query time. Results are approximate and may differ from exact search. The index rejects zero or nonfinite embeddings.

## Persistent vector database

Chroma persists document embeddings, text, and metadata on disk and supports metadata filters. Run the example (which uses a temporary database):

```sh
python -m pip install -e '.[vector-db]'
python examples/vector_store.py
```

Pass a persistent directory, an embedding model, and optionally a collection name to `VectorStore`. `upsert(ids, documents, metadatas)` inserts or replaces documents; `search(query, limit, where)` returns IDs, text, cosine similarity, and metadata. Use the same embedding model for all writes and queries to a collection; the store does not track model versions. See the [Chroma filter documentation](https://docs.trychroma.com/docs/querying-collections/metadata-filtering) for filter syntax.

## Hybrid search

Hybrid search combines TF-IDF keyword matches with semantic results using reciprocal rank fusion (RRF). A document receives `1 / (rank_constant + rank)` from each ranking in which it appears; higher fused scores rank first. This avoids comparing the two methods' incompatible raw scores.

```sh
python -m pip install -e '.[semantic]'
python examples/hybrid_search.py
```

`HybridSearchIndex` retrieves up to `candidate_limit` candidates from each method, or more when `limit` is larger. Its scores are RRF scores, not cosine similarities. Semantic search returns closest documents even when their relevance is low, so callers may still need a relevance threshold or a reranking step.

## Reranking

`RerankedSearch` takes an existing search index, retrieves candidates, and scores each query-document pair with a cross-encoder. This can improve relevance at additional inference cost. Scores are model outputs, not cosine similarities or guaranteed probabilities.

```sh
python -m pip install -e '.[semantic]'
python examples/rerank_search.py
```

The example combines hybrid retrieval with `cross-encoder/ms-marco-MiniLM-L-6-v2`. The first run downloads this additional English-language model. `candidate_limit` controls how many documents are considered before reranking; a relevant document omitted during retrieval cannot be recovered by the reranker.

## Combined search project

Run the end-to-end workflow on a UTF-8 file with one document per line:

```sh
python -m pip install -e '.[vector-db]'
python examples/full_search.py examples/documents.txt "document search" --top-k 3
```

The pipeline embeds and stores documents in local Chroma (which uses HNSW), retrieves semantic candidates, combines them with TF-IDF candidates using RRF, then reranks them with a cross-encoder. `--database` selects the persistent directory; the default is `.similarity-db`. Different document lists are isolated by a content hash, and documents are re-embedded on each run. Use the same embedding model for an existing collection. Both models download on first use.

`HybridSearchIndex` can accept a `semantic_index` backend whose `search` returns `SearchResult` objects with indices corresponding to the same input documents. This is how the combined pipeline connects Chroma to hybrid search.

## Tests

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

Run an individual topic with `PYTHONPATH=src python -m unittest tests.test_semantic -v`. ANN and Chroma tests are skipped unless their optional dependencies are installed.