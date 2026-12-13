# Similarity Search

A Python search system demonstrating cosine similarity, keyword and semantic retrieval, approximate nearest neighbors, hybrid ranking, and reranking.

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

        subgraph Separate[Standalone search methods]
            direction LR
            Exact["Exact semantic search<br/>cosine similarity"]
            ANN["Approximate search<br/>hnswlib / HNSW"]
        end
    end

    Rerank -->|ranked results| Results([Search results])
```

## Results

Measured on the 36-document, 18-query evaluation dataset at `k=5`, averaged over three warmed runs. Query latency includes embedding time but excludes model and index setup.

| Method | MRR@5 | Recall@5 | nDCG@5 | Latency (ms/query) |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF | 0.719 | 0.833 | 0.747 | 1.23 |
| Semantic | 0.815 | 1.000 | 0.862 | 14.30 |
| ANN (HNSW) | 0.815 | 1.000 | 0.862 | 4.58 |
| Hybrid (RRF) | 0.796 | 0.889 | 0.820 | 11.21 |
| Hybrid + rerank | 0.796 | 0.889 | 0.820 | 29.08 |

These are preliminary results on a small corpus; latency is machine- and run-dependent and does not demonstrate large-scale performance.

## [How It Works](src/similarity_search/__init__.py)

- [Cosine similarity](src/similarity_search/__init__.py) compares vector direction using a normalized dot product; it is the similarity measure used by the vector-based approaches.
- [TF-IDF search](src/similarity_search/__init__.py) stores only present token weights in sparse maps and ranks documents by cosine similarity for exact keyword retrieval.
- [Semantic search](src/similarity_search/semantic.py) uses Sentence Transformer embeddings so related phrases can match without sharing exact words.
- [Approximate nearest-neighbor search](src/similarity_search/ann.py) uses an HNSW graph through `hnswlib` to find close embedding vectors without an exhaustive scan.
- [Vector storage](src/similarity_search/vector_store.py) persists embeddings and metadata in Chroma and supports cosine search and metadata filtering.
- [Hybrid search](src/similarity_search/hybrid.py) combines keyword and semantic rankings using reciprocal rank fusion rather than comparing their different score scales.
- [Reranking](src/similarity_search/rerank.py) scores query-document pairs with a cross-encoder to improve the ordering of retrieved candidates.

## How to Set Up

Requires Python 3.10 or later. From the project directory, create and activate a virtual environment, then install the project and optional search dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[semantic,ann,vector-db]"
```

On Windows, activate the environment with `.venv\Scripts\activate`.

Run the combined search pipeline:

```sh
python examples/full_search.py examples/documents.txt "document search" --top-k 3
```

The first run downloads the embedding and reranking models. The vector database is stored locally in `.similarity-db` by default; pass `--database` to use another directory.