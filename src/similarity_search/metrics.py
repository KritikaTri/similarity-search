"""Information-retrieval metrics for ranked document IDs."""

from collections.abc import Iterable, Sequence
from typing import Hashable
import math


def _relevance_set(relevant_ids: Iterable[Hashable]) -> set[Hashable]:
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("each query must have at least one relevant document")
    return relevant


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")


def recall_at_k(
    retrieved_ids: Sequence[Hashable], relevant_ids: Iterable[Hashable], k: int
) -> float:
    """Return the fraction of relevant documents found in the first k results."""
    _validate_k(k)
    relevant = _relevance_set(relevant_ids)
    found = set(retrieved_ids[:k]) & relevant
    return len(found) / len(relevant)


def _reciprocal_rank(retrieved_ids: Sequence[Hashable], relevant: set[Hashable]) -> float:
    for rank, document_id in enumerate(retrieved_ids, start=1):
        if document_id in relevant:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(
    retrieved_by_query: Iterable[Sequence[Hashable]],
    relevant_by_query: Iterable[Iterable[Hashable]],
) -> float:
    """Average the reciprocal rank of the first relevant result across queries."""
    rankings = list(retrieved_by_query)
    relevance_sets = [_relevance_set(relevant_ids) for relevant_ids in relevant_by_query]
    if not rankings:
        raise ValueError("at least one query is required")
    if len(rankings) != len(relevance_sets):
        raise ValueError("provide one relevance set for each query ranking")
    reciprocal_ranks = [
        _reciprocal_rank(ranking, relevant)
        for ranking, relevant in zip(rankings, relevance_sets)
    ]
    return math.fsum(reciprocal_ranks) / len(reciprocal_ranks)


def ndcg_at_k(
    retrieved_ids: Sequence[Hashable], relevant_ids: Iterable[Hashable], k: int
) -> float:
    """Return binary normalized discounted cumulative gain at k."""
    _validate_k(k)
    relevant = _relevance_set(relevant_ids)
    seen_relevant: set[Hashable] = set()
    discounted_gain = 0.0
    for rank, document_id in enumerate(retrieved_ids[:k], start=1):
        if document_id in relevant and document_id not in seen_relevant:
            discounted_gain += 1.0 / math.log2(rank + 1)
            seen_relevant.add(document_id)

    ideal_count = min(len(relevant), k)
    ideal_gain = math.fsum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return discounted_gain / ideal_gain