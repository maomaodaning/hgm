"""Additional retrieval-quality diagnostics against pseudo-labels.

These metrics are auxiliary. They never participate in ranking and they are
not evidence of linguistic correctness because the labels were produced by an
automatic model.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .index import RetrievalIndex
from .query import CategoryQuery
from .retriever import rank_indices


def precision_at_k(relevant: Sequence[int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive.")
    values = np.asarray(relevant, dtype=np.float64)[:k]
    if values.size == 0:
        return 0.0
    return float(values.sum() / k)


def recall_at_k(relevant: Sequence[int], total_relevant: int, k: int) -> float | None:
    if k <= 0:
        raise ValueError("k must be positive.")
    if total_relevant <= 0:
        return None
    values = np.asarray(relevant, dtype=np.float64)[:k]
    return float(values.sum() / total_relevant)


def ndcg_at_k(graded: Sequence[float], k: int) -> float | None:
    if k <= 0:
        raise ValueError("k must be positive.")
    values = np.asarray(graded, dtype=np.float64)
    if values.size == 0:
        return None

    gains = np.power(2.0, values) - 1.0
    discounts = 1.0 / np.log2(np.arange(2, values.size + 2))
    dcg = float(np.sum(gains[:k] * discounts[:k]))

    ideal = np.sort(graded)[::-1][:k]
    ideal_gains = np.power(2.0, ideal) - 1.0
    ideal_discounts = 1.0 / np.log2(np.arange(2, ideal.size + 2))
    idcg = float(np.sum(ideal_gains * ideal_discounts))
    if idcg == 0.0:
        return None
    return dcg / idcg


def evaluate_query(
    index: RetrievalIndex,
    query: CategoryQuery,
    split: str = "test",
    k: int = 10,
) -> dict[str, Any]:
    """Evaluate one query using pseudo-label relevance.

    Binary relevance is strict: a candidate is relevant when *all* requested
    categories are positive in its label vector. NDCG uses graded relevance
    equal to the fraction of requested categories present.
    """
    if not index.has_labels:
        raise ValueError("Index has no label matrix; retrieval quality cannot be evaluated.")

    if split not in ("all", "train", "val", "test"):
        raise ValueError(f"Unknown split {split!r}.")

    mask = None if split == "all" else index.split_mask(split)
    ordered, scores = rank_indices(index, query, candidate_mask=mask)
    if not ordered:
        return {
            "query": query.text,
            "split": split,
            "k": k,
            "pool_size": 0,
            "precision_at_k": None,
            "recall_at_k": None,
            "ndcg_at_k": None,
            "total_relevant": 0,
        }

    pool_size = len(ordered)
    effective_k = min(k, pool_size)
    labels = index.labels[np.asarray(ordered, dtype=np.int64)]
    query_indices = np.asarray(query.indices, dtype=np.int64)
    hits = labels[:, query_indices]
    strict = (hits.sum(axis=1) == len(query_indices)).astype(np.int32)
    graded = hits.mean(axis=1)

    precision = precision_at_k(strict, effective_k)
    total_relevant = int(strict.sum())
    recall = recall_at_k(strict, total_relevant, effective_k)
    ndcg = ndcg_at_k(graded, effective_k)

    top = []
    for rank, position in enumerate(ordered[:effective_k], start=1):
        record = index.records[position]
        top.append(
            {
                "rank": rank,
                "character_id": record.character_id,
                "symbol": record.symbol,
                "split": record.split,
                "score": float(scores[position]),
                "strict_relevant": bool(strict[rank - 1]),
                "graded_relevance": float(graded[rank - 1]),
                "requested_label_values": {
                    category: int(labels[rank - 1, category_index])
                    for category, category_index in zip(query.categories, query.indices)
                },
            }
        )

    return {
        "query": query.text,
        "split": split,
        "k": effective_k,
        "pool_size": pool_size,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "ndcg_at_k": ndcg,
        "total_relevant": total_relevant,
        "mean_graded_relevance_at_k": float(np.mean(graded[:effective_k])),
        "top_k": top,
        "relevance_definition": (
            "strict binary = all requested categories positive; "
            "NDCG graded = fraction of requested categories positive"
        ),
    }


def evaluate_queries(
    index: RetrievalIndex,
    queries: Sequence[CategoryQuery],
    split: str = "test",
    k: int = 10,
) -> dict[str, Any]:
    results = [evaluate_query(index, query, split=split, k=k) for query in queries]
    return {
        "split": split,
        "k": k,
        "catalog_candidates": index.candidate_count,
        "checkpoint_sha256": index.checkpoint_sha256,
        "label_source": "automatic pseudo-labels from the project's semantic dataset",
        "note": (
            "Precision@K, Recall@K and NDCG@K are auxiliary diagnostics only. "
            "They do not establish linguistic correctness."
        ),
        "queries": results,
    }
