"""Query scoring and deterministic candidate ranking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.model import CATEGORIES

from .index import RetrievalIndex
from .models import CandidateRecord
from .query import CategoryQuery


@dataclass(frozen=True)
class RetrievalResult:
    record: CandidateRecord
    match_score: float
    requested_probabilities: dict[str, float]
    full_probabilities: dict[str, float]

    def to_dict(self) -> dict:
        return {
            "character_id": self.record.character_id,
            "symbol": self.record.symbol,
            "split": self.record.split,
            "match_score": float(self.match_score),
            "requested_probabilities": {
                key: float(value)
                for key, value in self.requested_probabilities.items()
            },
            "full_probabilities": {
                key: float(value)
                for key, value in self.full_probabilities.items()
            },
            "graph_count": self.record.graph_count,
            "ids_variants": [
                variant.to_dict() for variant in self.record.ids_variants
            ],
        }


def score_query(probabilities: np.ndarray, query: CategoryQuery) -> np.ndarray:
    """S_positive(c, Q): mean predicted probability over requested categories."""
    query_indices = list(query.indices)
    if not query_indices:
        raise ValueError("Query has no categories.")
    return np.asarray(probabilities[:, query_indices], dtype=np.float64).mean(axis=1)


def rank_indices(
    index: RetrievalIndex,
    query: CategoryQuery,
    candidate_mask: np.ndarray | None = None,
) -> tuple[list[int], np.ndarray]:
    scores = score_query(index.probabilities, query)
    if candidate_mask is None:
        eligible = np.arange(index.candidate_count)
    else:
        mask = np.asarray(candidate_mask, dtype=bool)
        if mask.shape != (index.candidate_count,):
            raise ValueError(
                f"Candidate mask shape {mask.shape} does not match index size "
                f"{index.candidate_count}."
            )
        eligible = np.flatnonzero(mask)

    if eligible.size == 0:
        return [], scores

    # Descending score, then character_id ascending for deterministic ties.
    ordered = sorted(
        (int(position) for position in eligible),
        key=lambda position: (
            -float(scores[position]),
            index.records[position].character_id,
        ),
    )
    return ordered, scores


def search(
    index: RetrievalIndex,
    query: CategoryQuery,
    top_k: int = 10,
    candidate_mask: np.ndarray | None = None,
) -> list[RetrievalResult]:
    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    ordered, scores = rank_indices(index, query, candidate_mask=candidate_mask)
    if not ordered:
        return []

    results: list[RetrievalResult] = []
    for position in ordered[:top_k]:
        record = index.records[position]
        requested = {
            category: float(index.probabilities[position, category_index])
            for category, category_index in zip(query.categories, query.indices)
        }
        full = {
            category: float(index.probabilities[position, category_index])
            for category_index, category in enumerate(CATEGORIES)
        }
        results.append(
            RetrievalResult(
                record=record,
                match_score=float(scores[position]),
                requested_probabilities=requested,
                full_probabilities=full,
            )
        )
    return results
