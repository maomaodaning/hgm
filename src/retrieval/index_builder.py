"""Build a semantic index from any candidate source and scorer."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.model import CATEGORIES

from .index import (
    INDEX_VERSION,
    RANKING_DESCRIPTION,
    RANKING_NAME,
    RetrievalIndex,
    load_index,
    save_index,
)
from .models import Candidate, CandidateSource, ProgressCallback, SemanticScorer


def build_index(
    candidates: Sequence[Candidate],
    scorer: SemanticScorer,
    source: CandidateSource,
    checkpoint: dict[str, Any],
    output_dir: str | Path,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Score all candidates once, persist the index, and return its manifest."""
    if not candidates:
        raise ValueError("Cannot build an index from zero candidates.")

    character_ids = [candidate.character_id for candidate in candidates]
    if len(set(character_ids)) != len(character_ids):
        raise ValueError("Candidate list contains duplicate character_id values.")

    started = time.perf_counter()
    probabilities = scorer.score(candidates, progress=progress)
    score_seconds = time.perf_counter() - started

    probabilities = np.asarray(probabilities, dtype=np.float32)
    expected_shape = (len(candidates), len(CATEGORIES))
    if probabilities.shape != expected_shape:
        raise ValueError(
            f"Scorer returned shape {probabilities.shape}; expected {expected_shape}."
        )

    labels = np.zeros(expected_shape, dtype=np.uint8)
    graph_count = 0
    for index, candidate in enumerate(candidates):
        if candidate.label_vector is not None:
            vector = np.asarray(candidate.label_vector, dtype=np.float32).reshape(-1)
            if vector.shape != (len(CATEGORIES),):
                raise ValueError(
                    f"Candidate {candidate.character_id} has a malformed label vector."
                )
            labels[index] = (vector > 0.5).astype(np.uint8)
        graph_count += candidate.graph_count

    records = [candidate.to_record() for candidate in candidates]
    source_description = source.describe()
    source_fingerprint = source.fingerprint()

    manifest = {
        "index_version": INDEX_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "categories": list(CATEGORIES),
        "ranking": {
            "name": RANKING_NAME,
            "description": RANKING_DESCRIPTION,
        },
        "scorer": scorer.describe(),
        "source": {
            "description": source_description,
            "fingerprint": source_fingerprint,
        },
        "checkpoint": checkpoint,
        "num_candidates": len(candidates),
        "num_graphs": graph_count,
        "num_categories": len(CATEGORIES),
        "build_seconds": round(score_seconds, 3),
        "candidates": [record.to_dict() for record in records],
    }

    save_info = save_index(output_dir, manifest, probabilities, labels)

    # Reload through the public path so a broken index fails before reporting success.
    index = load_index(output_dir, checkpoint_path=checkpoint["path"], verify=True)
    if index.candidate_count != len(candidates):
        raise RuntimeError("Saved index candidate count does not match the source.")
    return {
        "manifest": manifest,
        "index": index,
        "score_seconds": score_seconds,
        "index_bytes": save_info["index_bytes"],
    }


def build_existing_catalog_index(
    source: CandidateSource,
    scorer: SemanticScorer,
    checkpoint: dict[str, Any],
    output_dir: str | Path,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Convenience wrapper that loads candidates from an existing-catalog source."""
    candidates = source.load()
    return build_index(
        candidates=candidates,
        scorer=scorer,
        source=source,
        checkpoint=checkpoint,
        output_dir=output_dir,
        progress=progress,
    )
