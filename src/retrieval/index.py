"""Persistent semantic index with checkpoint and dataset invalidation."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.model import CATEGORIES

from .fingerprints import checkpoint_fingerprint, fingerprint_matches, resolve_path
from .models import CandidateRecord

INDEX_VERSION = 1
INDEX_FILENAME = "semantic_index.npz"
MANIFEST_FILENAME = "manifest.json"
RANKING_NAME = "positive_mean_probability"
RANKING_DESCRIPTION = (
    "S_positive(c, Q) = (1 / |Q|) * sum_{i in Q} p_i(c), "
    "where p_i(c) is the character-level mean-logits sigmoid probability."
)


class RetrievalIndexError(RuntimeError):
    """Base class for retrieval index errors."""


class IndexNotFoundError(RetrievalIndexError):
    pass


class StaleIndexError(RetrievalIndexError):
    pass


class InvalidIndexError(RetrievalIndexError):
    pass


@dataclass
class RetrievalIndex:
    manifest: dict[str, Any]
    records: list[CandidateRecord]
    probabilities: np.ndarray
    labels: np.ndarray

    def __post_init__(self) -> None:
        count = len(self.records)
        if self.probabilities.shape != (count, len(CATEGORIES)):
            raise InvalidIndexError(
                f"Probability matrix shape {self.probabilities.shape} does not "
                f"match {count} candidates and {len(CATEGORIES)} categories."
            )
        if self.labels.shape != (count, len(CATEGORIES)):
            raise InvalidIndexError(
                f"Label matrix shape {self.labels.shape} does not match "
                f"{count} candidates and {len(CATEGORIES)} categories."
            )
        character_ids = [record.character_id for record in self.records]
        if len(set(character_ids)) != count:
            raise InvalidIndexError("Index contains duplicate character_id values.")

    @property
    def candidate_count(self) -> int:
        return len(self.records)

    @property
    def has_labels(self) -> bool:
        return bool(self.manifest.get("has_labels", False))

    @property
    def checkpoint_sha256(self) -> str:
        return str(self.manifest.get("checkpoint", {}).get("sha256", ""))

    def split_mask(self, split: str) -> np.ndarray:
        if split == "all":
            return np.ones(self.candidate_count, dtype=bool)
        return np.asarray([record.split == split for record in self.records], dtype=bool)

    def character_id_to_index(self) -> dict[str, int]:
        return {
            record.character_id: index
            for index, record in enumerate(self.records)
        }


def _validate_manifest(manifest: dict[str, Any]) -> None:
    if manifest.get("index_version") != INDEX_VERSION:
        raise InvalidIndexError(
            f"Unsupported index version {manifest.get('index_version')!r}; "
            f"expected {INDEX_VERSION}."
        )
    if manifest.get("categories") != list(CATEGORIES):
        raise InvalidIndexError(
            "Index category order does not match src.model.CATEGORIES."
        )
    if manifest.get("ranking", {}).get("name") != RANKING_NAME:
        raise InvalidIndexError("Index ranking method is missing or unsupported.")
    candidates = manifest.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise InvalidIndexError("Index manifest has no candidate records.")
    if int(manifest.get("num_candidates", -1)) != len(candidates):
        raise InvalidIndexError("Index candidate count is inconsistent.")
    for item in candidates:
        if not item.get("ids_variants"):
            raise InvalidIndexError(
                f"Candidate {item.get('character_id')!r} has no IDS variants."
            )
    checkpoint = manifest.get("checkpoint")
    if not isinstance(checkpoint, dict) or not checkpoint.get("sha256"):
        raise InvalidIndexError("Index manifest has no checkpoint fingerprint.")


def save_index(
    directory: str | Path,
    manifest: dict[str, Any],
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> dict[str, Any]:
    directory = resolve_path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    probabilities = np.asarray(probabilities, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.uint8)
    if probabilities.ndim != 2:
        raise ValueError("probabilities must be a 2D matrix.")
    if labels.shape != probabilities.shape:
        raise ValueError("labels must have the same shape as probabilities.")

    manifest = dict(manifest)
    manifest["index_version"] = INDEX_VERSION
    manifest["categories"] = list(CATEGORIES)
    manifest["num_candidates"] = int(probabilities.shape[0])
    manifest["has_labels"] = True

    npz_path = directory / INDEX_FILENAME
    manifest_path = directory / MANIFEST_FILENAME
    npz_tmp = directory / f".{INDEX_FILENAME}.tmp"
    manifest_tmp = directory / f".{MANIFEST_FILENAME}.tmp"

    with npz_tmp.open("wb") as file:
        np.savez_compressed(file, probabilities=probabilities, labels=labels)
    with manifest_tmp.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)

    os.replace(npz_tmp, npz_path)
    os.replace(manifest_tmp, manifest_path)

    return {
        "directory": str(directory),
        "manifest": str(manifest_path),
        "arrays": str(npz_path),
        "index_bytes": int(npz_path.stat().st_size + manifest_path.stat().st_size),
    }


def _verify_checkpoint(manifest: dict[str, Any], checkpoint_path: str | Path | None) -> None:
    stored = manifest.get("checkpoint", {})
    target = checkpoint_path if checkpoint_path is not None else stored.get("path")
    if target is None:
        raise InvalidIndexError("Index has no checkpoint path.")
    target = resolve_path(target)
    if not target.exists():
        raise StaleIndexError(
            f"Checkpoint not found: {target}. Rebuild the index with a valid checkpoint."
        )

    current = checkpoint_fingerprint(target)
    expected_hash = str(stored.get("sha256", ""))
    if current["sha256"] != expected_hash:
        raise StaleIndexError(
            "Semantic index is stale: checkpoint content changed. "
            f"Index was built for {expected_hash[:12]}..., current checkpoint is "
            f"{current['sha256'][:12]}.... Rebuild with: "
            "python -m src.retrieval.cli build-index --force"
        )


def _verify_source_files(manifest: dict[str, Any]) -> None:
    source = manifest.get("source", {})
    fingerprint = source.get("fingerprint", {})
    files = fingerprint.get("files", {})
    if not isinstance(files, dict):
        raise InvalidIndexError("Index source fingerprint is malformed.")

    for key, expected in files.items():
        path = expected.get("path")
        if not path:
            raise InvalidIndexError(f"Source fingerprint {key!r} has no path.")
        matches, reason = fingerprint_matches(path, expected)
        if not matches:
            raise StaleIndexError(
                f"Semantic index is stale ({key}): {reason}. "
                "Rebuild with: python -m src.retrieval.cli build-index --force"
            )


def load_index(
    directory: str | Path,
    checkpoint_path: str | Path | None = None,
    verify: bool = True,
) -> RetrievalIndex:
    directory = resolve_path(directory)
    manifest_path = directory / MANIFEST_FILENAME
    arrays_path = directory / INDEX_FILENAME

    if not manifest_path.exists() or not arrays_path.exists():
        raise IndexNotFoundError(
            f"Semantic index not found in {directory}. "
            "Build it with: python -m src.retrieval.cli build-index"
        )

    try:
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
    except Exception as exc:
        raise InvalidIndexError(f"Could not read index manifest: {exc!r}") from exc

    _validate_manifest(manifest)
    if verify:
        _verify_checkpoint(manifest, checkpoint_path)
        _verify_source_files(manifest)

    try:
        with np.load(arrays_path, allow_pickle=False) as arrays:
            probabilities = np.asarray(arrays["probabilities"], dtype=np.float32)
            labels = np.asarray(arrays["labels"], dtype=np.uint8)
    except Exception as exc:
        raise InvalidIndexError(f"Could not read index arrays: {exc!r}") from exc

    records = [
        CandidateRecord.from_dict(item) for item in manifest["candidates"]
    ]
    index = RetrievalIndex(
        manifest=manifest,
        records=records,
        probabilities=probabilities,
        labels=labels,
    )
    return index
