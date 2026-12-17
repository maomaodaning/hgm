"""Existing-catalog candidate source built from the frozen semantic splits."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .fingerprints import file_fingerprint, resolve_path
from .models import Candidate, IDSVariant

CHARACTER_ID_PATTERN = re.compile(r"^U\+([0-9A-Fa-f]+)$")
SPLIT_FILENAMES = {"train": "train.pt", "val": "val.pt", "test": "test.pt"}


def character_id_to_symbol(character_id: str) -> str:
    """Convert a dataset character id such as ``U+6C34`` to ``水``."""
    match = CHARACTER_ID_PATTERN.match(character_id)
    if match:
        return chr(int(match.group(1), 16))
    if len(character_id) == 1:
        return character_id
    raise ValueError(f"Cannot derive a Unicode symbol from character id {character_id!r}.")


class ExistingCatalogSource:
    """Candidates with semantic labels and at least one IDS graph.

    The catalog is the union of the frozen ``train.pt`` / ``val.pt`` /
    ``test.pt`` splits. Splits are disjoint by ``character_id``; graphs of the
    same character stay together.
    """

    name = "existing_semantic_catalog"

    def __init__(
        self,
        data_dir: str | Path,
        metadata_path: str | Path,
        vocab_path: str | Path,
        splits: tuple[str, ...] = ("train", "val", "test"),
    ) -> None:
        self.data_dir = resolve_path(data_dir)
        self.metadata_path = resolve_path(metadata_path)
        self.vocab_path = resolve_path(vocab_path)
        self.splits = tuple(splits)
        unknown = [split for split in self.splits if split not in SPLIT_FILENAMES]
        if unknown:
            raise ValueError(f"Unknown dataset splits: {unknown}")

        self._loaded_counts: dict[str, Any] | None = None

    def _load_metadata(self) -> dict[str, dict[str, Any]]:
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Graph metadata not found: {self.metadata_path}")
        with self.metadata_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        records = payload.get("records") if isinstance(payload, dict) else payload
        if not isinstance(records, list):
            raise ValueError("Unsupported metadata format: expected a records list.")

        mapping: dict[str, dict[str, Any]] = {}
        for record in records:
            graph_id = record.get("graph_id")
            character_id = record.get("character_id")
            if not isinstance(graph_id, str) or not graph_id:
                continue
            if not isinstance(character_id, str) or not character_id:
                raise ValueError(f"Metadata record {graph_id} has no character_id.")
            mapping[graph_id] = record
        return mapping

    def load(self) -> list[Candidate]:
        metadata = self._load_metadata()
        groups: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"split": None, "graphs": [], "labels": []}
        )
        graph_count = 0
        missing_metadata = 0

        for split in self.splits:
            path = self.data_dir / SPLIT_FILENAMES[split]
            if not path.exists():
                raise FileNotFoundError(f"Dataset split not found: {path}")
            dataset = torch.load(path, map_location="cpu", weights_only=False)
            if not dataset:
                raise ValueError(f"Dataset split is empty: {path}")

            for graph in dataset:
                character_id = getattr(graph, "character_id", None)
                if not isinstance(character_id, str) or not character_id:
                    raise ValueError(f"Graph in {path} has no character_id.")
                graph_id = getattr(graph, "graph_id", None)
                if not isinstance(graph_id, str) or not graph_id:
                    raise ValueError(f"Graph for {character_id} has no graph_id.")
                if not hasattr(graph, "y"):
                    raise ValueError(f"Graph {graph_id} has no semantic label vector.")
                if tuple(graph.y.shape) != (1, 20):
                    raise ValueError(
                        f"Graph {graph_id} has unexpected label shape {tuple(graph.y.shape)}."
                    )

                label = graph.y.view(-1).cpu().numpy().astype(np.float32)
                group = groups[character_id]
                if group["split"] is None:
                    group["split"] = split
                elif group["split"] != split:
                    raise ValueError(
                        f"Character {character_id} appears in multiple splits: "
                        f"{group['split']} and {split}."
                    )
                group["graphs"].append(graph)
                group["labels"].append(label)
                graph_count += 1
                if graph_id not in metadata:
                    missing_metadata += 1

        candidates: list[Candidate] = []
        for character_id in sorted(groups):
            group = groups[character_id]
            graphs = sorted(group["graphs"], key=lambda item: item.graph_id)
            labels = group["labels"]
            reference = labels[0]
            if any(not np.array_equal(reference, label) for label in labels[1:]):
                raise ValueError(f"Inconsistent labels across IDS variants of {character_id}.")

            variants: list[IDSVariant] = []
            symbol = ""
            for graph in graphs:
                record = metadata.get(graph.graph_id, {})
                expression = record.get("expression") or record.get("raw_ids") or graph.graph_id
                raw_ids = record.get("raw_ids") or expression
                alternative_index = record.get("alternative_index")
                variants.append(
                    IDSVariant(
                        graph_id=graph.graph_id,
                        expression=str(expression),
                        raw_ids=str(raw_ids),
                        alternative_index=(
                            int(alternative_index)
                            if alternative_index is not None
                            else None
                        ),
                    )
                )
                if not symbol:
                    symbol = record.get("character") or character_id_to_symbol(character_id)
            symbol = symbol or character_id_to_symbol(character_id)

            candidates.append(
                Candidate(
                    character_id=character_id,
                    symbol=str(symbol),
                    split=str(group["split"]),
                    graphs=graphs,
                    ids_variants=tuple(variants),
                    label_vector=reference,
                )
            )

        if not candidates:
            raise ValueError("No labeled characters with IDS graphs were found.")

        self._loaded_counts = {
            "splits": {
                split: sum(1 for candidate in candidates if candidate.split == split)
                for split in self.splits
            },
            "candidate_count": len(candidates),
            "graph_count": graph_count,
            "characters_with_missing_metadata": missing_metadata,
        }
        return candidates

    def describe(self) -> dict[str, Any]:
        payload = {
            "type": self.name,
            "data_dir": str(self.data_dir),
            "metadata_path": str(self.metadata_path),
            "splits": list(self.splits),
        }
        if self._loaded_counts is not None:
            payload.update(self._loaded_counts)
        return payload

    def fingerprint(self) -> dict[str, Any]:
        files = {
            split: file_fingerprint(self.data_dir / SPLIT_FILENAMES[split])
            for split in self.splits
        }
        files["metadata"] = file_fingerprint(self.metadata_path)
        files["vocab"] = file_fingerprint(self.vocab_path)
        return {
            "type": self.name,
            "files": files,
        }
