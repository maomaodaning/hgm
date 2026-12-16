"""Shared helpers for the training-sample-size experiment.

The experiment reuses the final E6/E7 training implementation from ``src``.
This module only builds deterministic, nested character-level subsets of the
existing ``train.pt`` split. It never re-splits the dataset.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path is not None else CONFIG_PATH
    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    return config


def project_path(relative_path: str | Path) -> Path:
    path = Path(relative_path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def output_root(config: dict[str, Any], override: str | Path | None = None) -> Path:
    if override is not None:
        return project_path(override)
    return project_path(config["output_dir"])


def size_specs(config: dict[str, Any]) -> list[dict[str, Any]]:
    return list(config["sizes"])


def size_labels(config: dict[str, Any]) -> list[str]:
    return [spec["label"] for spec in config["sizes"]]


def build_character_order(train_data: list, seed: int) -> list[str]:
    """Return one fixed, seed-controlled permutation of unique character IDs."""
    unique_characters = sorted({graph.character_id for graph in train_data})
    rng = random.Random(seed)
    rng.shuffle(unique_characters)
    return unique_characters


def order_sha256(order: list[str]) -> str:
    digest = hashlib.sha256()
    for character_id in order:
        digest.update(character_id.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def select_characters(order: list[str], requested: int | None) -> list[str]:
    if requested is None:
        return list(order)
    if requested <= 0:
        raise ValueError(f"Requested character count must be positive, got {requested}.")
    return list(order[: min(requested, len(order))])


def filter_train_graphs(train_data: list, selected_characters: list[str]) -> list:
    """Keep every graph whose character_id is selected (all IDS alternatives)."""
    selected = set(selected_characters)
    return [graph for graph in train_data if graph.character_id in selected]


def build_subset_manifest(train_data: list, config: dict[str, Any]) -> dict[str, Any]:
    seed = int(config["subset_order_seed"])
    order = build_character_order(train_data, seed)

    entries = []
    graph_counts = {}
    selected_sets = {}

    for spec in size_specs(config):
        label = spec["label"]
        requested = spec["characters"]
        selected = select_characters(order, requested)
        selected_sets[label] = set(selected)
        graph_counts[label] = sum(
            1 for graph in train_data if graph.character_id in selected_sets[label]
        )
        entries.append(
            {
                "label": label,
                "requested_characters": requested,
                "actual_characters": len(selected),
                "train_graphs": graph_counts[label],
            }
        )

    # Nested-subset invariants: S2K subset of S5K subset of S10K subset of FULL.
    order_index = {character_id: index for index, character_id in enumerate(order)}
    for entry in entries:
        selected = order[: entry["actual_characters"]]
        if not all(order_index[character_id] < len(selected) for character_id in selected):
            raise AssertionError("Subset is not a prefix of the fixed character order.")

    for previous, current in zip(entries, entries[1:]):
        if not selected_sets[previous["label"]] <= selected_sets[current["label"]]:
            raise AssertionError(
                f"Subset nesting violated between {previous['label']} and {current['label']}."
            )

    return {
        "subset_order_seed": seed,
        "total_characters": len(order),
        "total_graphs": len(train_data),
        "order_sha256": order_sha256(order),
        "sizes": entries,
        "order": order,
    }


def load_manifest(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    temporary.replace(path)
