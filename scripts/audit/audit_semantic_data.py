#!/usr/bin/env python3
"""
Audit the HGM semantic graph dataset before retraining.

Run from the repository root:
    python audit_semantic_data.py

The script is read-only: it does not modify existing datasets.
It writes output/semantic_dataset/audit_report.json.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_PATH = PROJECT_ROOT / "output/graph_dataset/graphs.pt"
METADATA_PATH = PROJECT_ROOT / "output/graph_dataset/metadata.json"
GRAPH_RECORDS_PATH = PROJECT_ROOT / "output/graph_dataset/graphs.jsonl"
VOCAB_PATH = PROJECT_ROOT / "output/graph_dataset/vocab.json"
LABELS_PATH = PROJECT_ROOT / "data/semantic_labels.json"

SPLIT_DIR = PROJECT_ROOT / "output/semantic_dataset"
SPLIT_PATHS = {
    "train": SPLIT_DIR / "train.pt",
    "val": SPLIT_DIR / "val.pt",
    "test": SPLIT_DIR / "test.pt",
}
NUM_CLASSES = 20
REPORT_PATH = SPLIT_DIR / "audit_report.json"


def load_metadata(path: Path):
    """Return ordered graph_id -> character_id mapping."""
    if not path.exists():
        raise FileNotFoundError(f"Metadata file not found: {path}")

    mapping = {}

    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                mapping[row["graph_id"]] = row["character_id"]
        return mapping

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and isinstance(data.get("records"), list):
        rows = data["records"]
        for row in rows:
            mapping[row["graph_id"]] = row["character_id"]
    elif isinstance(data, list):
        for row in data:
            mapping[row["graph_id"]] = row["character_id"]
    elif isinstance(data, dict):
        for graph_id, value in data.items():
            if isinstance(value, dict):
                if "character_id" not in value:
                    raise ValueError(
                        f"Metadata entry {graph_id!r} has no character_id"
                    )
                mapping[graph_id] = value["character_id"]
            else:
                mapping[graph_id] = value
    else:
        raise TypeError("Unsupported metadata JSON structure")

    return mapping


def load_jsonl_records(path: Path):
    if not path.exists():
        return None
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                row = json.loads(line)
                if "graph_id" not in row or "character_id" not in row:
                    raise ValueError(
                        f"{path}:{line_no}: expected graph_id and character_id"
                    )
                rows.append(row)
    return rows


def get_character_id(data):
    value = getattr(data, "character_id", None)
    if isinstance(value, (list, tuple)):
        return value[0] if len(value) == 1 else None
    return value


def tensor_shape(value):
    try:
        return list(value.shape)
    except Exception:
        return None


def audit_split(path: Path, split_name: str):
    if not path.exists():
        return {"exists": False}

    rows = torch.load(path, map_location="cpu", weights_only=False)
    char_ids = []
    labels_by_char = {}
    graphs_without_character_id = 0
    graphs_without_y = 0
    inconsistent_labels = 0
    graph_node_type_counts = Counter()

    for graph in rows:
        char_id = get_character_id(graph)
        if char_id is None:
            graphs_without_character_id += 1
        else:
            char_ids.append(str(char_id))

        y = getattr(graph, "y", None)
        if y is None:
            graphs_without_y += 1
        else:
            flat = y.detach().cpu().reshape(-1).tolist()
            if char_id is not None:
                key = str(char_id)
                if key in labels_by_char and labels_by_char[key] != flat:
                    inconsistent_labels += 1
                else:
                    labels_by_char[key] = flat

        try:
            for node_type in graph.node_types:
                graph_node_type_counts[node_type] += int(
                    graph[node_type].num_nodes
                )
        except Exception:
            pass

    char_counts = Counter(char_ids)
    return {
        "exists": True,
        "graphs": len(rows),
        "unique_characters_with_id": len(char_counts),
        "graphs_without_character_id": graphs_without_character_id,
        "graphs_without_y": graphs_without_y,
        "characters_with_inconsistent_y": inconsistent_labels,
        "graphs_per_character_distribution": {
            str(k): v for k, v in sorted(Counter(char_counts.values()).items())
        },
        "node_counts_by_type": dict(graph_node_type_counts),
        "character_ids": sorted(char_counts),
        "labels_by_character": labels_by_char,
    }


def main():
    report = {
        "files": {
            "graphs_pt": str(GRAPH_PATH),
            "metadata": str(METADATA_PATH),
            "graphs_jsonl": str(GRAPH_RECORDS_PATH),
            "vocab": str(VOCAB_PATH),
            "semantic_labels": str(LABELS_PATH),
        },
        "errors": [],
        "warnings": [],
    }

    # Source metadata and graph alignment.
    graph_to_char = load_metadata(METADATA_PATH)
    graph_ids = list(graph_to_char.keys())
    report["metadata"] = {
        "records": len(graph_to_char),
        "unique_graph_ids": len(set(graph_ids)),
        "unique_character_ids": len(set(graph_to_char.values())),
        "duplicate_graph_ids": len(graph_ids) - len(set(graph_ids)),
    }

    graph_records = load_jsonl_records(GRAPH_RECORDS_PATH)
    if graph_records is None:
        report["warnings"].append(
            "graphs.jsonl not found: metadata order cannot be independently "
            "checked against the source graph-record order."
        )
    else:
        record_ids = [row["graph_id"] for row in graph_records]
        record_map = {row["graph_id"]: row["character_id"] for row in graph_records}
        order_matches = graph_ids == record_ids
        value_mismatches = [
            graph_id for graph_id, char_id in graph_to_char.items()
            if graph_id in record_map and record_map[graph_id] != char_id
        ]
        report["graphs_jsonl_alignment"] = {
            "records": len(graph_records),
            "unique_graph_ids": len(set(record_ids)),
            "metadata_order_matches_jsonl": order_matches,
            "metadata_character_id_mismatches": len(value_mismatches),
            "metadata_graph_ids_missing_from_jsonl": len(set(graph_ids) - set(record_ids)),
            "jsonl_graph_ids_missing_from_metadata": len(set(record_ids) - set(graph_ids)),
        }
        if not order_matches:
            report["errors"].append(
                "metadata key order differs from graphs.jsonl order; "
                "the current index-based graph-to-character mapping is unsafe."
            )
        if value_mismatches:
            report["errors"].append(
                "metadata and graphs.jsonl disagree on character_id for "
                f"{len(value_mismatches)} graph IDs."
            )

    graphs = torch.load(GRAPH_PATH, map_location="cpu", weights_only=False)
    report["graphs_pt"] = {"graphs": len(graphs)}
    if len(graphs) != len(graph_to_char):
        report["errors"].append(
            f"graphs.pt has {len(graphs)} graphs but metadata has "
            f"{len(graph_to_char)} records."
        )

    graph_id_attr_present = 0
    graph_id_attr_mismatches = 0
    for i, graph in enumerate(graphs):
        graph_id = getattr(graph, "graph_id", None)
        if graph_id is not None:
            graph_id_attr_present += 1
            if i < len(graph_ids) and graph_id != graph_ids[i]:
                graph_id_attr_mismatches += 1
    report["graphs_pt"]["graphs_with_graph_id_attribute"] = graph_id_attr_present
    report["graphs_pt"]["graph_id_attribute_order_mismatches"] = graph_id_attr_mismatches
    if graph_id_attr_mismatches:
        report["errors"].append(
            "graph_id attributes inside graphs.pt do not match metadata order."
        )

    # Semantic label integrity.
    with LABELS_PATH.open("r", encoding="utf-8") as f:
        semantic_labels = json.load(f)

    invalid_label_values = []
    empty_label_chars = []
    label_distribution = Counter()
    for char_id, values in semantic_labels.items():
        if not isinstance(values, list):
            invalid_label_values.append(char_id)
            continue
        if not values:
            empty_label_chars.append(char_id)
        seen = set()
        for value in values:
            if not isinstance(value, int) or not 0 <= value < NUM_CLASSES:
                invalid_label_values.append(char_id)
                continue
            seen.add(value)
        label_distribution.update(seen)

    chars_in_metadata = set(graph_to_char.values())
    chars_with_labels = set(semantic_labels)
    report["semantic_labels"] = {
        "characters": len(semantic_labels),
        "empty_label_characters": len(empty_label_chars),
        "invalid_label_records": len(set(invalid_label_values)),
        "characters_in_graph_metadata": len(chars_in_metadata),
        "metadata_characters_without_labels": len(chars_in_metadata - chars_with_labels),
        "label_characters_without_graphs": len(chars_with_labels - chars_in_metadata),
        "positive_character_counts_by_class": {
            str(i): label_distribution.get(i, 0) for i in range(NUM_CLASSES)
        },
    }
    if invalid_label_values:
        report["errors"].append(
            f"{len(set(invalid_label_values))} semantic label records contain "
            "invalid format or class indices."
        )
    if empty_label_chars:
        report["warnings"].append(
            f"{len(empty_label_chars)} characters have empty label lists."
        )

    # Alternative count distribution and label consistency across alternatives.
    alternatives_by_char = Counter(graph_to_char.values())
    report["alternatives"] = {
        "characters": len(alternatives_by_char),
        "graphs": sum(alternatives_by_char.values()),
        "graphs_per_character_distribution": {
            str(k): v for k, v in sorted(Counter(alternatives_by_char.values()).items())
        },
        "maximum_alternatives_per_character": (
            max(alternatives_by_char.values()) if alternatives_by_char else 0
        ),
    }

    # Existing splits: leakage, character-level labels, and per-split counts.
    split_reports = {}
    split_character_sets = {}
    for split_name, path in SPLIT_PATHS.items():
        result = audit_split(path, split_name)
        split_character_sets[split_name] = set(result.pop("character_ids", []))
        labels_by_char = result.pop("labels_by_character", {})
        result["label_vectors_available_for"] = len(labels_by_char)
        split_reports[split_name] = result

    overlap = {}
    names = list(split_character_sets)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            shared = split_character_sets[left] & split_character_sets[right]
            overlap[f"{left}_{right}"] = len(shared)
            if shared:
                report["errors"].append(
                    f"Character leakage: {len(shared)} character_ids occur in "
                    f"both {left} and {right}."
                )

    report["splits"] = split_reports
    report["split_character_overlap"] = overlap

    # Vocabulary inventory.
    if VOCAB_PATH.exists():
        with VOCAB_PATH.open("r", encoding="utf-8") as f:
            vocab = json.load(f)
        report["vocab"] = {
            "component_vocab_size": len(vocab.get("component_vocab", {})),
            "operator_vocab_size": len(vocab.get("operator_vocab", {})),
            "component_unk_index": vocab.get("component_vocab", {}).get("<UNK>"),
            "operator_unk_index": vocab.get("operator_vocab", {}).get("<UNK>"),
            "note": (
                "This reports vocabulary size only. Whether it was built from "
                "the full corpus or train split must be established from the "
                "graph-vocabulary builder."
            ),
        }
    else:
        report["warnings"].append("vocab.json not found.")

    # Overall status.
    report["status"] = "FAIL" if report["errors"] else (
        "WARN" if report["warnings"] else "PASS"
    )

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Keep console output compact; full character lists remain in the JSON report.
    compact = {
        "status": report["status"],
        "errors": report["errors"],
        "warnings": report["warnings"],
        "metadata": report["metadata"],
        "graphs_pt": report["graphs_pt"],
        "graphs_jsonl_alignment": report.get("graphs_jsonl_alignment"),
        "semantic_labels": report["semantic_labels"],
        "alternatives": report["alternatives"],
        "split_character_overlap": report["split_character_overlap"],
        "report_path": str(REPORT_PATH),
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
