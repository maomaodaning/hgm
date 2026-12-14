from __future__ import annotations

import argparse
import json
import platform
from collections import Counter
from pathlib import Path
from typing import Any

from .graph_builder import (
    GraphBuilder,
    build_graph_vocabs,
    graph_statistics,
    to_pyg_heterodata,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}: {exc}"
                ) from exc


def build_dataset(input_path: Path, output_dir: Path, export_pyg: bool = True) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    builder = GraphBuilder()

    graph_records: list[dict[str, Any]] = []
    graph_structures: list[dict[str, Any]] = []
    metadata_records: list[dict[str, Any]] = []

    counts = Counter()
    character_alt_counts = Counter()
    errors: list[dict[str, Any]] = []

    for line_number, record in load_jsonl(input_path):
        counts["input_characters"] += 1
        character = record.get("character")
        unicode_id = record.get("unicode")

        if not isinstance(character, str) or not character:
            errors.append({
                "line": line_number,
                "character": character,
                "error": "Missing or invalid character field.",
            })
            counts["invalid_character_records"] += 1
            continue

        if not isinstance(unicode_id, str) or not unicode_id:
            errors.append({
                "line": line_number,
                "character": character,
                "error": "Missing or invalid unicode field.",
            })
            counts["invalid_character_records"] += 1
            continue

        alternatives = record.get("alternatives")
        if not isinstance(alternatives, list):
            errors.append({
                "line": line_number,
                "character": character,
                "error": "alternatives must be a list.",
            })
            counts["invalid_character_records"] += 1
            continue

        for alt_index, alternative in enumerate(alternatives):
            counts["input_alternatives"] += 1
            status = alternative.get("status")
            if status != "parsed":
                counts["skipped_non_parsed_alternatives"] += 1
                errors.append({
                    "line": line_number,
                    "character": character,
                    "unicode": unicode_id,
                    "alternative_index": alt_index,
                    "raw": alternative.get("raw"),
                    "status": status,
                    "error": alternative.get("error") or "Alternative status is not parsed.",
                })
                continue

            tree = alternative.get("structure")
            try:
                graph = builder.build(tree)
            except (TypeError, ValueError, KeyError) as exc:
                counts["invalid_parsed_alternatives"] += 1
                errors.append({
                    "line": line_number,
                    "character": character,
                    "unicode": unicode_id,
                    "alternative_index": alt_index,
                    "raw": alternative.get("raw"),
                    "error": str(exc),
                })
                continue

            graph_id = f"{unicode_id}#alt{alt_index + 1}"
            graph_structures.append(graph)
            graph_records.append({
                "graph_id": graph_id,
                "character_id": unicode_id,
                "character": character,
                "source": record.get("source"),
                "alternative_index": alt_index,
                "raw_ids": alternative.get("raw"),
                "expression": alternative.get("expression"),
                "variant_tags": alternative.get("variant_tags", []),
                "graph": graph,
            })
            metadata_records.append({
                "graph_id": graph_id,
                "character_id": unicode_id,
                "character": character,
                "source": record.get("source"),
                "alternative_index": alt_index,
                "raw_ids": alternative.get("raw"),
                "expression": alternative.get("expression"),
                "variant_tags": alternative.get("variant_tags", []),
                "root_type": graph["root_type"],
                "num_nodes": len(graph["nodes"]),
                "num_edges": len(graph["edges"]),
            })
            character_alt_counts[unicode_id] += 1
            counts["parsed_alternatives"] += 1

    component_vocab, operator_vocab = build_graph_vocabs(graph_structures)

    # JSONL is the portable, framework-independent representation.
    graphs_jsonl = output_dir / "graphs.jsonl"
    with graphs_jsonl.open("w", encoding="utf-8") as file:
        for record in graph_records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    vocab_payload = {
        "scope": "full_corpus_inventory",
        "warning": (
            "For model evaluation, rebuild vocabularies using only training "
            "characters after the character-level split."
        ),
        "component_vocab": component_vocab,
        "operator_vocab": operator_vocab,
    }
    (output_dir / "vocab.json").write_text(
        json.dumps(vocab_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    metadata_payload = {
        "input_file": str(input_path),
        "source": "CJKVI-IDS",
        "graph_count": len(metadata_records),
        "character_count_with_graphs": len(character_alt_counts),
        "records": metadata_records,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    pyg_status = "not_requested"

    if export_pyg:
        try:
            import torch

            if len(graph_structures) != len(graph_records):
                raise ValueError(
                    "Graph structures and graph records have different lengths: "
                    f"{len(graph_structures)} != {len(graph_records)}"
                )

            pyg_graphs = []

            for graph, record in zip(
                graph_structures,
                graph_records,
                strict=True,
            ):
                data = to_pyg_heterodata(
                    graph,
                    component_vocab,
                    operator_vocab,
                )

                # Preserve graph identity inside the PyG object.
                data.graph_id = record["graph_id"]
                data.character_id = record["character_id"]

                pyg_graphs.append(data)

            # Validate identity fields before serialization.
            graph_ids = [data.graph_id for data in pyg_graphs]

            if len(graph_ids) != len(set(graph_ids)):
                raise ValueError("Duplicate graph_id values in PyG dataset.")

            if any(
                not data.graph_id or not data.character_id
                for data in pyg_graphs
            ):
                raise ValueError(
                    "Missing graph_id or character_id in PyG dataset."
                )

            torch.save(pyg_graphs, output_dir / "graphs.pt")
            pyg_status = "saved"

        except ImportError as exc:
            pyg_status = f"unavailable: {exc}"


    alt_distribution = Counter(character_alt_counts.values())
    report = {
        "source": "CJKVI-IDS",
        "input_file": str(input_path),
        "output_dir": str(output_dir),
        "runtime": {
            "python": platform.python_version(),
            "pytorch_geometric_export": pyg_status,
        },
        "counts": {
            **dict(counts),
            "characters_with_at_least_one_graph": len(character_alt_counts),
            "graphs_created": len(graph_records),
            "component_vocab_size_including_unk": len(component_vocab),
            "operator_vocab_size_including_unk": len(operator_vocab),
        },
        "alternatives_per_character_distribution": {
            str(k): v for k, v in sorted(alt_distribution.items())
        },
        "graph_statistics": graph_statistics(graph_structures),
        "validation": {
            "all_graph_ids_unique": len({r["graph_id"] for r in graph_records}) == len(graph_records),
            "all_graphs_have_nodes": all(bool(g["nodes"]) for g in graph_structures),
            "all_edge_indices_in_range": all(
                0 <= e["source_id"] < len(g["nodes"])
                and 0 <= e["target_id"] < len(g["nodes"])
                for g in graph_structures for e in g["edges"]
            ),
            "all_edges_originate_at_operators": all(
                g["nodes"][e["source_id"]]["type"] == "operator"
                for g in graph_structures for e in g["edges"]
            ),
            "all_component_nodes_are_leaves": all(
                node["type"] != "component" or not any(
                    e["source_id"] == node["id"] for e in g["edges"]
                )
                for g in graph_structures for node in g["nodes"]
            ),
        },
        "errors": errors,
    }
    report["validation"]["all_checks_passed"] = all(
        value for value in report["validation"].values()
        if isinstance(value, bool)
    )

    (output_dir / "dataset_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Build a graph dataset from CJKVI-IDS characters.jsonl."
    )
    parser.add_argument(
        "--input", type=Path, default=PROJECT_ROOT / "data/cjkvi/characters.jsonl"
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "output/graph_dataset"
    )
    parser.add_argument(
        "--no-pyg", action="store_true",
        help="Skip graphs.pt export; JSONL and metadata are still generated."
    )
    args = parser.parse_args()

    report = build_dataset(args.input, args.output, export_pyg=not args.no_pyg)
    print(json.dumps({
        "counts": report["counts"],
        "validation": report["validation"],
        "pyg_export": report["runtime"]["pytorch_geometric_export"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
