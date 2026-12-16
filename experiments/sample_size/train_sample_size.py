"""Train one sample-size run using the final E6/E7 HGM configuration.

This script deliberately reuses the training primitives and model from
``src.train`` / ``src.model`` so that the only planned difference between runs
is the number of unique training characters.

Example:
    python experiments/sample_size/train_sample_size.py \
        --size-label S2K --seed 42

Smoke test (separate output root, 1 epoch):
    python experiments/sample_size/train_sample_size.py \
        --size-label S2K --seed 42 --epochs 1 --max-characters 200 \
        --output-root output/sample_size_experiment/_smoke
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch_geometric.loader import DataLoader

# Make the project package importable when this file is executed directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import CATEGORIES, HeteroIDSModel, collapse_metadata  # noqa: E402
from src.train import (  # noqa: E402
    BATCH_SIZE,
    DEVICE,
    DROPOUT,
    EPOCHS,
    HIDDEN_DIM,
    LR,
    NUM_CLASSES,
    NUM_LAYERS,
    THRESHOLDS,
    calculate_character_loss,
    calculate_metrics,
    collect_character_predictions,
    select_threshold,
    set_seed,
    train_one_epoch,
)

from sample_size_common import (  # noqa: E402
    CONFIG_PATH,
    build_character_order,
    load_config,
    output_root,
    project_path,
    select_characters,
    size_specs,
)

MAX_NODE_DEPTH = 6


def validate_training_config(config: dict) -> None:
    """Refuse to run if config.json drifts from the imported final E6/E7 code."""
    training = config["training"]
    expected = {
        "batch_size": BATCH_SIZE,
        "hidden_dim": HIDDEN_DIM,
        "num_classes": NUM_CLASSES,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "epochs": EPOCHS,
        "learning_rate": LR,
    }
    mismatches = {
        key: (training.get(key), value)
        for key, value in expected.items()
        if training.get(key) != value
    }
    if mismatches:
        raise ValueError(
            "config.json does not match the final E6/E7 implementation: "
            f"{mismatches}"
        )

    configured_thresholds = np.asarray(training["thresholds"], dtype=float)
    if configured_thresholds.shape != np.asarray(THRESHOLDS).shape or not np.allclose(
        configured_thresholds, np.asarray(THRESHOLDS)
    ):
        raise ValueError(
            "Threshold grid in config.json does not match src.train.THRESHOLDS."
        )


def validate_graph(graph, split_name: str, index: int) -> None:
    if not hasattr(graph, "character_id"):
        raise ValueError(f"{split_name} graph {index} has no character_id.")
    if not hasattr(graph, "y"):
        raise ValueError(f"{split_name} graph {index} has no labels.")
    if graph.y.shape != (1, NUM_CLASSES):
        raise ValueError(
            f"Invalid label shape in {split_name} graph {index}: "
            f"{tuple(graph.y.shape)}"
        )

    for node_type in ("component", "operator"):
        store = graph[node_type]
        if not hasattr(store, "depth") or not hasattr(store, "is_root"):
            raise ValueError(
                f"{split_name} graph {index} {node_type} store lacks depth/is_root."
            )
        if store.depth.numel() != store.num_nodes:
            raise ValueError(
                f"Depth length mismatch in {split_name} graph {index} ({node_type})."
            )
        if store.is_root.numel() != store.num_nodes:
            raise ValueError(
                f"is_root length mismatch in {split_name} graph {index} ({node_type})."
            )
        if store.depth.numel() > 0:
            if int(store.depth.min()) < 0 or int(store.depth.max()) > MAX_NODE_DEPTH:
                raise ValueError(
                    f"Depth outside [0, {MAX_NODE_DEPTH}] in {split_name} graph {index}."
                )
        if store.is_root.numel() > 0:
            flags = store.is_root.bool()
            if not torch.all((flags == 0) | (flags == 1)):
                raise ValueError(
                    f"Invalid is_root flag in {split_name} graph {index}."
                )


def load_split(path: Path, split_name: str) -> list:
    if not path.exists():
        raise FileNotFoundError(f"{split_name} dataset not found: {path}")
    dataset = torch.load(path, map_location="cpu", weights_only=False)
    if not dataset:
        raise ValueError(f"{split_name} dataset is empty: {path}")
    for index, graph in enumerate(dataset):
        validate_graph(graph, split_name, index)
    return dataset


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -50.0, 50.0)))


def per_category_metrics(
    aggregated_logits: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> list[dict]:
    probabilities = sigmoid(aggregated_logits)
    predictions = (probabilities >= threshold).astype(np.int32)

    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=list(range(NUM_CLASSES)),
        average=None,
        zero_division=0,
    )
    predicted_positive = predictions.sum(axis=0)

    return [
        {
            "category": CATEGORIES[index],
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
            "predicted_positive": int(predicted_positive[index]),
        }
        for index in range(NUM_CLASSES)
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size-label", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument(
        "--output-root",
        default=None,
        help="Override the configured output directory (used by smoke tests).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override epoch count for smoke tests only.",
    )
    parser.add_argument(
        "--max-characters",
        type=int,
        default=None,
        help="Override the subset size for smoke tests only.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing metrics.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(Path(args.config))
    validate_training_config(config)

    specs = {spec["label"]: spec for spec in size_specs(config)}
    if args.size_label not in specs:
        raise ValueError(
            f"Unknown size label {args.size_label!r}; expected one of {sorted(specs)}."
        )
    if args.seed not in config["training_seeds"]:
        raise ValueError(
            f"Seed {args.seed} is not in training_seeds={config['training_seeds']}."
        )

    spec = specs[args.size_label]
    requested = spec["characters"]
    if args.max_characters is not None:
        requested = args.max_characters
    epochs = EPOCHS if args.epochs is None else args.epochs
    if epochs <= 0:
        raise ValueError("epochs must be positive.")

    root = output_root(config, args.output_root)
    checkpoint_dir = root / "checkpoints"
    metrics_dir = root / "metrics"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    run_name = f"{args.size_label}_seed{args.seed}"
    checkpoint_path = checkpoint_dir / f"{run_name}_best_model.pt"
    metrics_path = metrics_dir / f"{run_name}.json"

    if metrics_path.exists() and not args.force:
        print(f"SKIP: metrics already exist: {metrics_path}")
        return 0

    data_dir = project_path(config["data"]["data_dir"])
    vocab_path = project_path(config["data"]["vocab_path"])

    print(f"Device: {DEVICE}")
    print(f"Experiment: sample_size | run: {run_name}")
    print(f"Requested unique characters: {requested}")
    print(f"Epochs: {epochs}")

    start_time = time.time()
    set_seed(args.seed)

    print("Loading full training split...")
    full_train = load_split(data_dir / "train.pt", "train")

    order = build_character_order(full_train, int(config["subset_order_seed"]))
    selected = select_characters(order, requested)
    if len(selected) != (len(order) if requested is None else min(requested, len(order))):
        raise AssertionError("Subset selection produced an unexpected character count.")

    metadata = collapse_metadata(full_train[0].metadata())
    selected_set = set(selected)
    train_data = [graph for graph in full_train if graph.character_id in selected_set]

    observed_characters = {graph.character_id for graph in train_data}
    if observed_characters != selected_set:
        raise AssertionError(
            "Filtered training graphs do not match the selected character set."
        )
    if len(selected_set) != len(selected):
        raise AssertionError("Selected character IDs are not unique.")

    del full_train
    gc.collect()

    train_char_counts = Counter(graph.character_id for graph in train_data)

    print(f"Training graphs: {len(train_data)}")
    print(f"Training characters: {len(train_char_counts)}")
    print(f"Max IDS alternatives per character: {max(train_char_counts.values())}")

    val_data = load_split(data_dir / "val.pt", "validation")
    test_data = load_split(data_dir / "test.pt", "test")
    print(f"Validation graphs: {len(val_data)}")
    print(f"Test graphs: {len(test_data)}")

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

    with vocab_path.open("r", encoding="utf-8") as file:
        vocab = json.load(file)
    num_components = len(vocab["component_vocab"])
    num_operators = len(vocab["operator_vocab"])

    print(f"Components: {num_components}")
    print(f"Operators: {num_operators}")
    print(f"Layers: {NUM_LAYERS} | Relation mode: collapsed | Pooling: sum")
    print(f"Collapsed edge types: {metadata[1]}")

    model = HeteroIDSModel(
        hidden_dim=HIDDEN_DIM,
        num_classes=NUM_CLASSES,
        num_components=num_components,
        num_operators=num_operators,
        metadata=metadata,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    best_val_f1 = float("-inf")
    best_epoch = 0
    best_validation = None
    history = []

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, train_char_counts
        )
        _, val_logits, val_labels = collect_character_predictions(model, val_loader)
        val_threshold, val_metrics = select_threshold(val_logits, val_labels)
        val_loss = calculate_character_loss(val_logits, val_labels)

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Macro F1: {val_metrics['macro_f1']:.4f} | "
            f"Val Micro F1: {val_metrics['micro_f1']:.4f} | "
            f"Threshold: {val_threshold:.2f}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": float(val_metrics["macro_f1"]),
                "val_micro_f1": float(val_metrics["micro_f1"]),
                "val_macro_precision": float(val_metrics["macro_precision"]),
                "val_macro_recall": float(val_metrics["macro_recall"]),
                "threshold": float(val_threshold),
            }
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            best_validation = {
                "macro_f1": float(val_metrics["macro_f1"]),
                "micro_f1": float(val_metrics["micro_f1"]),
                "macro_precision": float(val_metrics["macro_precision"]),
                "macro_recall": float(val_metrics["macro_recall"]),
                "loss": float(val_loss),
                "threshold": float(val_threshold),
            }

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_macro_f1": best_val_f1,
                "val_micro_f1": float(val_metrics["micro_f1"]),
                "threshold": float(val_threshold),
                "experiment": "sample_size",
                "feature_mode": "none",
                "num_layers": NUM_LAYERS,
                "config": {
                    "hidden_dim": HIDDEN_DIM,
                    "num_classes": NUM_CLASSES,
                    "num_components": num_components,
                    "num_operators": num_operators,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LR,
                    "dropout": DROPOUT,
                    "seed": args.seed,
                    "epochs": epochs,
                    "num_layers": NUM_LAYERS,
                    "relation_mode": "collapsed",
                    "pooling": "sum",
                    "feature_mode": "none",
                    "max_node_depth": MAX_NODE_DEPTH,
                },
                "sample_size": {
                    "label": args.size_label,
                    "requested_characters": requested,
                    "actual_characters": len(train_char_counts),
                    "train_graphs": len(train_data),
                    "subset_order_seed": int(config["subset_order_seed"]),
                },
            }
            torch.save(checkpoint, checkpoint_path)
            print(
                "  --> Best checkpoint saved "
                f"(Validation Macro-F1: {best_val_f1:.4f})"
            )

    training_seconds = time.time() - start_time

    print("\nTraining completed. Loading best checkpoint...")
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_char_ids, test_logits, test_labels = collect_character_predictions(
        model, test_loader
    )
    threshold = float(checkpoint["threshold"])
    test_metrics = calculate_metrics(test_logits, test_labels, threshold)
    test_loss = calculate_character_loss(test_logits, test_labels)

    val_char_ids, val_logits, val_labels = collect_character_predictions(
        model, val_loader
    )
    val_metrics = calculate_metrics(val_logits, val_labels, threshold)
    val_loss = calculate_character_loss(val_logits, val_labels)

    results = {
        "experiment": "sample_size",
        "size_label": args.size_label,
        "requested_characters": requested,
        "actual_train_characters": len(train_char_counts),
        "train_graphs": len(train_data),
        "subset_order_seed": int(config["subset_order_seed"]),
        "seed": args.seed,
        "epochs": epochs,
        "best_epoch": int(checkpoint["epoch"]),
        "best_validation_macro_f1": float(checkpoint["val_macro_f1"]),
        "selected_threshold": threshold,
        "validation_characters": len(val_char_ids),
        "validation_graphs": len(val_data),
        "test_characters": len(test_char_ids),
        "test_graphs": len(test_data),
        "test_loss": float(test_loss),
        "macro_f1": float(test_metrics["macro_f1"]),
        "micro_f1": float(test_metrics["micro_f1"]),
        "macro_precision": float(test_metrics["macro_precision"]),
        "macro_recall": float(test_metrics["macro_recall"]),
        "validation": {
            "loss": float(val_loss),
            "macro_f1": float(val_metrics["macro_f1"]),
            "micro_f1": float(val_metrics["micro_f1"]),
            "macro_precision": float(val_metrics["macro_precision"]),
            "macro_recall": float(val_metrics["macro_recall"]),
            "per_category": per_category_metrics(val_logits, val_labels, threshold),
        },
        "test": {
            "loss": float(test_loss),
            "macro_f1": float(test_metrics["macro_f1"]),
            "micro_f1": float(test_metrics["micro_f1"]),
            "macro_precision": float(test_metrics["macro_precision"]),
            "macro_recall": float(test_metrics["macro_recall"]),
            "per_category": per_category_metrics(test_logits, test_labels, threshold),
        },
        "training_seconds": round(training_seconds, 2),
        "config": {
            "batch_size": BATCH_SIZE,
            "hidden_dim": HIDDEN_DIM,
            "num_classes": NUM_CLASSES,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "epochs": epochs,
            "learning_rate": LR,
            "optimizer": "Adam",
            "pooling": "sum",
            "relation_mode": "collapsed",
            "feature_mode": "none",
            "aggregation": "mean_logits",
            "graph_weighting": "1 / number_of_train_graphs_for_character",
            "thresholds": [float(value) for value in THRESHOLDS],
        },
        "history": history,
        "checkpoint": str(checkpoint_path.relative_to(PROJECT_ROOT)),
    }

    # Keep best-epoch validation details alongside the final test metrics.
    results["best_validation"] = best_validation

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    print("\nFinal character-level test results:")
    print(
        json.dumps(
            {
                key: results[key]
                for key in (
                    "size_label",
                    "seed",
                    "best_epoch",
                    "best_validation_macro_f1",
                    "selected_threshold",
                    "test_loss",
                    "macro_f1",
                    "micro_f1",
                    "macro_precision",
                    "macro_recall",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"Metrics saved to: {metrics_path}")
    print(f"Checkpoint saved to: {checkpoint_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
