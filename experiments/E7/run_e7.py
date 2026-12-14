
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
)
from torch_geometric.loader import DataLoader
from torch_geometric.nn import HeteroConv, SAGEConv, global_mean_pool


# ============================================================
# Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "output" / "semantic_dataset"
VOCAB_PATH = ROOT_DIR / "output" / "graph_dataset" / "vocab.json"
RUNS_DIR = DATA_DIR / "runs"

SEEDS = (42, 7, 21)

BATCH_SIZE = 64
HIDDEN_DIM = 128
NUM_CLASSES = 20
NUM_LAYERS = 2
DROPOUT = 0.2

THRESHOLDS = np.arange(0.10, 0.91, 0.05)

EXPERIMENT_NAME = "E7_alternative_aggregation"

OUTPUT_DIR = RUNS_DIR / EXPERIMENT_NAME
SUMMARY_PATH = OUTPUT_DIR / "summary.json"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

AGGREGATION_METHODS = (
    "mean_logits",
    "mean_probs",
)


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Relation collapsing
#
# Identical to E1 / E5 / E6:
# all direct relations -> child
# all reverse relations -> rev_child
# ============================================================

def collapse_edge_type(edge_type):
    source, relation, target = edge_type

    if relation.startswith("rev_"):
        return (source, "rev_child", target)

    return (source, "child", target)


def collapse_edge_index_dict(edge_index_dict):
    collapsed = defaultdict(list)

    for edge_type, edge_index in edge_index_dict.items():
        new_edge_type = collapse_edge_type(edge_type)
        collapsed[new_edge_type].append(edge_index)

    result = {}

    for edge_type, tensors in collapsed.items():
        non_empty = [
            tensor
            for tensor in tensors
            if tensor.size(1) > 0
        ]

        if non_empty:
            result[edge_type] = torch.cat(
                non_empty,
                dim=1,
            )
        else:
            result[edge_type] = torch.empty(
                (2, 0),
                dtype=torch.long,
                device=tensors[0].device,
            )

    return result


def collapse_metadata(metadata):
    node_types, edge_types = metadata

    collapsed_edge_types = sorted({
        collapse_edge_type(edge_type)
        for edge_type in edge_types
    })

    return node_types, collapsed_edge_types


# ============================================================
# Model
#
# This reproduces the E6 FEATURE_MODE="none" architecture.
# No depth/root embeddings are used.
# ============================================================

class E7IDSModel(nn.Module):

    def __init__(
        self,
        hidden_dim,
        num_classes,
        num_components,
        num_operators,
        metadata,
        num_layers,
    ):
        super().__init__()

        self.comp_emb = nn.Embedding(
            num_components,
            hidden_dim,
        )

        self.op_emb = nn.Embedding(
            num_operators,
            hidden_dim,
        )

        node_types, edge_types = metadata

        self.convs = nn.ModuleList([
            HeteroConv(
                {
                    edge_type: SAGEConv(
                        hidden_dim,
                        hidden_dim,
                    )
                    for edge_type in edge_types
                },
                aggr="sum",
            )
            for _ in range(num_layers)
        ])

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, batch):

        x_dict = {
            "component": self.comp_emb(
                batch["component"].x.view(-1)
            ),
            "operator": self.op_emb(
                batch["operator"].x.view(-1)
            ),
        }

        edge_index_dict = collapse_edge_index_dict(
            batch.edge_index_dict
        )

        for layer_index, conv in enumerate(self.convs):

            x_dict = conv(
                x_dict,
                edge_index_dict,
            )

            if layer_index < len(self.convs) - 1:
                x_dict = {
                    key: F.relu(value)
                    for key, value in x_dict.items()
                }

        num_graphs = batch.num_graphs
        batch_dict = batch.batch_dict

        comp_pool = global_mean_pool(
            x_dict["component"],
            batch_dict["component"],
            size=num_graphs,
        )

        if x_dict["operator"].size(0) > 0:
            op_pool = global_mean_pool(
                x_dict["operator"],
                batch_dict["operator"],
                size=num_graphs,
            )
        else:
            op_pool = torch.zeros_like(comp_pool)

        # E5-SUM pooling.
        graph_emb = comp_pool + op_pool

        return self.classifier(graph_emb)


# ============================================================
# Character identity
# ============================================================

def get_batch_character_ids(batch):

    values = batch.character_id

    if isinstance(values, str):
        values = [values]

    elif isinstance(values, (tuple, list)):
        values = list(values)

    else:
        raise TypeError(
            f"Unexpected character_id type: {type(values)}"
        )

    if len(values) != batch.num_graphs:
        raise ValueError(
            "Character ID count does not match batch size."
        )

    if not all(
        isinstance(value, str) and value
        for value in values
    ):
        raise ValueError("Invalid character_id value.")

    return values


# ============================================================
# Data loading
# ============================================================

def load_split(path, split_name):

    if not path.exists():
        raise FileNotFoundError(
            f"{split_name} dataset not found: {path}"
        )

    dataset = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if not dataset:
        raise ValueError(
            f"{split_name} dataset is empty."
        )

    for index, graph in enumerate(dataset):

        if not hasattr(graph, "character_id"):
            raise ValueError(
                f"{split_name} graph {index} "
                "has no character_id."
            )

        if not hasattr(graph, "y"):
            raise ValueError(
                f"{split_name} graph {index} has no labels."
            )

        if graph.y.shape != (1, NUM_CLASSES):
            raise ValueError(
                f"Invalid label shape in {split_name} "
                f"graph {index}: {tuple(graph.y.shape)}"
            )

    return dataset


def load_datasets():

    train_data = load_split(
        DATA_DIR / "train.pt",
        "train",
    )

    val_data = load_split(
        DATA_DIR / "val.pt",
        "validation",
    )

    test_data = load_split(
        DATA_DIR / "test.pt",
        "test",
    )

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    test_loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    return (
        train_data,
        train_loader,
        val_loader,
        test_loader,
    )


# ============================================================
# Checkpoint loading
# ============================================================

def load_model(seed, train_data):

    checkpoint_path = (
        RUNS_DIR
        / f"E6_none_seed{seed}"
        / "best_model.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"E6 checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    if checkpoint.get("feature_mode") != "none":
        raise ValueError(
            f"Expected E6 feature_mode='none' "
            f"for seed {seed}, got "
            f"{checkpoint.get('feature_mode')!r}."
        )

    if checkpoint.get("num_layers") != NUM_LAYERS:
        raise ValueError(
            f"Unexpected number of layers in seed {seed}: "
            f"{checkpoint.get('num_layers')}"
        )

    with VOCAB_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        vocab = json.load(file)

    num_components = len(vocab["component_vocab"])
    num_operators = len(vocab["operator_vocab"])

    metadata = collapse_metadata(
        train_data[0].metadata()
    )

    model = E7IDSModel(
        hidden_dim=HIDDEN_DIM,
        num_classes=NUM_CLASSES,
        num_components=num_components,
        num_operators=num_operators,
        metadata=metadata,
        num_layers=NUM_LAYERS,
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    return model, checkpoint


# ============================================================
# Collect graph-level predictions
#
# Important:
# We preserve individual alternative predictions here.
# Aggregation happens later, separately for each method.
# ============================================================

def collect_graph_predictions(model, loader, split_name):

    logits_by_character = defaultdict(list)
    labels_by_character = {}

    total_graphs = 0

    model.eval()

    with torch.no_grad():

        for batch in loader:

            batch = batch.to(DEVICE)

            character_ids = get_batch_character_ids(batch)

            logits = model(batch).cpu().numpy()
            labels = batch.y.cpu().numpy()

            if logits.shape != (
                batch.num_graphs,
                NUM_CLASSES,
            ):
                raise ValueError(
                    f"Unexpected logits shape in {split_name}: "
                    f"{logits.shape}"
                )

            for index, character_id in enumerate(character_ids):

                logits_by_character[character_id].append(
                    logits[index].copy()
                )

                current_label = labels[index]

                if character_id in labels_by_character:

                    if not np.array_equal(
                        labels_by_character[character_id],
                        current_label,
                    ):
                        raise ValueError(
                            f"Inconsistent labels for "
                            f"{character_id} in {split_name}."
                        )

                else:
                    labels_by_character[character_id] = (
                        current_label.copy()
                    )

            total_graphs += batch.num_graphs

    character_ids = sorted(logits_by_character)

    if not character_ids:
        raise ValueError(
            f"No character predictions collected for {split_name}."
        )

    graph_logits = [
        np.stack(logits_by_character[character_id])
        for character_id in character_ids
    ]

    labels = np.stack([
        labels_by_character[character_id]
        for character_id in character_ids
    ])

    alternative_counts = np.array([
        len(logits_by_character[character_id])
        for character_id in character_ids
    ])

    if len(character_ids) != len(labels):
        raise RuntimeError(
            f"Character/label count mismatch in {split_name}."
        )

    if int(alternative_counts.sum()) != total_graphs:
        raise RuntimeError(
            f"Graph count mismatch in {split_name}."
        )

    return {
        "character_ids": character_ids,
        "graph_logits": graph_logits,
        "labels": labels,
        "alternative_counts": alternative_counts,
        "num_graphs": total_graphs,
        "num_characters": len(character_ids),
    }


# ============================================================
# Aggregation methods
# ============================================================

def sigmoid(values):

    values = np.clip(
        values,
        -50.0,
        50.0,
    )

    return 1.0 / (1.0 + np.exp(-values))


def aggregate_predictions(prediction_data, method):

    if method not in AGGREGATION_METHODS:
        raise ValueError(
            f"Unknown aggregation method: {method}"
        )

    aggregated_probabilities = []

    for graph_logits in prediction_data["graph_logits"]:

        if method == "mean_logits":

            mean_logits = np.mean(
                graph_logits,
                axis=0,
            )

            probabilities = sigmoid(mean_logits)

        elif method == "mean_probs":

            graph_probabilities = sigmoid(
                graph_logits
            )

            probabilities = np.mean(
                graph_probabilities,
                axis=0,
            )

        aggregated_probabilities.append(
            probabilities
        )

    return np.stack(aggregated_probabilities)


# ============================================================
# Metrics
# ============================================================

def calculate_metrics(probabilities, labels, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(np.int32)

    return {
        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),

        "micro_f1": float(
            f1_score(
                labels,
                predictions,
                average="micro",
                zero_division=0,
            )
        ),

        "macro_precision": float(
            precision_score(
                labels,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),

        "macro_recall": float(
            recall_score(
                labels,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
    }


def calculate_probability_loss(probabilities, labels):

    probabilities = np.clip(
        probabilities,
        1e-7,
        1.0 - 1e-7,
    )

    loss = -(
        labels * np.log(probabilities)
        +
        (1.0 - labels) * np.log(1.0 - probabilities)
    )

    return float(np.mean(loss))


# ============================================================
# Threshold selection
#
# Threshold is selected only on validation data.
# ============================================================

def select_threshold(probabilities, labels):

    best_threshold = None
    best_metrics = None

    for threshold in THRESHOLDS:

        metrics = calculate_metrics(
            probabilities,
            labels,
            float(threshold),
        )

        if (
            best_metrics is None
            or metrics["macro_f1"] > best_metrics["macro_f1"]
        ):
            best_threshold = float(threshold)
            best_metrics = metrics

    return best_threshold, best_metrics


# ============================================================
# Evaluate one seed
# ============================================================

def evaluate_seed(
    seed,
    train_data,
    val_loader,
    test_loader,
):

    print()
    print("=" * 72)
    print(f"E7 | Seed {seed}")
    print("=" * 72)

    set_seed(seed)

    model, checkpoint = load_model(
        seed,
        train_data,
    )

    print(
        f"Loaded E6 checkpoint: "
        f"best epoch={checkpoint['epoch']}, "
        f"validation Macro-F1="
        f"{checkpoint['val_macro_f1']:.6f}"
    )

    print("Collecting validation graph predictions...")

    val_data = collect_graph_predictions(
        model,
        val_loader,
        "validation",
    )

    print(
        f"Validation: {val_data['num_graphs']} graphs, "
        f"{val_data['num_characters']} characters"
    )

    print("Collecting test graph predictions...")

    test_data = collect_graph_predictions(
        model,
        test_loader,
        "test",
    )

    print(
        f"Test: {test_data['num_graphs']} graphs, "
        f"{test_data['num_characters']} characters"
    )

    results = {
        "experiment": EXPERIMENT_NAME,
        "seed": seed,
        "source_checkpoint": (
            f"output/semantic_dataset/runs/"
            f"E6_none_seed{seed}/best_model.pt"
        ),
        "source_checkpoint_epoch": int(
            checkpoint["epoch"]
        ),
        "source_checkpoint_validation_macro_f1": float(
            checkpoint["val_macro_f1"]
        ),
        "validation": {
            "graphs": val_data["num_graphs"],
            "characters": val_data["num_characters"],
            "mean_alternatives_per_character": float(
                np.mean(val_data["alternative_counts"])
            ),
            "max_alternatives_per_character": int(
                np.max(val_data["alternative_counts"])
            ),
        },
        "test": {
            "graphs": test_data["num_graphs"],
            "characters": test_data["num_characters"],
            "mean_alternatives_per_character": float(
                np.mean(test_data["alternative_counts"])
            ),
            "max_alternatives_per_character": int(
                np.max(test_data["alternative_counts"])
            ),
        },
        "methods": {},
    }

    for method in AGGREGATION_METHODS:

        print()
        print(f"Evaluating aggregation: {method}")

        val_probabilities = aggregate_predictions(
            val_data,
            method,
        )

        test_probabilities = aggregate_predictions(
            test_data,
            method,
        )

        threshold, val_metrics = select_threshold(
            val_probabilities,
            val_data["labels"],
        )

        test_metrics = calculate_metrics(
            test_probabilities,
            test_data["labels"],
            threshold,
        )

        test_loss = calculate_probability_loss(
            test_probabilities,
            test_data["labels"],
        )

        results["methods"][method] = {
            "selected_threshold": threshold,
            "validation": {
                **val_metrics,
            },
            "test": {
                "loss": test_loss,
                **test_metrics,
            },
        }

        print(
            f"  Validation Macro-F1: "
            f"{val_metrics['macro_f1']:.6f}"
        )

        print(
            f"  Selected threshold: {threshold:.2f}"
        )

        print(
            f"  Test Macro-F1: "
            f"{test_metrics['macro_f1']:.6f}"
        )

        print(
            f"  Test Micro-F1: "
            f"{test_metrics['micro_f1']:.6f}"
        )

    return results


# ============================================================
# Aggregate results across seeds
# ============================================================

def summarize_results(seed_results):

    metrics = (
        "macro_f1",
        "micro_f1",
        "macro_precision",
        "macro_recall",
        "loss",
    )

    summary = {
        "experiment": EXPERIMENT_NAME,
        "seeds": list(SEEDS),
        "num_seeds": len(seed_results),
        "methods": {},
    }

    for method in AGGREGATION_METHODS:

        method_summary = {}

        for metric in metrics:

            values = []

            for result in seed_results:

                test_results = result["methods"][method]["test"]

                if metric == "loss":
                    value = test_results["loss"]
                else:
                    value = test_results[metric]

                values.append(float(value))

            method_summary[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "values": values,
            }

        threshold_values = [
            result["methods"][method]["selected_threshold"]
            for result in seed_results
        ]

        validation_macro_values = [
            result["methods"][method]["validation"]["macro_f1"]
            for result in seed_results
        ]

        method_summary["selected_threshold"] = {
            "values": threshold_values,
            "mean": float(np.mean(threshold_values)),
        }

        method_summary["validation_macro_f1"] = {
            "mean": float(np.mean(validation_macro_values)),
            "std": float(
                np.std(validation_macro_values, ddof=1)
            ),
            "values": validation_macro_values,
        }

        summary["methods"][method] = method_summary

    mean_logits_macro = summary["methods"]["mean_logits"]["macro_f1"]["mean"]
    mean_probs_macro = summary["methods"]["mean_probs"]["macro_f1"]["mean"]

    summary["comparison"] = {
        "macro_f1_difference_mean_probs_minus_mean_logits": (
            mean_probs_macro - mean_logits_macro
        ),
        "interpretation_note": (
            "Positive values favor mean_probs; negative values favor "
            "mean_logits. Results are descriptive across three seeds."
        ),
    }

    return summary


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 72)
    print("E7: Alternative IDS Aggregation")
    print("=" * 72)

    print(f"Device: {DEVICE}")
    print(f"Seeds: {SEEDS}")
    print(f"Methods: {AGGREGATION_METHODS}")

    # Protect existing results from accidental overwrite.
    if SUMMARY_PATH.exists():
        raise FileExistsError(
            f"E7 summary already exists: {SUMMARY_PATH}\n"
            "Move or remove the previous E7 output directory "
            "deliberately before running again."
        )

    for seed in SEEDS:

        report_path = (
            OUTPUT_DIR
            / f"seed{seed}"
            / "training_report.json"
        )

        if report_path.exists():
            raise FileExistsError(
                f"E7 report already exists: {report_path}"
            )

    print("\nLoading datasets...")

    (
        train_data,
        train_loader,
        val_loader,
        test_loader,
    ) = load_datasets()

    print(
        f"Train graphs: {len(train_data)}"
    )

    print(
        f"Validation graphs: {len(val_loader.dataset)}"
    )

    print(
        f"Test graphs: {len(test_loader.dataset)}"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    seed_results = []

    for seed in SEEDS:

        result = evaluate_seed(
            seed=seed,
            train_data=train_data,
            val_loader=val_loader,
            test_loader=test_loader,
        )

        seed_dir = OUTPUT_DIR / f"seed{seed}"
        seed_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        report_path = seed_dir / "training_report.json"

        with report_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                result,
                file,
                ensure_ascii=False,
                indent=2,
            )

        seed_results.append(result)

        print(
            f"\nSaved seed {seed} report: {report_path}"
        )

    summary = summarize_results(seed_results)

    summary["seed_results"] = seed_results

    with SUMMARY_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print("=" * 72)
    print("E7 SUMMARY")
    print("=" * 72)

    for method in AGGREGATION_METHODS:

        method_summary = summary["methods"][method]

        print()
        print(method)

        for metric in (
            "macro_f1",
            "micro_f1",
            "macro_precision",
            "macro_recall",
            "loss",
        ):

            item = method_summary[metric]

            print(
                f"  {metric}: "
                f"{item['mean']:.6f} "
                f"+/- {item['std']:.6f}"
            )

        print(
            "  thresholds: "
            f"{method_summary['selected_threshold']['values']}"
        )

    print()
    print(
        "Macro-F1 difference "
        "(mean_probs - mean_logits): "
        f"{summary['comparison']['macro_f1_difference_mean_probs_minus_mean_logits']:+.6f}"
    )

    print()
    print(f"Full summary saved to: {SUMMARY_PATH}")

    print("\nE7 completed successfully.")


if __name__ == "__main__":
    main()
