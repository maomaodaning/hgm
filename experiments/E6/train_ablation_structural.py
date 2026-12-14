import os
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import f1_score, precision_score, recall_score
from torch_geometric.loader import DataLoader
from torch_geometric.nn import HeteroConv, SAGEConv, global_mean_pool


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "output/semantic_dataset"
VOCAB_PATH = PROJECT_ROOT / "output/graph_dataset/vocab.json"

BATCH_SIZE = 64
HIDDEN_DIM = 128
NUM_CLASSES = 20
EPOCHS = 30
LR = 0.001
DROPOUT = 0.2

DEPTH = 2
SEED = int(os.environ.get("E6_SEED", "42"))
FEATURE_MODE = os.environ.get("E6_FEATURE_MODE", "none")

VALID_FEATURE_MODES = ("none", "depth", "root")
VALID_SEEDS = (7, 21, 42)

if FEATURE_MODE not in VALID_FEATURE_MODES:
    raise ValueError(
        f"Invalid E6_FEATURE_MODE={FEATURE_MODE!r}; "
        f"expected one of {VALID_FEATURE_MODES}."
    )

if SEED not in VALID_SEEDS:
    raise ValueError(
        f"Invalid E6_SEED={SEED}; expected one of {VALID_SEEDS}."
    )

# The audited IDS corpus has maximum node depth 6.
# Keep this fixed across all splits and experiments.
MAX_NODE_DEPTH = 6

RUN_DIR = DATA_DIR / "runs" / f"E6_{FEATURE_MODE}_seed{SEED}"
CHECKPOINT_PATH = RUN_DIR / "best_model.pt"
REPORT_PATH = RUN_DIR / "training_report.json"

THRESHOLDS = np.arange(0.10, 0.91, 0.05)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Relation collapsing (same relation treatment as E1/E5)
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
            tensor for tensor in tensors
            if tensor.size(1) > 0
        ]

        if non_empty:
            result[edge_type] = torch.cat(non_empty, dim=1)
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
# Heterogeneous IDS GNN with optional structural feature
# ============================================================

class StructuralFeatureIDSModel(nn.Module):
    """
    E6 uses the E1/E5 untyped heterogeneous GNN architecture.

    FEATURE_MODE:
      none  - token embeddings only (control)
      depth - add a learned embedding of each node's IDS depth
      root  - add a learned embedding of each node's is_root flag

    The selected structural embedding is added to both component and
    operator token embeddings before message passing.
    """

    def __init__(
        self,
        hidden_dim,
        num_classes,
        num_components,
        num_operators,
        metadata,
        num_layers,
        feature_mode,
    ):
        super().__init__()

        self.feature_mode = feature_mode
        self.hidden_dim = hidden_dim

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

        if feature_mode == "depth":
            self.depth_emb = nn.Embedding(
                MAX_NODE_DEPTH + 1,
                hidden_dim,
            )
        elif feature_mode == "root":
            self.root_emb = nn.Embedding(
                2,
                hidden_dim,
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

        if self.feature_mode == "depth":
            for node_type in ("component", "operator"):
                depth = batch[node_type].depth.view(-1).long()

                if depth.numel() > 0:
                    if int(depth.min()) < 0 or int(depth.max()) > MAX_NODE_DEPTH:
                        raise ValueError(
                            f"Depth outside [0, {MAX_NODE_DEPTH}] "
                            f"for node type {node_type}."
                        )

                x_dict[node_type] = (
                    x_dict[node_type] + self.depth_emb(depth)
                )

        elif self.feature_mode == "root":
            for node_type in ("component", "operator"):
                is_root = (
                    batch[node_type].is_root.view(-1).long()
                )

                if is_root.numel() > 0:
                    if not torch.all(
                        (is_root == 0) | (is_root == 1)
                    ):
                        raise ValueError(
                            f"Invalid is_root values for {node_type}."
                        )

                x_dict[node_type] = (
                    x_dict[node_type] + self.root_emb(is_root)
                )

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

        # Keep E5-SUM pooling unchanged.
        graph_emb = comp_pool + op_pool

        return self.classifier(graph_emb)


# ============================================================
# Data loading and structural-data validation
# ============================================================

def validate_graph(graph, split_name, index):
    if not hasattr(graph, "character_id"):
        raise ValueError(
            f"{split_name} graph {index} has no character_id."
        )

    if not hasattr(graph, "y"):
        raise ValueError(
            f"{split_name} graph {index} has no labels."
        )

    if graph.y.shape != (1, NUM_CLASSES):
        raise ValueError(
            f"Invalid label shape in {split_name} graph {index}: "
            f"{tuple(graph.y.shape)}"
        )

    for node_type in ("component", "operator"):
        store = graph[node_type]

        if not hasattr(store, "depth"):
            raise ValueError(
                f"{split_name} graph {index} {node_type} store "
                "has no depth attribute."
            )

        if not hasattr(store, "is_root"):
            raise ValueError(
                f"{split_name} graph {index} {node_type} store "
                "has no is_root attribute."
            )

        if store.depth.numel() != store.num_nodes:
            raise ValueError(
                f"Depth length mismatch in {split_name} graph {index} "
                f"({node_type})."
            )

        if store.is_root.numel() != store.num_nodes:
            raise ValueError(
                f"is_root length mismatch in {split_name} graph {index} "
                f"({node_type})."
            )

        if store.depth.numel() > 0:
            if int(store.depth.min()) < 0:
                raise ValueError("Negative node depth encountered.")

            if int(store.depth.max()) > MAX_NODE_DEPTH:
                raise ValueError(
                    f"Observed depth {int(store.depth.max())} exceeds "
                    f"MAX_NODE_DEPTH={MAX_NODE_DEPTH}."
                )

        if store.is_root.numel() > 0:
            flags = store.is_root.bool()
            if not torch.all((flags == 0) | (flags == 1)):
                raise ValueError("Invalid is_root flag encountered.")


def load_data():
    train_data = torch.load(
        DATA_DIR / "train.pt",
        map_location="cpu",
        weights_only=False,
    )
    val_data = torch.load(
        DATA_DIR / "val.pt",
        map_location="cpu",
        weights_only=False,
    )
    test_data = torch.load(
        DATA_DIR / "test.pt",
        map_location="cpu",
        weights_only=False,
    )

    if not train_data or not val_data or not test_data:
        raise ValueError("Train, validation and test datasets must be non-empty.")

    for split_name, dataset in (
        ("train", train_data),
        ("validation", val_data),
        ("test", test_data),
    ):
        for index, graph in enumerate(dataset):
            validate_graph(graph, split_name, index)

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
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

    return train_data, train_loader, val_loader, test_loader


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
# Training
# ============================================================

def train_one_epoch(model, loader, optimizer, train_char_counts):
    model.train()

    total_loss = 0.0
    total_graphs = 0

    for batch in loader:
        batch = batch.to(DEVICE)
        character_ids = get_batch_character_ids(batch)

        weights = torch.tensor(
            [
                1.0 / train_char_counts[char_id]
                for char_id in character_ids
            ],
            dtype=torch.float32,
            device=DEVICE,
        )

        optimizer.zero_grad()

        logits = model(batch)

        per_graph_loss = F.binary_cross_entropy_with_logits(
            logits,
            batch.y,
            reduction="none",
        ).mean(dim=1)

        loss = (per_graph_loss * weights).mean()

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs
        total_graphs += batch.num_graphs

    return total_loss / total_graphs


# ============================================================
# Character-level aggregation
# ============================================================

def collect_character_predictions(model, loader):
    model.eval()

    logits_by_character = defaultdict(list)
    labels_by_character = {}

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            character_ids = get_batch_character_ids(batch)

            logits = model(batch).cpu()
            labels = batch.y.cpu()

            for index, character_id in enumerate(character_ids):
                logits_by_character[character_id].append(
                    logits[index].numpy()
                )

                current_label = labels[index].numpy()

                if character_id in labels_by_character:
                    if not np.array_equal(
                        labels_by_character[character_id],
                        current_label,
                    ):
                        raise ValueError(
                            f"Inconsistent labels for {character_id}."
                        )
                else:
                    labels_by_character[character_id] = current_label

    character_ids = sorted(logits_by_character)

    aggregated_logits = np.stack([
        np.mean(logits_by_character[char_id], axis=0)
        for char_id in character_ids
    ])

    labels = np.stack([
        labels_by_character[char_id]
        for char_id in character_ids
    ])

    return character_ids, aggregated_logits, labels


# ============================================================
# Metrics and threshold selection
# ============================================================

def calculate_metrics(logits, labels, threshold):
    probabilities = 1.0 / (
        1.0 + np.exp(-np.clip(logits, -50, 50))
    )
    predictions = (
        probabilities >= threshold
    ).astype(np.int32)

    return {
        "macro_f1": f1_score(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "micro_f1": f1_score(
            labels,
            predictions,
            average="micro",
            zero_division=0,
        ),
        "macro_precision": precision_score(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "macro_recall": recall_score(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        ),
    }


def select_threshold(logits, labels):
    best_threshold = None
    best_metrics = None

    for threshold in THRESHOLDS:
        metrics = calculate_metrics(
            logits,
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


def calculate_character_loss(logits, labels):
    logits_tensor = torch.tensor(
        logits,
        dtype=torch.float32,
    )
    labels_tensor = torch.tensor(
        labels,
        dtype=torch.float32,
    )

    return F.binary_cross_entropy_with_logits(
        logits_tensor,
        labels_tensor,
    ).item()


# ============================================================
# Main
# ============================================================

def main():
    set_seed(SEED)

    RUN_DIR.mkdir(parents=True, exist_ok=True)

    if REPORT_PATH.exists():
        raise FileExistsError(
            f"Report already exists: {REPORT_PATH}. "
            "Use a new run directory or remove the old run deliberately."
        )

    print(f"Device: {DEVICE}")
    print(f"Experiment: E6_structural_features")
    print(f"Feature mode: {FEATURE_MODE}")
    print(f"Seed: {SEED}")
    print("Loading datasets...")

    (
        train_data,
        train_loader,
        val_loader,
        test_loader,
    ) = load_data()

    train_char_counts = Counter(
        graph.character_id
        for graph in train_data
    )

    metadata = collapse_metadata(
        train_data[0].metadata()
    )

    with VOCAB_PATH.open("r", encoding="utf-8") as file:
        vocab = json.load(file)

    num_components = len(vocab["component_vocab"])
    num_operators = len(vocab["operator_vocab"])

    print(f"Training graphs: {len(train_data)}")
    print(f"Training characters: {len(train_char_counts)}")
    print(f"Components: {num_components}")
    print(f"Operators: {num_operators}")
    print(f"Layers: {DEPTH}")
    print(f"Feature mode: {FEATURE_MODE}")
    print(f"Collapsed edge types: {metadata[1]}")

    model = StructuralFeatureIDSModel(
        hidden_dim=HIDDEN_DIM,
        num_classes=NUM_CLASSES,
        num_components=num_components,
        num_operators=num_operators,
        metadata=metadata,
        num_layers=DEPTH,
        feature_mode=FEATURE_MODE,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
    )

    best_val_f1 = float("-inf")

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            train_char_counts,
        )

        _, val_logits, val_labels = collect_character_predictions(
            model,
            val_loader,
        )

        val_threshold, val_metrics = select_threshold(
            val_logits,
            val_labels,
        )

        val_loss = calculate_character_loss(
            val_logits,
            val_labels,
        )

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Macro F1: {val_metrics['macro_f1']:.4f} | "
            f"Val Micro F1: {val_metrics['micro_f1']:.4f} | "
            f"Threshold: {val_threshold:.2f}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_macro_f1": best_val_f1,
                "val_micro_f1": val_metrics["micro_f1"],
                "threshold": val_threshold,
                "experiment": "E6_structural_features",
                "feature_mode": FEATURE_MODE,
                "num_layers": DEPTH,
                "config": {
                    "hidden_dim": HIDDEN_DIM,
                    "num_classes": NUM_CLASSES,
                    "num_components": num_components,
                    "num_operators": num_operators,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LR,
                    "dropout": DROPOUT,
                    "seed": SEED,
                    "epochs": EPOCHS,
                    "num_layers": DEPTH,
                    "relation_mode": "collapsed",
                    "pooling": "sum",
                    "feature_mode": FEATURE_MODE,
                    "max_node_depth": MAX_NODE_DEPTH,
                },
            }

            torch.save(
                checkpoint,
                CHECKPOINT_PATH,
            )

            print(
                "  --> Best checkpoint saved "
                f"(Validation Macro-F1: {best_val_f1:.4f})"
            )

    # --------------------------------------------------------
    # Final test evaluation
    # --------------------------------------------------------

    print("\nTraining completed.")
    print("Loading best checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    test_char_ids, test_logits, test_labels = (
        collect_character_predictions(
            model,
            test_loader,
        )
    )

    threshold = checkpoint["threshold"]

    test_metrics = calculate_metrics(
        test_logits,
        test_labels,
        threshold,
    )

    test_loss = calculate_character_loss(
        test_logits,
        test_labels,
    )

    results = {
        "experiment": "E6_structural_features",
        "feature_mode": FEATURE_MODE,
        "num_layers": DEPTH,
        "pooling": "sum",
        "best_epoch": checkpoint["epoch"],
        "best_validation_macro_f1": checkpoint["val_macro_f1"],
        "selected_threshold": threshold,
        "test_characters": len(test_char_ids),
        "test_loss": test_loss,
        **test_metrics,
    }

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\nFinal E6 test results:")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
