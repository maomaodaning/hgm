
import json
import random
from collections import Counter, defaultdict
from functools import lru_cache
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
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv, global_mean_pool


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
SEED = 21

RUN_DIR = DATA_DIR / "runs" / f"E2_no_operators_seed{SEED}"
CHECKPOINT_PATH = RUN_DIR / "best_model.pt"
REPORT_PATH = RUN_DIR / "training_report.json"
TRANSFORM_REPORT_PATH = RUN_DIR / "transform_report.json"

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
# Operator removal / graph projection
# ============================================================


def remove_operators(graph):
    """
    Project the heterogeneous IDS tree onto component nodes.

    Components from different immediate branches of the same
    operator are connected by bidirectional edges.
    """

    num_components = graph["component"].num_nodes
    num_operators = graph["operator"].num_nodes

    if num_components <= 0:
        raise ValueError("Graph has no component nodes.")

    children = {
        ("component", i): []
        for i in range(num_components)
    }

    children.update({
        ("operator", i): []
        for i in range(num_operators)
    })

    # Build adjacency using forward edges only.
    for edge_type, edge_index in graph.edge_index_dict.items():

        source_type, relation, target_type = edge_type

        # Use only forward edges.
        # Reverse relations must not be added to the tree adjacency.
        if source_type != "operator":
            continue

        if relation.startswith("rev_"):
            continue

        if target_type not in ("component", "operator"):
            raise ValueError(
                f"Unexpected target node type: {target_type}"
            )

        for source, target in edge_index.t().tolist():

            source_node = ("operator", source)
            target_node = (target_type, target)

            if source_node not in children:
                raise ValueError(
                    f"Invalid operator index: {source}"
                )

            if target_node not in children:
                raise ValueError(
                    f"Invalid target node: {target_node}"
                )

            children[source_node].append(target_node)

    # Determine the unique root.
    component_roots = (
        graph["component"].is_root
        .nonzero(as_tuple=True)[0].tolist()
    )

    operator_roots = (
        graph["operator"].is_root
        .nonzero(as_tuple=True)[0].tolist()
    )

    roots = (
        [("component", i) for i in component_roots]
        + [("operator", i) for i in operator_roots]
    )

    if len(roots) != 1:
        raise ValueError(
            f"Expected exactly one root, got {len(roots)}"
        )

    root = roots[0]

    # Iterative DFS avoids Python recursion limits.
    # State 0 = unseen, 1 = visiting, 2 = completed.
    state = {
        node: 0
        for node in children
    }

    component_sets = {}
    stack = [(root, False)]

    while stack:

        node, exiting = stack.pop()

        if exiting:

            descendants = set()

            for child in children[node]:

                if child not in component_sets:
                    raise ValueError(
                        f"Child was not processed: {child}"
                    )

                descendants.update(component_sets[child])

            if node[0] == "component":
                descendants.add(node[1])

            component_sets[node] = frozenset(descendants)
            state[node] = 2
            continue

        if state[node] == 1:
            raise ValueError(
                f"Cycle detected at node {node}"
            )

        if state[node] == 2:
            raise ValueError(
                f"Node has multiple parents or is revisited: {node}"
            )

        state[node] = 1
        stack.append((node, True))

        for child in reversed(children[node]):

            if state[child] == 1:
                raise ValueError(
                    f"Cycle detected: {node} -> {child}"
                )

            if state[child] == 2:
                raise ValueError(
                    f"Node has multiple parents: {child}"
                )

            stack.append((child, False))

    # Every node must belong to the rooted tree.
    unvisited = [
        node
        for node, node_state in state.items()
        if node_state != 2
    ]

    if unvisited:
        raise ValueError(
            f"Unreachable nodes detected: {unvisited[:10]}"
        )

    expected_components = frozenset(
        range(num_components)
    )

    if component_sets[root] != expected_components:
        raise ValueError(
            "Root does not cover all component nodes."
        )

    # Project each operator's immediate branches
    # onto their component leaves.
    edge_pairs = set()

    for operator_index in range(num_operators):

        operator_node = ("operator", operator_index)

        branches = [
            component_sets[child]
            for child in children[operator_node]
        ]

        if len(branches) not in (2, 3):
            raise ValueError(
                f"Operator {operator_index} has "
                f"{len(branches)} branches."
            )

        if any(not branch for branch in branches):
            raise ValueError(
                f"Operator {operator_index} has an empty branch."
            )

        for i in range(len(branches)):

            for j in range(i + 1, len(branches)):

                for source in branches[i]:

                    for target in branches[j]:

                        if source == target:
                            raise ValueError(
                                "Component appears in multiple branches."
                            )

                        edge_pairs.add((source, target))
                        edge_pairs.add((target, source))

    if edge_pairs:

        edge_index = torch.tensor(
            sorted(edge_pairs),
            dtype=torch.long,
        ).t().contiguous()

    else:

        edge_index = torch.empty(
            (2, 0),
            dtype=torch.long,
        )

    data = Data(
        x=graph["component"].x.view(-1).clone(),
        edge_index=edge_index,
        num_nodes=num_components,
        y=graph.y.clone(),
    )

    data.graph_id = graph.graph_id
    data.character_id = graph.character_id

    return data


# ============================================================
# Transformation audit
# ============================================================

def get_graph_statistics(graph):

    num_nodes = graph.num_nodes
    num_edges = graph.edge_index.size(1)

    degrees = torch.zeros(
        num_nodes,
        dtype=torch.long,
    )

    if num_edges > 0:
        degrees.index_add_(
            0,
            graph.edge_index[0],
            torch.ones(num_edges, dtype=torch.long),
        )

    isolated_nodes = int((degrees == 0).sum().item())

    # Count connected components with Union-Find.
    parent = list(range(num_nodes))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        root_a = find(a)
        root_b = find(b)

        if root_a != root_b:
            parent[root_b] = root_a

    for source, target in graph.edge_index.t().tolist():
        union(source, target)

    connected_components = len({
        find(i)
        for i in range(num_nodes)
    })

    return {
        "component_nodes": num_nodes,
        "directed_edges": num_edges,
        "isolated_nodes": isolated_nodes,
        "connected_components": connected_components,
    }


def transform_dataset(dataset, split_name):

    transformed = []

    edge_counts = []
    node_counts = []
    isolated_counts = []
    connected_component_counts = []

    for index, graph in enumerate(dataset):

        converted = remove_operators(graph)

        if converted.x.numel() != graph["component"].num_nodes:
            raise ValueError(
                f"{split_name} graph {index}: "
                "component count mismatch."
            )

        if converted.y.shape != (1, NUM_CLASSES):
            raise ValueError(
                f"{split_name} graph {index}: "
                f"invalid label shape {converted.y.shape}."
            )

        if converted.character_id != graph.character_id:
            raise ValueError(
                f"{split_name} graph {index}: "
                "character identity changed."
            )

        if converted.graph_id != graph.graph_id:
            raise ValueError(
                f"{split_name} graph {index}: "
                "graph identity changed."
            )

        # Every edge must have a reverse counterpart.
        edge_set = set(
            map(
                tuple,
                converted.edge_index.t().tolist(),
            )
        )

        for source, target in edge_set:

            if (target, source) not in edge_set:
                raise ValueError(
                    f"{split_name} graph {index}: "
                    "asymmetric edge detected."
                )

        stats = get_graph_statistics(converted)

        node_counts.append(stats["component_nodes"])
        edge_counts.append(stats["directed_edges"])
        isolated_counts.append(stats["isolated_nodes"])
        connected_component_counts.append(
            stats["connected_components"]
        )

        transformed.append(converted)

    report = {
        "graphs": len(transformed),
        "component_nodes": {
            "total": sum(node_counts),
            "min": min(node_counts),
            "max": max(node_counts),
            "mean": round(float(np.mean(node_counts)), 4),
        },
        "directed_edges": {
            "total": sum(edge_counts),
            "min": min(edge_counts),
            "max": max(edge_counts),
            "mean": round(float(np.mean(edge_counts)), 4),
        },
        "isolated_nodes": {
            "total": sum(isolated_counts),
            "graphs_with_isolated_nodes": sum(
                value > 0 for value in isolated_counts
            ),
        },
        "connected_components": {
            "max": max(connected_component_counts),
            "graphs_with_multiple_components": sum(
                value > 1
                for value in connected_component_counts
            ),
        },
        "validation": {
            "identity_preserved": True,
            "labels_preserved": True,
            "edges_bidirectional": True,
            "root_covers_all_components": True,
        },
    }

    print(
        f"{split_name}: "
        f"{len(transformed)} graphs, "
        f"{sum(edge_counts)} directed edges"
    )

    return transformed, report


# ============================================================
# Component-only GNN
# ============================================================

class ComponentOnlyIDSModel(nn.Module):

    def __init__(
        self,
        hidden_dim,
        num_classes,
        num_components,
    ):
        super().__init__()

        self.comp_emb = nn.Embedding(
            num_components,
            hidden_dim,
        )

        self.conv1 = SAGEConv(
            hidden_dim,
            hidden_dim,
        )

        self.conv2 = SAGEConv(
            hidden_dim,
            hidden_dim,
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        x,
        edge_index,
        batch,
        num_graphs,
    ):

        x = self.comp_emb(x.view(-1))

        x = F.relu(
            self.conv1(x, edge_index)
        )

        x = self.conv2(x, edge_index)

        graph_emb = global_mean_pool(
            x,
            batch,
            size=num_graphs,
        )

        return self.classifier(graph_emb)


# ============================================================
# Data loading
# ============================================================

def load_data():

    print("Loading original heterogeneous datasets...")

    train_original = torch.load(
        DATA_DIR / "train.pt",
        map_location="cpu",
        weights_only=False,
    )

    val_original = torch.load(
        DATA_DIR / "val.pt",
        map_location="cpu",
        weights_only=False,
    )

    test_original = torch.load(
        DATA_DIR / "test.pt",
        map_location="cpu",
        weights_only=False,
    )

    if not train_original or not val_original or not test_original:
        raise ValueError("Datasets must be non-empty.")

    for split_name, dataset in (
        ("train", train_original),
        ("validation", val_original),
        ("test", test_original),
    ):

        for index, graph in enumerate(dataset):

            if not hasattr(graph, "character_id"):
                raise ValueError(
                    f"{split_name} graph {index} "
                    "has no character_id."
                )

            if not hasattr(graph, "graph_id"):
                raise ValueError(
                    f"{split_name} graph {index} "
                    "has no graph_id."
                )

            if not hasattr(graph, "y"):
                raise ValueError(
                    f"{split_name} graph {index} has no labels."
                )

            if graph.y.shape != (1, NUM_CLASSES):
                raise ValueError(
                    f"Invalid label shape: {graph.y.shape}"
                )

    print("Projecting graphs onto component nodes...")

    train_data, train_report = transform_dataset(
        train_original,
        "train",
    )

    val_data, val_report = transform_dataset(
        val_original,
        "validation",
    )

    test_data, test_report = transform_dataset(
        test_original,
        "test",
    )

    transform_report = {
        "experiment": "E2_no_operators",
        "transformation": (
            "component-only projection with bidirectional "
            "cross-branch connections"
        ),
        "splits": {
            "train": train_report,
            "validation": val_report,
            "test": test_report,
        },
    }

    with TRANSFORM_REPORT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            transform_report,
            file,
            ensure_ascii=False,
            indent=2,
        )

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

    return (
        train_data,
        train_loader,
        val_loader,
        test_loader,
    )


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
        raise ValueError("Invalid character_id.")

    return values


# ============================================================
# Training
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    train_char_counts,
):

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

        logits = model(
            batch.x,
            batch.edge_index,
            batch.batch,
            batch.num_graphs,
        )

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

            logits = model(
                batch.x,
                batch.edge_index,
                batch.batch,
                batch.num_graphs,
            )

            logits = logits.cpu()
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
                            f"Inconsistent labels for {character_id}"
                        )

                else:
                    labels_by_character[character_id] = (
                        current_label
                    )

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
# Metrics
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

    print(f"Device: {DEVICE}")
    print(f"Experiment: E2_no_operators")
    print(f"Seed: {SEED}")

    (
        train_data,
        train_loader,
        val_loader,
        test_loader,
    ) = load_data()

    # print("Transformation audit passed.")
    # print(json.dumps(
    #     json.load(open(TRANSFORM_REPORT_PATH, encoding="utf-8")),
    #     ensure_ascii=False,
    #     indent=2,
    # ))

    train_char_counts = Counter(
        graph.character_id
        for graph in train_data
    )

    with VOCAB_PATH.open("r", encoding="utf-8") as file:
        vocab = json.load(file)

    num_components = len(vocab["component_vocab"])

    print(f"Training graphs: {len(train_data)}")
    print(f"Training characters: {len(train_char_counts)}")
    print(f"Component vocabulary: {num_components}")

    model = ComponentOnlyIDSModel(
        hidden_dim=HIDDEN_DIM,
        num_classes=NUM_CLASSES,
        num_components=num_components,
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

        _, val_logits, val_labels = (
            collect_character_predictions(
                model,
                val_loader,
            )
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
                "experiment": "E2_no_operators",
                "config": {
                    "hidden_dim": HIDDEN_DIM,
                    "num_classes": NUM_CLASSES,
                    "num_components": num_components,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LR,
                    "seed": SEED,
                    "epochs": EPOCHS,
                    "graph_mode": "component_only",
                },
            }

            torch.save(
                checkpoint,
                CHECKPOINT_PATH,
            )

            print(
                "  --> Best E2 checkpoint saved "
                f"(Macro F1: {best_val_f1:.4f})"
            )

    # --------------------------------------------------------
    # Final test evaluation
    # --------------------------------------------------------

    print("\nTraining completed.")
    print("Loading best E2 checkpoint...")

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
        "experiment": "E2_no_operators",
        "seed": SEED,
        "best_epoch": checkpoint["epoch"],
        "best_validation_macro_f1": checkpoint["val_macro_f1"],
        "selected_threshold": threshold,
        "test_characters": len(test_char_ids),
        "test_loss": test_loss,
        **test_metrics,
    }

    with REPORT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\nFinal E2 test results:")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
