
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sklearn.metrics import f1_score, precision_score, recall_score
from torch_geometric.loader import DataLoader

from model import HeteroIDSModel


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

RUN_DIR = DATA_DIR / "runs" / f"E0_typed_seed{SEED}"
CHECKPOINT_PATH = RUN_DIR / "best_model.pt"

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
# Data loading
# ============================================================

def load_data():
    print("Loading datasets...")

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
                    f"Invalid label shape in {split_name}, graph {index}: "
                    f"{tuple(graph.y.shape)}"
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

    return train_data, train_loader, val_loader, test_loader


# ============================================================
# Batch identity handling
# ============================================================

def get_batch_character_ids(batch):
    values = batch.character_id

    if isinstance(values, str):
        values = [values]
    elif isinstance(values, (tuple, list)):
        values = list(values)
    else:
        raise TypeError(
            "Unexpected batch.character_id type: "
            f"{type(values).__name__}"
        )

    if len(values) != batch.num_graphs:
        raise ValueError(
            "Character ID count does not match batch graph count: "
            f"{len(values)} != {batch.num_graphs}"
        )

    if not all(isinstance(value, str) and value for value in values):
        raise ValueError("Invalid character_id in batch.")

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

        # Each character has total weight 1 across its alternatives.
        weights = torch.tensor(
            [1.0 / train_char_counts[char_id] for char_id in character_ids],
            dtype=torch.float32,
            device=DEVICE,
        )

        optimizer.zero_grad()

        logits = model(
            batch.x_dict,
            batch.edge_index_dict,
            batch.batch_dict,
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
                batch.x_dict,
                batch.edge_index_dict,
                batch.batch_dict,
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
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
    predictions = (probabilities >= threshold).astype(np.int32)

    return {
        "macro_f1": f1_score(
            labels, predictions, average="macro", zero_division=0
        ),
        "micro_f1": f1_score(
            labels, predictions, average="micro", zero_division=0
        ),
        "macro_precision": precision_score(
            labels, predictions, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            labels, predictions, average="macro", zero_division=0
        ),
    }


def select_threshold(logits, labels):
    best_threshold = None
    best_metrics = None

    for threshold in THRESHOLDS:
        metrics = calculate_metrics(logits, labels, float(threshold))

        if (
            best_metrics is None
            or metrics["macro_f1"] > best_metrics["macro_f1"]
        ):
            best_threshold = float(threshold)
            best_metrics = metrics

    return best_threshold, best_metrics


def calculate_character_loss(logits, labels):
    logits_tensor = torch.tensor(logits, dtype=torch.float32)
    labels_tensor = torch.tensor(labels, dtype=torch.float32)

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

    train_data, train_loader, val_loader, test_loader = load_data()

    train_char_counts = Counter(
        graph.character_id for graph in train_data
    )

    metadata = train_data[0].metadata()

    with VOCAB_PATH.open("r", encoding="utf-8") as f:
        vocab = json.load(f)

    num_components = len(vocab["component_vocab"])
    num_operators = len(vocab["operator_vocab"])

    print(f"Device: {DEVICE}")
    print(f"Training graphs: {len(train_data)}")
    print(f"Training characters: {len(train_char_counts)}")
    print(f"Components: {num_components}")
    print(f"Operators: {num_operators}")

    model = HeteroIDSModel(
        hidden_dim=HIDDEN_DIM,
        num_classes=NUM_CLASSES,
        num_components=num_components,
        num_operators=num_operators,
        metadata=metadata,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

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

        val_char_ids, val_logits, val_labels = (
            collect_character_predictions(model, val_loader)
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
                "config": {
                    "hidden_dim": HIDDEN_DIM,
                    "num_classes": NUM_CLASSES,
                    "num_components": num_components,
                    "num_operators": num_operators,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LR,
                    "seed": SEED,
                },
            }

            torch.save(checkpoint, CHECKPOINT_PATH)

            print(
                f"  --> Best checkpoint saved "
                f"(Macro F1: {best_val_f1:.4f})"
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

    model.load_state_dict(checkpoint["model_state_dict"])

    test_char_ids, test_logits, test_labels = (
        collect_character_predictions(model, test_loader)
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
        "best_epoch": checkpoint["epoch"],
        "best_validation_macro_f1": checkpoint["val_macro_f1"],
        "selected_threshold": threshold,
        "test_characters": len(test_char_ids),
        "test_loss": test_loss,
        **test_metrics,
    }

    with (RUN_DIR / "training_report.json").open(
    "w", encoding="utf-8"
    ) as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\nFinal character-level test results:")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
