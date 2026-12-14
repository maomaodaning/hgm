import json
import torch
import random
from collections import Counter, defaultdict
from pathlib import Path

# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_PATH = PROJECT_ROOT / "output/graph_dataset/graphs.pt"
METADATA_PATH = PROJECT_ROOT / "output/graph_dataset/metadata.json"
SEMANTIC_LABELS_PATH = PROJECT_ROOT / "data/semantic_labels.json"

SOURCE_VOCAB_PATH = PROJECT_ROOT / "output/graph_dataset/vocab.json"
OUTPUT_DIR = PROJECT_ROOT / "output/semantic_dataset_inductive"

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

NUM_CLASSES = 20
SEED = 42


# ============================================================
# Loading and validation
# ============================================================

def load_metadata(path):
    if not path.exists():
        raise FileNotFoundError(f"Metadata file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        records = payload["records"]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("Unsupported metadata format.")

    mapping = {}

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Invalid metadata record at index {index}.")

        graph_id = record.get("graph_id")
        character_id = record.get("character_id")

        if not isinstance(graph_id, str) or not graph_id:
            raise ValueError(f"Invalid graph_id at metadata index {index}.")

        if not isinstance(character_id, str) or not character_id:
            raise ValueError(
                f"Invalid character_id at metadata index {index}."
            )

        if graph_id in mapping:
            raise ValueError(f"Duplicate metadata graph_id: {graph_id}")

        mapping[graph_id] = character_id

    return mapping


def load_semantic_labels(path):
    if not path.exists():
        raise FileNotFoundError(f"Semantic labels not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        labels = json.load(f)

    if not isinstance(labels, dict):
        raise ValueError("Semantic labels must be a JSON object.")

    validated = {}

    for character_id, indices in labels.items():
        if not isinstance(character_id, str) or not character_id:
            raise ValueError("Invalid character_id in semantic labels.")

        if not isinstance(indices, list) or not indices:
            raise ValueError(
                f"Labels for {character_id} must be a non-empty list."
            )

        if any(type(idx) is not int for idx in indices):
            raise ValueError(
                f"Non-integer label index for {character_id}."
            )

        if any(idx < 0 or idx >= NUM_CLASSES for idx in indices):
            raise ValueError(
                f"Out-of-range label index for {character_id}: {indices}"
            )

        if len(indices) != len(set(indices)):
            raise ValueError(
                f"Duplicate label indices for {character_id}."
            )

        validated[character_id] = sorted(indices)

    return validated


def load_source_vocab(path):
    if not path.exists():
        raise FileNotFoundError(f"Vocabulary not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if payload.get("scope") != "full_corpus_inventory":
        raise ValueError("Unexpected source vocabulary scope.")

    result = {}

    for node_type in ("component", "operator"):
        vocab = payload.get(f"{node_type}_vocab")

        if not isinstance(vocab, dict):
            raise ValueError(f"Invalid {node_type} vocabulary.")

        if vocab.get("<UNK>") != 0:
            raise ValueError(
                f"{node_type} vocabulary must reserve ID 0 for <UNK>."
            )

        inverse = {}

        for token, index in vocab.items():
            if not isinstance(token, str):
                raise ValueError(f"Invalid token in {node_type} vocabulary.")

            if type(index) is not int or index < 0:
                raise ValueError(f"Invalid ID in {node_type} vocabulary.")

            if index in inverse:
                raise ValueError(f"Duplicate ID {index} in {node_type} vocabulary.")

            inverse[index] = token

        if sorted(inverse) != list(range(len(vocab))):
            raise ValueError(
                f"Non-contiguous IDs in {node_type} vocabulary."
            )

        result[node_type] = {
            "forward": vocab,
            "inverse": inverse,
        }

    return result


def build_train_vocab(train_dataset, source_vocab, node_type):
    inverse = source_vocab[node_type]["inverse"]

    tokens = set()

    for graph in train_dataset:
        old_ids = graph[node_type].x.view(-1).tolist()

        for old_id in old_ids:
            if old_id not in inverse:
                raise ValueError(
                    f"Unknown source ID {old_id} in {node_type}."
                )

            tokens.add(inverse[old_id])

    vocab = {"<UNK>": 0}

    for token in sorted(tokens):
        if token != "<UNK>":
            vocab[token] = len(vocab)

    return vocab


def remap_split(dataset, source_vocab, train_vocabs, split_name):
    stats = {}

    for node_type in ("component", "operator"):
        inverse = source_vocab[node_type]["inverse"]
        train_vocab = train_vocabs[node_type]

        total = 0
        unknown = 0

        unknown_tokens = set()
        graphs_with_unknown = set()
        characters_with_unknown = set()

        for graph_index, graph in enumerate(dataset):
            old_ids = graph[node_type].x.view(-1).tolist()

            new_ids = []
            graph_has_unknown = False

            for old_id in old_ids:
                if old_id not in inverse:
                    raise ValueError(
                        f"{split_name}: invalid {node_type} ID {old_id}."
                    )

                token = inverse[old_id]
                new_id = train_vocab.get(token, 0)

                if new_id == 0 and token != "<UNK>":
                    unknown += 1
                    unknown_tokens.add(token)
                    graph_has_unknown = True

                new_ids.append(new_id)
                total += 1

            graph[node_type].x = torch.tensor(
                new_ids,
                dtype=torch.long,
            )

            if graph_has_unknown:
                graphs_with_unknown.add(graph_index)
                characters_with_unknown.add(graph.character_id)

        stats[node_type] = {
            "total_nodes": total,
            "unknown_nodes": unknown,
            "unknown_node_ratio": (
                unknown / total if total else 0.0
            ),
            "unique_unknown_tokens": len(unknown_tokens),
            "graphs_with_unknown": len(graphs_with_unknown),
            "characters_with_unknown": len(characters_with_unknown),
        }

    return stats


def validate_remapped_ids(dataset, train_vocabs, split_name):
    for node_type in ("component", "operator"):
        vocab_size = len(train_vocabs[node_type])

        for graph_index, graph in enumerate(dataset):
            ids = graph[node_type].x

            if ids.numel() == 0:
                continue

            if ids.min().item() < 0 or ids.max().item() >= vocab_size:
                raise ValueError(
                    f"{split_name}: out-of-range {node_type} ID "
                    f"in graph {graph_index}."
                )



# ============================================================
# Dataset construction
# ============================================================

def main():
    if abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) > 1e-9:
        raise ValueError("Train, validation and test ratios must sum to 1.")

    if min(TRAIN_RATIO, VAL_RATIO, TEST_RATIO) < 0:
        raise ValueError("Split ratios cannot be negative.")

    random.seed(SEED)
    torch.manual_seed(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading metadata...")
    metadata = load_metadata(METADATA_PATH)

    print(f"Metadata records: {len(metadata)}")

    print("Loading graphs...")
    graphs = torch.load(
        GRAPH_PATH,
        map_location="cpu",
        weights_only=False,
    )

    print(f"Loaded graphs: {len(graphs)}")

    print("Loading semantic labels...")
    semantic_labels = load_semantic_labels(SEMANTIC_LABELS_PATH)

    print(f"Semantic label records: {len(semantic_labels)}")

    # --------------------------------------------------------
    # 1. Validate graph identities
    # --------------------------------------------------------

    graph_ids = []
    graph_to_char = {}

    for index, data in enumerate(graphs):
        if not hasattr(data, "graph_id"):
            raise ValueError(
                f"Graph at index {index} has no graph_id."
            )

        if not hasattr(data, "character_id"):
            raise ValueError(
                f"Graph at index {index} has no character_id."
            )

        graph_id = data.graph_id
        character_id = data.character_id

        if not isinstance(graph_id, str) or not graph_id:
            raise ValueError(f"Invalid graph_id at index {index}.")

        if not isinstance(character_id, str) or not character_id:
            raise ValueError(f"Invalid character_id at index {index}.")

        if graph_id in graph_to_char:
            raise ValueError(f"Duplicate graph_id in graphs.pt: {graph_id}")

        graph_ids.append(graph_id)
        graph_to_char[graph_id] = character_id

    graph_id_set = set(graph_ids)
    metadata_id_set = set(metadata)

    if graph_id_set != metadata_id_set:
        missing_metadata = graph_id_set - metadata_id_set
        missing_graphs = metadata_id_set - graph_id_set

        raise ValueError(
            "Graph/metadata ID mismatch. "
            f"Missing metadata: {len(missing_metadata)}; "
            f"missing graphs: {len(missing_graphs)}. "
            f"Examples: {list(missing_metadata)[:5]}, "
            f"{list(missing_graphs)[:5]}"
        )

    # Verify character identity independently of record order.
    for graph_id, character_id in graph_to_char.items():
        if metadata[graph_id] != character_id:
            raise ValueError(
                f"Character ID mismatch for graph {graph_id}: "
                f"graphs.pt={character_id}, metadata={metadata[graph_id]}"
            )

    print("Graph identity validation: PASS")

    # --------------------------------------------------------
    # 2. Attach labels and group alternatives by character
    # --------------------------------------------------------

    char_to_graphs = defaultdict(list)
    skipped_graphs = 0

    for data in graphs:
        character_id = data.character_id

        if character_id not in semantic_labels:
            skipped_graphs += 1
            continue

        indices = semantic_labels[character_id]

        y = torch.zeros(1, NUM_CLASSES, dtype=torch.float32)
        y[0, indices] = 1.0

        data.y = y
        char_to_graphs[character_id].append(data)

    valid_graph_count = sum(
        len(items) for items in char_to_graphs.values()
    )

    # --------------------------------------------------------
    # 3. Character-level split
    # --------------------------------------------------------

    all_char_ids = sorted(char_to_graphs.keys())

    rng = random.Random(SEED)
    rng.shuffle(all_char_ids)

    total_chars = len(all_char_ids)

    train_end = int(total_chars * TRAIN_RATIO)
    val_end = int(total_chars * (TRAIN_RATIO + VAL_RATIO))

    train_chars = all_char_ids[:train_end]
    val_chars = all_char_ids[train_end:val_end]
    test_chars = all_char_ids[val_end:]

    train_dataset = [
        graph
        for char_id in train_chars
        for graph in char_to_graphs[char_id]
    ]

    val_dataset = [
        graph
        for char_id in val_chars
        for graph in char_to_graphs[char_id]
    ]

    test_dataset = [
        graph
        for char_id in test_chars
        for graph in char_to_graphs[char_id]
    ]


    # --------------------------------------------------------
    # 3.5. Build train-only vocabularies and remap all splits
    # --------------------------------------------------------

    print("Loading full-corpus source vocabulary...")
    source_vocab = load_source_vocab(SOURCE_VOCAB_PATH)

    print("Building vocabularies from training characters only...")

    train_vocabs = {
        node_type: build_train_vocab(
            train_dataset,
            source_vocab,
            node_type,
        )
        for node_type in ("component", "operator")
    }

    print("Remapping train split...")
    train_oov = remap_split(
        train_dataset, source_vocab, train_vocabs, "train"
    )

    print("Remapping validation split...")
    val_oov = remap_split(
        val_dataset, source_vocab, train_vocabs, "validation"
    )

    print("Remapping test split...")
    test_oov = remap_split(
        test_dataset, source_vocab, train_vocabs, "test"
    )

    oov_stats = {
        "train": train_oov,
        "validation": val_oov,
        "test": test_oov,
    }

    # Training vocabulary must cover every training token.
    for node_type in ("component", "operator"):
        if train_oov[node_type]["unknown_nodes"] != 0:
            raise ValueError(
                f"Unexpected OOV nodes in training split: {node_type}"
            )

    validate_remapped_ids(train_dataset, train_vocabs, "train")
    validate_remapped_ids(val_dataset, train_vocabs, "validation")
    validate_remapped_ids(test_dataset, train_vocabs, "test")

    vocab_payload = {
        "scope": "training_characters_only",
        "seed": SEED,
        "unknown_token_id": 0,
        "component_vocab": train_vocabs["component"],
        "operator_vocab": train_vocabs["operator"],
    }

    with (OUTPUT_DIR / "vocab.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(vocab_payload, f, ensure_ascii=False, indent=2)

    print("Train-only vocabulary saved.")


    # --------------------------------------------------------
    # 4. Split integrity checks
    # --------------------------------------------------------

    train_set = set(train_chars)
    val_set = set(val_chars)
    test_set = set(test_chars)

    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    assert len(train_dataset) + len(val_dataset) + len(test_dataset) == (
        valid_graph_count
    )

    # Verify that every character's alternatives stay together.
    for dataset, expected_chars in (
        (train_dataset, train_set),
        (val_dataset, val_set),
        (test_dataset, test_set),
    ):
        actual_chars = {data.character_id for data in dataset}
        assert actual_chars == expected_chars

    # --------------------------------------------------------
    # 5. Statistics
    # --------------------------------------------------------

    class_support = Counter()

    for character_id in all_char_ids:
        for idx in semantic_labels[character_id]:
            class_support[idx] += 1

    labels_without_graphs = (
        set(semantic_labels) - set(graph_to_char.values())
    )

    graph_characters_without_labels = (
        set(graph_to_char.values()) - set(semantic_labels)
    )

    report = {
        "status": "PASS",
        "seed": SEED,
        "num_classes": NUM_CLASSES,
        "counts": {
            "input_graphs": len(graphs),
            "metadata_records": len(metadata),
            "semantic_label_records": len(semantic_labels),
            "valid_graphs": valid_graph_count,
            "skipped_graphs_without_labels": skipped_graphs,
            "unique_characters": total_chars,
            "labels_without_graphs": len(labels_without_graphs),
            "graph_characters_without_labels": len(
                graph_characters_without_labels
            ),
        },
        "splits": {
            "train": {
                "characters": len(train_chars),
                "graphs": len(train_dataset),
            },
            "validation": {
                "characters": len(val_chars),
                "graphs": len(val_dataset),
            },
            "test": {
                "characters": len(test_chars),
                "graphs": len(test_dataset),
            },
        },
        "vocabulary": {
            "scope": "training_characters_only",
            "component_vocab_size": len(train_vocabs["component"]),
            "operator_vocab_size": len(train_vocabs["operator"]),
            "unknown_token_id": 0,
        },
        "oov_statistics": oov_stats,
        "class_support": {
            str(idx): class_support[idx]
            for idx in range(NUM_CLASSES)
        },
        "validation": {
            "graph_ids_unique": len(graph_ids) == len(graph_id_set),
            "graph_metadata_ids_match": graph_id_set == metadata_id_set,
            "graph_character_ids_match_metadata": True,
            "all_valid_graphs_have_labels": all(
                hasattr(graph, "y")
                and graph.y.shape == (1, NUM_CLASSES)
                for dataset in (train_dataset, val_dataset, test_dataset)
                for graph in dataset
            ),
            "no_character_overlap": (
                train_set.isdisjoint(val_set)
                and train_set.isdisjoint(test_set)
                and val_set.isdisjoint(test_set)
            ),
            "all_alternatives_stay_in_one_split": True,
        },
    }

    # --------------------------------------------------------
    # 6. Save datasets and report
    # --------------------------------------------------------

    torch.save(train_dataset, OUTPUT_DIR / "train.pt")
    torch.save(val_dataset, OUTPUT_DIR / "val.pt")
    torch.save(test_dataset, OUTPUT_DIR / "test.pt")

    with (OUTPUT_DIR / "dataset_report.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\nDataset construction completed.")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
