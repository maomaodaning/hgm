from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from src.graph_builder import (
    GraphBuilder,
    IDS_OPERATORS,
    load_ids_alternatives,
    parse_ids_alternative,
    to_pyg_heterodata,
)
from src.model import (
    CATEGORIES,
    DEFAULT_COLLAPSED_METADATA,
    HeteroIDSModel,
)

# ============================================================
# Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = (
    ROOT_DIR
    / "output"
    / "semantic_dataset"
    / "runs"
    / "E6_none_seed21"
    / "best_model.pt"
)
VOCAB_PATH = ROOT_DIR / "output" / "graph_dataset" / "vocab.json"
IDS_PATH = ROOT_DIR / "data" / "cjkvi" / "ids.txt"

HIDDEN_DIM = 128
NUM_CLASSES = 20
NUM_LAYERS = 2


def is_han_character(char: str) -> bool:
    if len(char) != 1:
        return False
    name = unicodedata.name(char, "")
    return (
        "CJK UNIFIED IDEOGRAPH" in name
        or "CJK COMPATIBILITY IDEOGRAPH" in name
    )


def build_graphs_for_query(
    query: str,
    char_to_ids: dict[str, list[str]],
    builder: GraphBuilder,
    component_vocab: dict[str, int],
    operator_vocab: dict[str, int],
) -> tuple[list, list[str], str | None]:
    """Build PyG HeteroData graphs for a character or raw IDS expression."""
    raw_list = char_to_ids.get(query)
    note: str | None = None

    if raw_list is None:
        if any(ch in IDS_OPERATORS for ch in query):
            raw_list = [query]
            note = "прямой разбор введённого IDS"
        elif is_han_character(query):
            raw_list = [query]
            note = "иероглиф не найден в CJKVI-IDS, обработан как одиночный компонент"
        else:
            return [], [], None

    pyg_graphs = []
    parsed_expressions = []
    for raw_ids in raw_list:
        parsed = parse_ids_alternative(raw_ids)
        if parsed["status"] != "parsed" or parsed["structure"] is None:
            continue
        graph = builder.build(parsed["structure"])
        data = to_pyg_heterodata(graph, component_vocab, operator_vocab)
        pyg_graphs.append(data)
        parsed_expressions.append(parsed["expression"])

    return pyg_graphs, parsed_expressions, note


def load_model_and_resources(
    model_path: Path = MODEL_PATH,
    vocab_path: Path = VOCAB_PATH,
    ids_path: Path = IDS_PATH,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not vocab_path.exists():
        raise FileNotFoundError(f"Файл словаря {vocab_path} не найден.")
    if not model_path.exists():
        raise FileNotFoundError(
            f"Файл модели {model_path} не найден. Сначала обучите модель."
        )

    with vocab_path.open("r", encoding="utf-8") as file:
        vocab = json.load(file)

    component_vocab = vocab["component_vocab"]
    operator_vocab = vocab["operator_vocab"]

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        cfg = checkpoint.get("config", {})
        hidden_dim = cfg.get("hidden_dim", HIDDEN_DIM)
        num_classes = cfg.get("num_classes", NUM_CLASSES)
        num_layers = cfg.get("num_layers", NUM_LAYERS)
        threshold = float(checkpoint.get("threshold", 0.20))
    else:
        state_dict = checkpoint
        hidden_dim = HIDDEN_DIM
        num_classes = NUM_CLASSES
        num_layers = NUM_LAYERS
        threshold = 0.20

    model = HeteroIDSModel(
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        num_components=len(component_vocab),
        num_operators=len(operator_vocab),
        metadata=DEFAULT_COLLAPSED_METADATA,
        num_layers=num_layers,
    ).to(device)

    model.load_state_dict(state_dict)
    model.eval()

    char_to_ids = load_ids_alternatives(ids_path) if ids_path.exists() else {}
    return model, component_vocab, operator_vocab, char_to_ids, threshold, device


def predict_character(
    query: str,
    model: HeteroIDSModel,
    builder: GraphBuilder,
    component_vocab: dict[str, int],
    operator_vocab: dict[str, int],
    char_to_ids: dict[str, list[str]],
    device: torch.device,
) -> tuple[list[tuple[str, float]] | None, list[str], str | None]:
    pyg_graphs, expressions, note = build_graphs_for_query(
        query, char_to_ids, builder, component_vocab, operator_vocab
    )
    if not pyg_graphs:
        return None, expressions, note

    batch = next(iter(DataLoader(pyg_graphs, batch_size=len(pyg_graphs)))).to(device)

    with torch.no_grad():
        logits = model(batch)
        # Character-level aggregation via mean logits across IDS alternatives.
        mean_logits = logits.mean(dim=0)
        probs = torch.sigmoid(mean_logits).cpu().numpy()

    results = [(CATEGORIES[i], float(probs[i])) for i in range(len(CATEGORIES))]
    results.sort(key=lambda item: item[1], reverse=True)
    return results, expressions, note


def print_prediction(
    query: str,
    results: list[tuple[str, float]],
    expressions: list[str],
    threshold: float,
    note: str | None = None,
) -> None:
    alt_info = f"альтернатив IDS: {len(expressions)}: {', '.join(expressions)}"
    print(f"\nПредсказание для '{query}' ({alt_info}):")
    if note:
        print(f"  Примечание: {note}")
    print(f"  Порог модели: {threshold:.2f}")
    for cat, prob in results:
        bar = "█" * int(prob * 20)
        mark = "*" if prob >= threshold else " "
        print(f"  {mark} {cat:<10} : {prob * 100:>5.1f}% {bar}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Предсказание семантических категорий китайских иероглифов по IDS."
    )
    parser.add_argument(
        "queries",
        nargs="*",
        help="Иероглифы или IDS-выражения для предсказания (если не заданы — интерактивный режим).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=MODEL_PATH,
        help="Путь к checkpoint модели.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("Загрузка словарей, CJKVI-IDS и модели...")
    (
        model,
        component_vocab,
        operator_vocab,
        char_to_ids,
        threshold,
        device,
    ) = load_model_and_resources(model_path=args.checkpoint)
    builder = GraphBuilder()

    print(f"Устройство: {device}")
    print(f"Загружено записей IDS: {len(char_to_ids)}")

    if args.queries:
        for query in args.queries:
            query = query.strip()
            if not query:
                continue
            results, expressions, note = predict_character(
                query, model, builder, component_vocab, operator_vocab, char_to_ids, device
            )
            if results is None:
                print(f"\nНе удалось разобрать или найти '{query}' в CJKVI-IDS.")
                continue
            print_prediction(query, results, expressions, threshold, note)
        return

    print("\n" + "=" * 50)
    print("HeteroIDS (E0-E7 untyped)")
    print("=" * 50)
    print("Введите иероглиф или IDS (или 'exit' для выхода): ")

    while True:
        try:
            query = input("\nИероглиф: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nВыход...")
            break

        if query.lower() in ["exit", "quit"]:
            print("Выход...")
            break
        if not query:
            continue

        results, expressions, note = predict_character(
            query, model, builder, component_vocab, operator_vocab, char_to_ids, device
        )
        if results is None:
            print(f"Иероглиф '{query}' не найден в CJKVI-IDS.")
            continue

        print_prediction(query, results, expressions, threshold, note)

    sys.exit(0)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nПринудительное завершение.")
        sys.exit(0)
