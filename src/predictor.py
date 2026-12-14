from __future__ import annotations

import json
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from .graph_builder import (
    GraphBuilder,
    IDS_OPERATORS,
    load_ids_alternatives,
    parse_ids_alternative,
    to_pyg_heterodata,
)
from .model import (
    CATEGORIES,
    DEFAULT_COLLAPSED_METADATA,
    HeteroIDSModel,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = (
    ROOT_DIR
    / "output"
    / "semantic_dataset"
    / "runs"
    / "E6_none_seed21"
    / "best_model.pt"
)
DEFAULT_VOCAB_PATH = ROOT_DIR / "output" / "graph_dataset" / "vocab.json"
DEFAULT_IDS_PATH = ROOT_DIR / "data" / "cjkvi" / "ids.txt"

HIDDEN_DIM = 128
NUM_CLASSES = 20
NUM_LAYERS = 2


def is_han_character(char: str) -> bool:
    """Return True if char is a single CJK Unified/Compatibility Ideograph."""
    if len(char) != 1:
        return False
    name = unicodedata.name(char, "")
    return (
        "CJK UNIFIED IDEOGRAPH" in name
        or "CJK COMPATIBILITY IDEOGRAPH" in name
    )


@dataclass
class PredictionResult:
    """Structured prediction output for a single character or IDS expression."""

    query: str
    results: list[tuple[str, float]]
    expressions: list[str]
    threshold: float
    elapsed_ms: float
    note: str | None = None


class Predictor:
    """Shared inference engine for CLI (predict.py) and GUI (app.py)."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        vocab_path: Path = DEFAULT_VOCAB_PATH,
        ids_path: Path = DEFAULT_IDS_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.vocab_path = Path(vocab_path)
        self.ids_path = Path(ids_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not self.vocab_path.exists():
            raise FileNotFoundError(f"Файл словаря не найден: {self.vocab_path}")
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Файл checkpoint не найден: {self.model_path}"
            )
        if not self.ids_path.exists():
            raise FileNotFoundError(
                f"База CJKVI-IDS не найдена: {self.ids_path}"
            )

        with self.vocab_path.open("r", encoding="utf-8") as file:
            vocab = json.load(file)

        self.component_vocab: dict[str, int] = vocab["component_vocab"]
        self.operator_vocab: dict[str, int] = vocab["operator_vocab"]

        checkpoint = torch.load(
            self.model_path, map_location=self.device, weights_only=False
        )
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            cfg = checkpoint.get("config", {})
            hidden_dim = cfg.get("hidden_dim", HIDDEN_DIM)
            num_classes = cfg.get("num_classes", NUM_CLASSES)
            num_layers = cfg.get("num_layers", NUM_LAYERS)
            self.threshold = float(checkpoint.get("threshold", 0.20))
        else:
            state_dict = checkpoint
            hidden_dim = HIDDEN_DIM
            num_classes = NUM_CLASSES
            num_layers = NUM_LAYERS
            self.threshold = 0.20

        self.model = HeteroIDSModel(
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            num_components=len(self.component_vocab),
            num_operators=len(self.operator_vocab),
            metadata=DEFAULT_COLLAPSED_METADATA,
            num_layers=num_layers,
        ).to(self.device)

        self.model.load_state_dict(state_dict)
        self.model.eval()

        self.char_to_ids = load_ids_alternatives(self.ids_path)
        self.builder = GraphBuilder()

    def build_graphs(self, query: str) -> tuple[list, list[str], str | None]:
        """Build PyG HeteroData graphs for a character or raw IDS expression."""
        raw_list = self.char_to_ids.get(query)
        note: str | None = None

        if raw_list is None:
            if any(ch in IDS_OPERATORS for ch in query):
                raw_list = [query]
                note = "прямой разбор введённого IDS"
            elif is_han_character(query):
                raw_list = [query]
                note = (
                    "иероглиф не найден в CJKVI-IDS, "
                    "обработан как одиночный компонент"
                )
            else:
                raise ValueError(f"Иероглиф '{query}' не найден в CJKVI-IDS.")

        pyg_graphs = []
        expressions: list[str] = []
        parse_errors: list[str] = []

        for raw_ids in raw_list:
            parsed = parse_ids_alternative(raw_ids)
            if parsed["status"] != "parsed" or parsed["structure"] is None:
                if parsed.get("error"):
                    parse_errors.append(str(parsed["error"]))
                continue
            graph = self.builder.build(parsed["structure"])
            data = to_pyg_heterodata(
                graph, self.component_vocab, self.operator_vocab
            )
            pyg_graphs.append(data)
            expressions.append(parsed["expression"])

        if not pyg_graphs:
            detail = f" ({parse_errors[0]})" if parse_errors else ""
            raise ValueError(f"Не удалось разобрать IDS для '{query}'{detail}.")

        return pyg_graphs, expressions, note

    def predict(self, text: str) -> PredictionResult:
        """Run inference for a single Chinese character or IDS expression."""
        query = text.strip()
        if not query:
            raise ValueError("Введите иероглиф или IDS-выражение.")

        start = time.perf_counter()
        pyg_graphs, expressions, note = self.build_graphs(query)

        batch = next(
            iter(DataLoader(pyg_graphs, batch_size=len(pyg_graphs)))
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(batch)
            # Character-level aggregation via mean logits across IDS alternatives.
            mean_logits = logits.mean(dim=0)
            probs = torch.sigmoid(mean_logits).cpu().numpy()

        results = [(CATEGORIES[i], float(probs[i])) for i in range(len(CATEGORIES))]
        results.sort(key=lambda item: item[1], reverse=True)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return PredictionResult(
            query=query,
            results=results,
            expressions=expressions,
            threshold=self.threshold,
            elapsed_ms=elapsed_ms,
            note=note,
        )
