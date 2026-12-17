"""Core data types and interfaces for HGM semantic retrieval.

``CandidateSource`` is deliberately independent of the current catalog
implementation. A future IDS decoder can implement the same protocol and emit
generated candidates whose graphs are scored by the same ``SemanticScorer``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Protocol, Sequence

import numpy as np

ProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True)
class IDSVariant:
    graph_id: str
    expression: str
    raw_ids: str
    alternative_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "expression": self.expression,
            "raw_ids": self.raw_ids,
            "alternative_index": self.alternative_index,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "IDSVariant":
        return cls(
            graph_id=str(payload["graph_id"]),
            expression=str(payload.get("expression") or payload["graph_id"]),
            raw_ids=str(payload.get("raw_ids") or payload.get("expression") or payload["graph_id"]),
            alternative_index=payload.get("alternative_index"),
        )


@dataclass
class Candidate:
    """A scored unit. It may hold several IDS graphs that belong to one character."""

    character_id: str
    symbol: str
    split: str
    graphs: list[Any]
    ids_variants: tuple[IDSVariant, ...]
    label_vector: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.character_id:
            raise ValueError("Candidate character_id must be non-empty.")
        if not self.graphs:
            raise ValueError(f"Candidate {self.character_id} has no IDS graphs.")
        if len(self.graphs) != len(self.ids_variants):
            raise ValueError(
                f"Candidate {self.character_id} has {len(self.graphs)} graphs "
                f"but {len(self.ids_variants)} IDS variants."
            )

    @property
    def graph_count(self) -> int:
        return len(self.graphs)

    def to_record(self) -> "CandidateRecord":
        return CandidateRecord(
            character_id=self.character_id,
            symbol=self.symbol,
            split=self.split,
            ids_variants=self.ids_variants,
        )


@dataclass(frozen=True)
class CandidateRecord:
    """Catalog metadata persisted in the index (no graph tensors)."""

    character_id: str
    symbol: str
    split: str
    ids_variants: tuple[IDSVariant, ...]

    @property
    def graph_ids(self) -> tuple[str, ...]:
        return tuple(variant.graph_id for variant in self.ids_variants)

    @property
    def graph_count(self) -> int:
        return len(self.ids_variants)

    def to_dict(self) -> dict[str, Any]:
        return {
            "character_id": self.character_id,
            "symbol": self.symbol,
            "split": self.split,
            "ids_variants": [variant.to_dict() for variant in self.ids_variants],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CandidateRecord":
        return cls(
            character_id=str(payload["character_id"]),
            symbol=str(payload.get("symbol", "")),
            split=str(payload.get("split", "unknown")),
            ids_variants=tuple(
                IDSVariant.from_dict(item) for item in payload.get("ids_variants", [])
            ),
        )


class CandidateSource(Protocol):
    """Produces candidates. Existing catalog and future decoders share this API."""

    name: str

    def load(self) -> list[Candidate]:
        ...

    def describe(self) -> dict[str, Any]:
        ...

    def fingerprint(self) -> dict[str, Any]:
        ...


class SemanticScorer(Protocol):
    """Maps candidates with one or more IDS graphs to a 20-category probability matrix."""

    def score(
        self,
        candidates: Sequence[Candidate],
        progress: ProgressCallback | None = None,
    ) -> np.ndarray:
        ...

    def describe(self) -> dict[str, Any]:
        ...
