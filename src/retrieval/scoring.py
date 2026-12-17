"""Model-backed semantic scoring, decoupled from the Predictor class."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from src.model import CATEGORIES

from .models import Candidate, ProgressCallback


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -50.0, 50.0)))


def aggregate_mean_logits(logits: Sequence[np.ndarray]) -> np.ndarray:
    """E7 aggregation: mean logits over all IDS variants of one character."""
    if not logits:
        raise ValueError("Cannot aggregate zero IDS variants.")
    stacked = np.stack([np.asarray(item, dtype=np.float64) for item in logits], axis=0)
    return stacked.mean(axis=0)


class HeteroIDSSemanticScorer:
    """Scores candidates with an existing HeteroIDSModel checkpoint.

    Each candidate may have several graphs. Logits are averaged across graphs
    before sigmoid, exactly matching the project's ``mean_logits`` aggregation.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device | str,
        batch_size: int = 64,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self.model = model
        self.device = torch.device(device)
        self.batch_size = int(batch_size)

    def score(
        self,
        candidates: Sequence[Candidate],
        progress: ProgressCallback | None = None,
    ) -> np.ndarray:
        if not candidates:
            raise ValueError("Cannot score an empty candidate list.")

        graphs = []
        owners: list[int] = []
        for candidate_index, candidate in enumerate(candidates):
            if not candidate.graphs:
                raise ValueError(f"Candidate {candidate.character_id} has no graphs.")
            for graph in candidate.graphs:
                graphs.append(graph)
                owners.append(candidate_index)

        num_candidates = len(candidates)
        num_classes = len(CATEGORIES)
        logit_sums = np.zeros((num_candidates, num_classes), dtype=np.float64)
        graph_counts = np.zeros(num_candidates, dtype=np.int64)

        self.model.eval()
        loader = DataLoader(graphs, batch_size=self.batch_size, shuffle=False)
        graph_offset = 0
        total_graphs = len(graphs)

        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                logits = self.model(batch)
                if tuple(logits.shape) != (batch.num_graphs, num_classes):
                    raise ValueError(
                        f"Unexpected model output shape: {tuple(logits.shape)}."
                    )
                values = logits.detach().cpu().numpy().astype(np.float64)
                for local_index in range(batch.num_graphs):
                    owner = owners[graph_offset + local_index]
                    logit_sums[owner] += values[local_index]
                    graph_counts[owner] += 1
                graph_offset += batch.num_graphs
                if progress is not None:
                    progress(graph_offset, total_graphs)

        if graph_offset != total_graphs:
            raise RuntimeError(
                f"Scored {graph_offset} graphs but expected {total_graphs}."
            )
        if np.any(graph_counts == 0):
            missing = int(np.sum(graph_counts == 0))
            raise RuntimeError(f"{missing} candidates received no IDS graph.")

        mean_logits = logit_sums / graph_counts[:, None]
        return sigmoid(mean_logits).astype(np.float32)

    def describe(self) -> dict[str, Any]:
        return {
            "type": "heteroids_semantic_scorer",
            "device": str(self.device),
            "batch_size": self.batch_size,
            "aggregation": "mean_logits_then_sigmoid",
            "categories": list(CATEGORIES),
        }
