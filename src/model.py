from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, SAGEConv, global_mean_pool

# Canonical order of the 20 semantic categories (contract with semantic_labels.json).
CATEGORIES = [
    "nature", "water", "fire", "plant", "animal", "human",
    "body_part", "action", "emotion", "tool", "building",
    "abstract", "time", "space", "color", "sound",
    "speech", "movement", "state", "other",
]

DEFAULT_COLLAPSED_METADATA = (
    ["component", "operator"],
    [
        ("component", "rev_child", "operator"),
        ("operator", "child", "component"),
        ("operator", "child", "operator"),
        ("operator", "rev_child", "operator"),
    ],
)


def collapse_edge_type(edge_type: tuple[str, str, str]) -> tuple[str, str, str]:
    """Map directional spatial edge types to untyped child / rev_child relations."""
    source, relation, target = edge_type
    if relation.startswith("rev_"):
        return (source, "rev_child", target)
    return (source, "child", target)


def collapse_edge_index_dict(
    edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
) -> dict[tuple[str, str, str], torch.Tensor]:
    """Merge typed directional edge tensors into collapsed child / rev_child edges."""
    collapsed: dict[tuple[str, str, str], list[torch.Tensor]] = defaultdict(list)

    for edge_type, edge_index in edge_index_dict.items():
        collapsed[collapse_edge_type(edge_type)].append(edge_index)

    result: dict[tuple[str, str, str], torch.Tensor] = {}
    for edge_type, tensors in collapsed.items():
        non_empty = [tensor for tensor in tensors if tensor.size(1) > 0]
        if non_empty:
            result[edge_type] = torch.cat(non_empty, dim=1)
        else:
            result[edge_type] = torch.empty(
                (2, 0),
                dtype=torch.long,
                device=tensors[0].device,
            )
    return result


def collapse_metadata(
    metadata: tuple[list[str], list[tuple[str, str, str]]],
) -> tuple[list[str], list[tuple[str, str, str]]]:
    """Collapse a HeteroData metadata tuple to untyped child / rev_child edge types."""
    node_types, edge_types = metadata
    collapsed_edge_types = sorted({
        collapse_edge_type(edge_type) for edge_type in edge_types
    })
    return list(node_types), collapsed_edge_types


class HeteroIDSModel(nn.Module):
    """
    Final HeteroIDS architecture (E0-E7 configuration):
      - separate embeddings for component and operator nodes (no depth/root embeddings)
      - untyped/collapsed relations ('child', 'rev_child')
      - 2 HeteroConv layers with SAGEConv (sum aggregation)
      - separate global_mean_pool for components and operators, combined by SUM
      - 2-layer MLP classifier for 20 semantic categories
    """

    def __init__(
        self,
        hidden_dim: int,
        num_classes: int,
        num_components: int,
        num_operators: int,
        metadata: tuple[list[str], list[tuple[str, str, str]]] = DEFAULT_COLLAPSED_METADATA,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.comp_emb = nn.Embedding(num_components, hidden_dim)
        self.op_emb = nn.Embedding(num_operators, hidden_dim)

        _, edge_types = collapse_metadata(metadata)

        self.convs = nn.ModuleList([
            HeteroConv(
                {
                    edge_type: SAGEConv(hidden_dim, hidden_dim)
                    for edge_type in edge_types
                },
                aggr="sum",
            )
            for _ in range(num_layers)
        ])

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, batch_or_x_dict, edge_index_dict=None, batch_dict=None):
        if edge_index_dict is None:
            batch = batch_or_x_dict
            x_dict = {
                "component": self.comp_emb(batch["component"].x.view(-1)),
                "operator": self.op_emb(batch["operator"].x.view(-1)),
            }
            raw_edge_index_dict = batch.edge_index_dict
            batch_dict = batch.batch_dict
            num_graphs = batch.num_graphs
        else:
            x_dict = {
                "component": self.comp_emb(batch_or_x_dict["component"].view(-1)),
                "operator": self.op_emb(batch_or_x_dict["operator"].view(-1)),
            }
            raw_edge_index_dict = edge_index_dict
            num_graphs = int(batch_dict["component"].max().item()) + 1

        collapsed_edges = collapse_edge_index_dict(raw_edge_index_dict)

        for layer_index, conv in enumerate(self.convs):
            x_dict = conv(x_dict, collapsed_edges)
            if layer_index < len(self.convs) - 1:
                x_dict = {key: F.relu(value) for key, value in x_dict.items()}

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

        graph_emb = comp_pool + op_pool
        return self.classifier(graph_emb)
