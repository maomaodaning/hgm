
import json
from collections import Counter
from pathlib import Path

import torch
from torch_geometric.data import HeteroData


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PATH = str(PROJECT_ROOT / "output/graph_dataset/graphs.pt")


def main():
    dataset = torch.load(
        PATH,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(dataset, list):
        raise TypeError(
            f"Expected list, got {type(dataset).__name__}"
        )

    node_counts = Counter()
    edge_counts = Counter()
    node_features = Counter()
    graph_sizes = Counter()
    errors = []

    for graph_index, graph in enumerate(dataset):
        if not isinstance(graph, HeteroData):
            errors.append({
                "graph": graph_index,
                "error": "Not HeteroData",
            })
            continue

        for node_type in graph.node_types:
            store = graph[node_type]

            if "x" not in store:
                errors.append({
                    "graph": graph_index,
                    "error": f"{node_type}: missing x",
                })
                continue

            x = store.x
            node_counts[node_type] += x.numel()

            node_features[
                f"{node_type}.x.shape={tuple(x.shape)}"
            ] += 1

            node_features[
                f"{node_type}.x.dtype={x.dtype}"
            ] += 1

            if "depth" not in store:
                errors.append({
                    "graph": graph_index,
                    "error": f"{node_type}: missing depth",
                })

            if "is_root" not in store:
                errors.append({
                    "graph": graph_index,
                    "error": f"{node_type}: missing is_root",
                })
            else:
                roots = int(store.is_root.sum())
                if roots > 1:
                    errors.append({
                        "graph": graph_index,
                        "error": f"{node_type}: multiple roots",
                    })

        total_nodes = sum(
            graph[node_type].num_nodes
            for node_type in graph.node_types
        )

        total_edges = 0

        for edge_type in graph.edge_types:
            store = graph[edge_type]
            edge_index = store.edge_index

            edge_counts[str(edge_type)] += edge_index.size(1)
            total_edges += edge_index.size(1)

            if edge_index.dim() != 2 or edge_index.size(0) != 2:
                errors.append({
                    "graph": graph_index,
                    "error": f"Invalid edge_index: {edge_type}",
                })
                continue

            src_type, _, dst_type = edge_type

            if edge_index.numel() > 0:
                if edge_index[0].min() < 0:
                    errors.append({
                        "graph": graph_index,
                        "error": f"Negative source index: {edge_type}",
                    })

                if edge_index[1].min() < 0:
                    errors.append({
                        "graph": graph_index,
                        "error": f"Negative target index: {edge_type}",
                    })

                if edge_index[0].max() >= graph[src_type].num_nodes:
                    errors.append({
                        "graph": graph_index,
                        "error": f"Source index out of range: {edge_type}",
                    })

                if edge_index[1].max() >= graph[dst_type].num_nodes:
                    errors.append({
                        "graph": graph_index,
                        "error": f"Target index out of range: {edge_type}",
                    })

        graph_sizes[
            (total_nodes, total_edges)
        ] += 1

    report = {
        "graph_count": len(dataset),
        "node_types": sorted({
            node_type
            for graph in dataset
            if isinstance(graph, HeteroData)
            for node_type in graph.node_types
        }),
        "edge_types": sorted({
            str(edge_type)
            for graph in dataset
            if isinstance(graph, HeteroData)
            for edge_type in graph.edge_types
        }),
        "node_counts": dict(node_counts),
        "edge_counts": dict(edge_counts),
        "node_features": dict(node_features),
        "graph_size_distribution": {
            str(key): value
            for key, value in graph_sizes.most_common(20)
        },
        "errors_count": len(errors),
        "errors_sample": errors[:30],
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
