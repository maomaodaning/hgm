
import json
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

    errors = []
    root_distribution = {}
    edge_pair_checks = 0

    for graph_index, graph in enumerate(dataset):
        if not isinstance(graph, HeteroData):
            errors.append({
                "graph": graph_index,
                "error": "Not HeteroData",
            })
            continue

        total_nodes = 0
        total_roots = 0
        node_offsets = {}
        adjacency = {}

        for node_type in graph.node_types:
            store = graph[node_type]
            count = store.x.numel()
            node_offsets[node_type] = total_nodes
            total_nodes += count

            if "is_root" not in store:
                errors.append({
                    "graph": graph_index,
                    "error": f"{node_type}: missing is_root",
                })
                continue

            if store.is_root.numel() != count:
                errors.append({
                    "graph": graph_index,
                    "error": f"{node_type}: is_root size mismatch",
                })
                continue

            total_roots += int(store.is_root.sum())

            for local_id in range(count):
                adjacency[total_nodes - count + local_id] = []

        root_distribution[total_roots] = (
            root_distribution.get(total_roots, 0) + 1
        )

        if total_roots != 1:
            errors.append({
                "graph": graph_index,
                "error": f"Expected exactly one root, got {total_roots}",
            })

        direct_edges = 0

        for edge_type in graph.edge_types:
            src_type, relation, dst_type = edge_type

            if relation.startswith("rev_"):
                continue

            edge_index = graph[edge_type].edge_index
            reverse_type = (
                dst_type,
                f"rev_{relation}",
                src_type,
            )

            if reverse_type not in graph.edge_types:
                errors.append({
                    "graph": graph_index,
                    "error": f"Missing reverse relation: {edge_type}",
                })
                continue

            reverse_index = graph[reverse_type].edge_index

            direct_pairs = set(
                map(tuple, edge_index.t().tolist())
            )
            reverse_pairs = set(
                map(tuple, reverse_index.flip(0).t().tolist())
            )

            if direct_pairs != reverse_pairs:
                errors.append({
                    "graph": graph_index,
                    "error": f"Reverse edge mismatch: {edge_type}",
                })

            edge_pair_checks += 1
            direct_edges += edge_index.size(1)

            src_offset = node_offsets[src_type]
            dst_offset = node_offsets[dst_type]

            for src, dst in edge_index.t().tolist():
                adjacency[src_offset + src].append(
                    dst_offset + dst
                )

        if direct_edges != max(0, total_nodes - 1):
            errors.append({
                "graph": graph_index,
                "error": (
                    f"Expected {max(0, total_nodes - 1)} "
                    f"direct edges, got {direct_edges}"
                ),
            })

        if total_nodes:
            visited = set()
            stack = []

            for node_type in graph.node_types:
                store = graph[node_type]
                if "is_root" not in store:
                    continue

                for local_id, is_root in enumerate(
                    store.is_root.tolist()
                ):
                    if is_root:
                        stack.append(
                            node_offsets[node_type] + local_id
                        )

            while stack:
                node = stack.pop()

                if node in visited:
                    continue

                visited.add(node)
                stack.extend(adjacency[node])

            if len(visited) != total_nodes:
                errors.append({
                    "graph": graph_index,
                    "error": (
                        f"Graph is not fully reachable: "
                        f"{len(visited)}/{total_nodes}"
                    ),
                })

    report = {
        "graph_count": len(dataset),
        "root_distribution": root_distribution,
        "reverse_edge_pairs_checked": edge_pair_checks,
        "errors_count": len(errors),
        "errors_sample": errors[:50],
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
