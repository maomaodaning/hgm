
import json
from pathlib import Path
import torch

from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PATH = str(PROJECT_ROOT / "output/graph_dataset/graphs.pt")
BATCH_SIZE = 32


def count_nodes(graph):
    return sum(
        graph[node_type].num_nodes
        for node_type in graph.node_types
    )


def main():
    dataset = torch.load(
        PATH,
        map_location="cpu",
        weights_only=False,
    )

    single_node_graphs = [
        graph for graph in dataset
        if count_nodes(graph) == 1
    ]

    multi_node_graphs = [
        graph for graph in dataset
        if count_nodes(graph) > 1
    ]

    if len(single_node_graphs) < 16:
        raise RuntimeError("Not enough single-node graphs")

    if len(multi_node_graphs) < 16:
        raise RuntimeError("Not enough multi-node graphs")

    test_sets = {
        "single_node_only": single_node_graphs[:32],
        "mixed": (
            single_node_graphs[:16]
            + multi_node_graphs[:16]
        ),
        "ordinary": multi_node_graphs[:32],
    }

    report = {}

    for test_name, samples in test_sets.items():
        loader = DataLoader(
            samples,
            batch_size=BATCH_SIZE,
            shuffle=False,
        )

        batches_checked = 0
        errors = []
        batch_details = []

        for batch in loader:
            batches_checked += 1
            num_graphs = batch.num_graphs

            root_counts = [0] * num_graphs

            for node_type in batch.node_types:
                store = batch[node_type]

                if not hasattr(store, "x"):
                    errors.append(
                        f"{node_type}: missing x"
                    )
                    continue

                if not hasattr(store, "batch"):
                    errors.append(
                        f"{node_type}: missing batch vector"
                    )
                    continue

                if store.batch.numel() != store.x.numel():
                    errors.append(
                        f"{node_type}: batch vector size mismatch"
                    )
                    continue

                if not hasattr(store, "is_root"):
                    errors.append(
                        f"{node_type}: missing is_root"
                    )
                    continue

                if store.is_root.numel() != store.x.numel():
                    errors.append(
                        f"{node_type}: is_root size mismatch"
                    )
                    continue

                for graph_id, is_root in zip(
                    store.batch.tolist(),
                    store.is_root.tolist(),
                ):
                    if is_root:
                        root_counts[graph_id] += 1

            if root_counts != [1] * num_graphs:
                errors.append(
                    f"Invalid root counts: {root_counts}"
                )

            node_counts = {
                node_type: batch[node_type].num_nodes
                for node_type in batch.node_types
            }

            for edge_type in batch.edge_types:
                src_type, _, dst_type = edge_type
                edge_index = batch[edge_type].edge_index

                if edge_index.numel() == 0:
                    continue

                if edge_index[0].max() >= batch[src_type].num_nodes:
                    errors.append(
                        f"Source index out of range: {edge_type}"
                    )

                if edge_index[1].max() >= batch[dst_type].num_nodes:
                    errors.append(
                        f"Target index out of range: {edge_type}"
                    )

            batch_details.append({
                "num_graphs": num_graphs,
                "node_counts": node_counts,
                "edge_types": len(batch.edge_types),
                "root_counts": root_counts,
            })

        report[test_name] = {
            "input_graphs": len(samples),
            "batches_checked": batches_checked,
            "errors_count": len(errors),
            "errors_sample": errors[:20],
            "batch_details": batch_details,
        }

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
