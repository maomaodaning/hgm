
import json
from pathlib import Path
import torch

from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PATH = str(PROJECT_ROOT / "output/graph_dataset/graphs.pt")
BATCH_SIZE = 128


def main():
    dataset = torch.load(
        PATH,
        map_location="cpu",
        weights_only=False,
    )

    errors = []
    total_batches = 0
    total_graphs = 0
    total_edges = 0
    total_nodes = 0
    cross_graph_edges = 0
    reverse_checks = 0
    root_errors = 0

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
    )

    for batch_index, batch in enumerate(loader):
        total_batches += 1
        num_graphs = batch.num_graphs
        total_graphs += num_graphs

        root_counts = [0] * num_graphs

        for node_type in batch.node_types:
            store = batch[node_type]
            total_nodes += store.num_nodes

            if not hasattr(store, "batch"):
                errors.append(
                    f"Batch {batch_index}: missing batch vector "
                    f"for {node_type}"
                )
                continue

            if not hasattr(store, "is_root"):
                errors.append(
                    f"Batch {batch_index}: missing is_root "
                    f"for {node_type}"
                )
                continue

            for graph_id, is_root in zip(
                store.batch.tolist(),
                store.is_root.tolist(),
            ):
                if is_root:
                    root_counts[graph_id] += 1

        if root_counts != [1] * num_graphs:
            root_errors += 1
            errors.append(
                f"Batch {batch_index}: invalid root counts"
            )

        for edge_type in batch.edge_types:
            src_type, relation, dst_type = edge_type

            edge_index = batch[edge_type].edge_index
            total_edges += edge_index.size(1)

            if edge_index.numel() == 0:
                continue

            src_batch = batch[src_type].batch[edge_index[0]]
            dst_batch = batch[dst_type].batch[edge_index[1]]

            cross_count = int(
                (src_batch != dst_batch).sum()
            )

            cross_graph_edges += cross_count

            if cross_count:
                errors.append(
                    f"Batch {batch_index}: cross-graph edges "
                    f"in {edge_type}"
                )

            if relation.startswith("rev_"):
                continue

            reverse_type = (
                dst_type,
                f"rev_{relation}",
                src_type,
            )

            if reverse_type not in batch.edge_types:
                errors.append(
                    f"Batch {batch_index}: missing {reverse_type}"
                )
                continue

            reverse_index = batch[reverse_type].edge_index

            direct_pairs = set(
                map(tuple, edge_index.t().tolist())
            )

            reverse_pairs = set(
                map(tuple, reverse_index.flip(0).t().tolist())
            )

            if direct_pairs != reverse_pairs:
                errors.append(
                    f"Batch {batch_index}: reverse mismatch "
                    f"in {edge_type}"
                )

            reverse_checks += 1

    report = {
        "input_graphs": len(dataset),
        "processed_graphs": total_graphs,
        "batch_size": BATCH_SIZE,
        "batches_processed": total_batches,
        "nodes_processed": total_nodes,
        "edges_processed_including_reverse": total_edges,
        "cross_graph_edges": cross_graph_edges,
        "reverse_relation_checks": reverse_checks,
        "batches_with_root_errors": root_errors,
        "errors_count": len(errors),
        "errors_sample": errors[:30],
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
