
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
path = str(PROJECT_ROOT / "output/graph_dataset/graphs.pt")

graphs = torch.load(
    path,
    map_location="cpu",
    weights_only=False,
)

print("Graph count:", len(graphs))
print("First graph ID:", graphs[0].graph_id)
print("First character ID:", graphs[0].character_id)

assert len(graphs) == 92511
assert all(hasattr(g, "graph_id") for g in graphs)
assert all(hasattr(g, "character_id") for g in graphs)

graph_ids = [g.graph_id for g in graphs]

assert len(graph_ids) == len(set(graph_ids))
assert all(g.character_id for g in graphs)

print("Identity validation: PASS")
