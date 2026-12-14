from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

IDS_OPERATORS = {
    "⿰": 2, "⿱": 2, "⿲": 3, "⿳": 3,
    "⿴": 2, "⿵": 2, "⿶": 2, "⿷": 2,
    "⿸": 2, "⿹": 2, "⿺": 2, "⿻": 2,
}

OPERATOR_RELATIONS = {
    "⿰": ("left", "right"),
    "⿱": ("top", "bottom"),
    "⿲": ("left", "middle", "right"),
    "⿳": ("top", "middle", "bottom"),
    "⿴": ("surround", "inside"),
    "⿵": ("surround_top", "inside"),
    "⿶": ("surround_bottom", "inside"),
    "⿷": ("surround_left", "inside"),
    "⿸": ("surround_upper_left", "inside"),
    "⿹": ("surround_upper_right", "inside"),
    "⿺": ("surround_lower_left", "inside"),
    "⿻": ("overlay_1", "overlay_2"),
}

NODE_TYPES = ("component", "operator")
UNK_TOKEN = "<UNK>"


def validate_tree(tree: dict[str, Any], max_depth: int = 100) -> None:
    """Validate an IDS tree against the supported node and operator schema."""
    if not isinstance(tree, dict):
        raise TypeError("IDS tree node must be a dictionary.")

    stack = [(tree, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > max_depth:
            raise ValueError(f"Maximum tree depth exceeded: {max_depth}")
        if not isinstance(node, dict):
            raise TypeError("Every IDS child must be a dictionary.")

        node_type = node.get("type")
        value = node.get("value")
        children = node.get("children")

        if node_type not in NODE_TYPES:
            raise ValueError(f"Unknown node type: {node_type!r}")
        if not isinstance(value, str) or not value:
            raise ValueError("Node value must be a non-empty string.")
        if not isinstance(children, list):
            raise ValueError("Node children must be a list.")

        if node_type == "component":
            if children:
                raise ValueError("Component nodes cannot have children.")
        else:
            if value not in IDS_OPERATORS:
                raise ValueError(f"Unsupported IDS operator: {value!r}")
            expected = IDS_OPERATORS[value]
            if len(children) != expected:
                raise ValueError(
                    f"Operator {value!r} expects {expected} children; "
                    f"received {len(children)}."
                )
            if len(OPERATOR_RELATIONS[value]) != expected:
                raise RuntimeError(f"Relation schema mismatch for {value!r}.")

        for child in reversed(children):
            stack.append((child, depth + 1))


class GraphBuilder:
    """Convert one parsed IDS tree into a non-merged occurrence graph."""

    def __init__(self, max_depth: int = 100):
        self.max_depth = max_depth

    def build(self, tree: dict[str, Any]) -> dict[str, Any]:
        validate_tree(tree, self.max_depth)

        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        # Iterative preorder traversal avoids recursion-limit dependence.
        stack = [(tree, 0, "", None, None)]
        while stack:
            node, depth, path, parent_id, relation = stack.pop()
            node_id = len(nodes)
            node_type = node["type"]

            nodes.append({
                "id": node_id,
                "type": node_type,
                "value": node["value"],
                "depth": depth,
                "path": path,
                "is_root": parent_id is None,
            })

            if parent_id is not None:
                edges.append({
                    "source_id": parent_id,
                    "target_id": node_id,
                    "relation": relation,
                })

            if node_type == "operator":
                children = node["children"]
                relations = OPERATOR_RELATIONS[node["value"]]
                for i in range(len(children) - 1, -1, -1):
                    child_path = f"{path}.{i}" if path else str(i)
                    stack.append((
                        children[i], depth + 1, child_path,
                        node_id, relations[i]
                    ))

        return {
            "nodes": nodes,
            "edges": edges,
            "root_id": 0,
            "root_type": nodes[0]["type"],
        }


def build_vocab(tokens: set[str] | list[str]) -> dict[str, int]:
    """Build a deterministic token vocabulary with index 0 reserved for UNK."""
    vocab = {UNK_TOKEN: 0}
    for token in sorted(set(tokens)):
        if token != UNK_TOKEN:
            vocab[token] = len(vocab)
    return vocab


def build_graph_vocabs(graphs: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, int]]:
    component_tokens: set[str] = set()
    operator_tokens: set[str] = set()

    for graph in graphs:
        for node in graph["nodes"]:
            if node["type"] == "component":
                component_tokens.add(node["value"])
            else:
                operator_tokens.add(node["value"])

    return build_vocab(component_tokens), build_vocab(operator_tokens)


def graph_statistics(graphs: list[dict[str, Any]]) -> dict[str, Any]:
    node_counts = Counter()
    edge_counts = Counter()
    depth_counts = Counter()
    graph_sizes = []

    for graph in graphs:
        node_counts.update(node["type"] for node in graph["nodes"])
        edge_counts.update(edge["relation"] for edge in graph["edges"])
        graph_sizes.append(len(graph["nodes"]))
        depth_counts.update(str(node["depth"]) for node in graph["nodes"])

    def describe(values: list[int]) -> dict[str, float | int]:
        if not values:
            return {"min": 0, "max": 0, "mean": 0.0}
        return {
            "min": min(values),
            "max": max(values),
            "mean": round(sum(values) / len(values), 4),
        }

    return {
        "node_type_counts": dict(sorted(node_counts.items())),
        "relation_edge_counts": dict(sorted(edge_counts.items())),
        "node_depth_counts": dict(sorted(depth_counts.items(), key=lambda x: int(x[0]))),
        "nodes_per_graph": describe(graph_sizes),
        "edges_per_graph": describe([len(g["edges"]) for g in graphs]),
    }


def to_pyg_heterodata(
    graph: dict[str, Any],
    component_vocab: dict[str, int],
    operator_vocab: dict[str, int],
):
    """Convert a graph to PyG HeteroData with a fixed schema and local root flags."""
    try:
        import torch
        from torch_geometric.data import HeteroData
    except ImportError as exc:
        raise ImportError(
            "PyTorch and PyTorch Geometric are required for .pt export."
        ) from exc

    data = HeteroData()
    vocabularies = {
        "component": component_vocab,
        "operator": operator_vocab,
    }
    local_indices: dict[str, dict[int, int]] = {
        "component": {}, "operator": {}
    }
    node_token_ids: dict[str, list[int]] = {
        "component": [], "operator": []
    }
    node_depths: dict[str, list[int]] = {
        "component": [], "operator": []
    }
    root_flags: dict[str, list[bool]] = {
        "component": [], "operator": []
    }

    for node in graph["nodes"]:
        node_type = node["type"]
        vocab = vocabularies[node_type]
        token_id = vocab.get(node["value"], vocab[UNK_TOKEN])
        local_index = len(node_token_ids[node_type])
        local_indices[node_type][node["id"]] = local_index
        node_token_ids[node_type].append(token_id)
        node_depths[node_type].append(node["depth"])
        root_flags[node_type].append(bool(node["is_root"]))

    for node_type in NODE_TYPES:
        store = data[node_type]
        store.x = torch.tensor(node_token_ids[node_type], dtype=torch.long)
        store.depth = torch.tensor(node_depths[node_type], dtype=torch.long)
        store.is_root = torch.tensor(root_flags[node_type], dtype=torch.bool)
        store.num_nodes = len(node_token_ids[node_type])

    # All edge stores are present in every graph, including empty relations.
    relation_names = sorted({
        relation
        for relations in OPERATOR_RELATIONS.values()
        for relation in relations
    })
    edge_groups: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)

    for relation in relation_names:
        for target_type in NODE_TYPES:
            edge_groups[("operator", relation, target_type)] = []
            edge_groups[(target_type, f"rev_{relation}", "operator")] = []

    for edge in graph["edges"]:
        source = graph["nodes"][edge["source_id"]]
        target = graph["nodes"][edge["target_id"]]
        if source["type"] != "operator":
            raise ValueError("IDS composition edges must originate at operator nodes.")

        source_index = local_indices["operator"][edge["source_id"]]
        target_index = local_indices[target["type"]][edge["target_id"]]
        relation = edge["relation"]

        edge_groups[("operator", relation, target["type"])].append(
            (source_index, target_index)
        )
        edge_groups[(target["type"], f"rev_{relation}", "operator")].append(
            (target_index, source_index)
        )

    for edge_type, pairs in edge_groups.items():
        if pairs:
            edge_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        data[edge_type].edge_index = edge_index

    return data



VARIANT_PATTERN = re.compile(r"\[([A-Za-z]+)\]$")


class IDSParser:
    """Parse one IDS expression into a nested operator/component tree."""

    def __init__(self, ids_string: str, max_depth: int = 100):
        self.ids_string = ids_string
        self.max_depth = max_depth
        self.pos = 0

    def parse(self) -> dict[str, Any]:
        self.pos = 0
        if not self.ids_string:
            raise ValueError("Empty IDS expression.")
        tree = self._parse_node(0)
        if self.pos != len(self.ids_string):
            raise ValueError(
                f"Unexpected trailing content: {self.ids_string[self.pos:]!r}"
            )
        return tree

    def _parse_node(self, depth: int) -> dict[str, Any]:
        if depth > self.max_depth:
            raise ValueError("Maximum nesting depth exceeded.")
        if self.pos >= len(self.ids_string):
            raise ValueError("Unexpected end of IDS.")

        char = self.ids_string[self.pos]
        if char in IDS_OPERATORS:
            self.pos += 1
            children = [
                self._parse_node(depth + 1)
                for _ in range(IDS_OPERATORS[char])
            ]
            return {
                "type": "operator",
                "value": char,
                "children": children,
            }

        if char == "&":
            raise ValueError(
                "Entity references are not supported by the CJKVI IDS parser."
            )

        self.pos += 1
        return {
            "type": "component",
            "value": char,
            "children": [],
        }


def parse_ids_alternative(raw_ids: str) -> dict[str, Any]:
    """Parse one raw CJKVI-IDS alternative string (with optional [TAGS])."""
    raw_ids = raw_ids.strip()
    variant_tags: list[str] = []
    match = VARIANT_PATTERN.search(raw_ids)
    if match:
        variant_tags = [
            tag.upper()
            for tag in re.findall(r"[A-Za-z]+", match.group(1))
        ]
        ids_expression = raw_ids[:match.start()].strip()
    else:
        ids_expression = raw_ids

    result: dict[str, Any] = {
        "raw": raw_ids,
        "expression": ids_expression,
        "variant_tags": variant_tags,
        "status": "parsed",
        "structure": None,
        "error": None,
    }
    try:
        result["structure"] = IDSParser(ids_expression).parse()
    except (ValueError, TypeError, RecursionError) as exc:
        result["status"] = "error"
        result["error"] = str(exc)
    return result


def load_ids_alternatives(ids_path: Path) -> dict[str, list[str]]:
    """Load character -> raw IDS alternative strings from CJKVI ids.txt."""
    if not ids_path.exists():
        raise FileNotFoundError(f"IDS file not found: {ids_path}")

    mapping: dict[str, list[str]] = {}
    with ids_path.open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.rstrip("\r\n")
            if not stripped or stripped.startswith("#"):
                continue
            fields = stripped.split("\t")
            if len(fields) < 3:
                continue
            char = fields[1].strip()
            alts = [field.strip() for field in fields[2:] if field.strip()]
            if char and alts:
                mapping[char] = alts
    return mapping
