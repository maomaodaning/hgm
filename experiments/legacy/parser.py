
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple


# ============================================================
# IDS grammar
# ============================================================

IDS_OPERATORS = {
    "⿰", "⿱", "⿲", "⿳",
    "⿴", "⿵", "⿶", "⿷",
    "⿸", "⿹", "⿺", "⿻",
}

OPERATOR_ARITY = {
    "⿰": 2,
    "⿱": 2,
    "⿲": 3,
    "⿳": 3,
    "⿴": 2,
    "⿵": 2,
    "⿶": 2,
    "⿷": 2,
    "⿸": 2,
    "⿹": 2,
    "⿺": 2,
    "⿻": 2,
}


# Позиционные отношения между оператором и его дочерними узлами.
# Для операторов окружения используются нейтральные названия,
# не предполагающие дополнительной семантической интерпретации.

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


# Формат ссылок на Unicode-кодовые точки:
# &U+6C34; или &6C34;
UNICODE_REFERENCE_PATTERN = re.compile(
    r"&(?:U\+)?([0-9A-Fa-f]{1,6});"
)


# ============================================================
# IDS Parser
# ============================================================

class IDSParser:
    """
    Рекурсивный парсер строк IDS.

    Результат представляет собой дерево из двух типов узлов:
      - operator
      - component

    Поддерживаются Unicode-ссылки вида &U+XXXX; и &XXXX;.
    """

    def __init__(
        self,
        ids_string: str,
        max_depth: int = 100,
        ignore_whitespace: bool = True,
    ):
        if not isinstance(ids_string, str):
            raise TypeError("IDS input must be a string.")

        self.ids_string = ids_string
        self.max_depth = max_depth
        self.ignore_whitespace = ignore_whitespace
        self.pos = 0

    def parse(self) -> Dict[str, Any]:
        self.pos = 0

        self._skip_whitespace()

        if self.pos >= len(self.ids_string):
            raise ValueError("Empty IDS expression.")

        tree = self._parse_node(depth=0)

        self._skip_whitespace()

        if self.pos != len(self.ids_string):
            remaining = self.ids_string[self.pos:]
            raise ValueError(
                f"Unexpected trailing content at position "
                f"{self.pos}: {remaining!r}"
            )

        return tree

    def _skip_whitespace(self) -> None:
        if not self.ignore_whitespace:
            return

        while (
            self.pos < len(self.ids_string)
            and self.ids_string[self.pos].isspace()
        ):
            self.pos += 1

    def _parse_node(self, depth: int) -> Dict[str, Any]:
        if depth > self.max_depth:
            raise ValueError(
                f"Maximum IDS nesting depth exceeded: {self.max_depth}"
            )

        self._skip_whitespace()

        if self.pos >= len(self.ids_string):
            raise ValueError(
                "Unexpected end of IDS expression."
            )

        char = self.ids_string[self.pos]

        # IDS operator
        if char in IDS_OPERATORS:
            operator = char
            self.pos += 1

            arity = OPERATOR_ARITY[operator]
            children = []

            for _ in range(arity):
                children.append(
                    self._parse_node(depth + 1)
                )

            return {
                "type": "operator",
                "value": operator,
                "children": children,
            }

        # Unicode reference
        if char == "&":
            match = UNICODE_REFERENCE_PATTERN.match(
                self.ids_string,
                self.pos,
            )

            if match is None:
                raise ValueError(
                    f"Invalid Unicode reference at position {self.pos}."
                )

            hex_value = match.group(1)
            codepoint = int(hex_value, 16)

            if codepoint > 0x10FFFF:
                raise ValueError(
                    f"Unicode code point out of range: U+{hex_value}"
                )

            if 0xD800 <= codepoint <= 0xDFFF:
                raise ValueError(
                    f"Unicode surrogate is not a valid scalar value: "
                    f"U+{hex_value}"
                )

            component = chr(codepoint)
            self.pos = match.end()

            return {
                "type": "component",
                "value": component,
                "children": [],
            }

        # Ordinary component
        self.pos += 1

        return {
            "type": "component",
            "value": char,
            "children": [],
        }


# ============================================================
# Graph Builder
# ============================================================

class GraphBuilder:
    """
    Преобразование IDS-дерева в граф.

    Типы узлов:
      - component
      - operator

    Направленные связи:
      operator -> component/operator

    Для каждой связи также создаётся обратная связь:
      component/operator -> operator

    Повторяющиеся компоненты не объединяются.
    Каждое вхождение компонента представлено отдельным узлом.
    """

    def __init__(self):
        self.nodes: List[Dict[str, Any]] = []
        self.edges: List[Dict[str, Any]] = []
        self.root_id: Optional[int] = None

    def build(self, tree: Dict[str, Any]) -> Dict[str, Any]:
        # Состояние сбрасывается при каждом построении графа.
        self.nodes = []
        self.edges = []
        self.root_id = None

        self._validate_tree_node(tree)

        self.root_id = self._traverse(
            node=tree,
            depth=0,
            path="",
        )

        return {
            "nodes": self.nodes,
            "edges": self.edges,
            "root_id": self.root_id,
            "root_type": self.nodes[self.root_id]["type"],
        }

    def _validate_tree_node(self, node: Dict[str, Any]) -> None:
        if not isinstance(node, dict):
            raise TypeError("Tree node must be a dictionary.")

        node_type = node.get("type")
        value = node.get("value")
        children = node.get("children")

        if node_type not in {"component", "operator"}:
            raise ValueError(f"Unknown node type: {node_type!r}")

        if not isinstance(value, str) or len(value) == 0:
            raise ValueError("Node value must be a non-empty string.")

        if not isinstance(children, list):
            raise ValueError("Node children must be a list.")

        if node_type == "component":
            if children:
                raise ValueError(
                    "Component nodes cannot have children."
                )

        elif node_type == "operator":
            if value not in OPERATOR_ARITY:
                raise ValueError(
                    f"Unsupported IDS operator: {value!r}"
                )

            expected_arity = OPERATOR_ARITY[value]

            if len(children) != expected_arity:
                raise ValueError(
                    f"Operator {value} expects {expected_arity} "
                    f"children, received {len(children)}."
                )

        for child in children:
            self._validate_tree_node(child)

    def _traverse(
        self,
        node: Dict[str, Any],
        depth: int,
        path: str,
    ) -> int:

        node_id = len(self.nodes)

        node_type = node["type"]
        value = node["value"]

        self.nodes.append({
            "id": node_id,
            "type": node_type,
            "value": value,
            "depth": depth,
            "path": path,
        })

        if node_type == "component":
            return node_id

        operator = value
        relations = OPERATOR_RELATIONS[operator]

        for child_position, child in enumerate(node["children"]):
            child_path = (
                f"{path}.{child_position}"
                if path
                else str(child_position)
            )

            child_id = self._traverse(
                node=child,
                depth=depth + 1,
                path=child_path,
            )

            relation = relations[child_position]

            self.edges.append({
                "source_id": node_id,
                "target_id": child_id,
                "relation": relation,
                "operator": operator,
            })

        return node_id


# ============================================================
# Vocabulary utilities
# ============================================================

def build_vocab(
    tokens: List[str],
    add_unk: bool = True,
) -> Dict[str, int]:
    """
    Создание словаря токенов.

    Индекс 0 зарезервирован для UNK, если add_unk=True.
    """

    unique_tokens = sorted(set(tokens))

    vocab = {}

    if add_unk:
        vocab["<UNK>"] = 0

    for token in unique_tokens:
        if token not in vocab:
            vocab[token] = len(vocab)

    return vocab


def build_graph_vocabs(
    graphs: List[Dict[str, Any]],
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """
    Создание отдельных словарей для компонентов и операторов.
    """

    component_tokens = set()
    operator_tokens = set()

    for graph in graphs:
        for node in graph["nodes"]:
            if node["type"] == "component":
                component_tokens.add(node["value"])
            elif node["type"] == "operator":
                operator_tokens.add(node["value"])

    component_vocab = build_vocab(
        list(component_tokens),
        add_unk=True,
    )

    operator_vocab = build_vocab(
        list(operator_tokens),
        add_unk=True,
    )

    return component_vocab, operator_vocab


# ============================================================
# PyTorch Geometric conversion
# ============================================================

def create_pyg_data(
    graph: Dict[str, Any],
    component_vocab: Dict[str, int],
    operator_vocab: Dict[str, int],
    unknown_token: Optional[str] = "<UNK>",
):
    """
    Преобразование графа в torch_geometric.data.HeteroData.

    Узлы:
      data["component"]
      data["operator"]

    Примеры прямых отношений:
      ("operator", "left", "component")
      ("operator", "right", "operator")

    Обратные отношения:
      ("component", "rev_left", "operator")
      ("operator", "rev_right", "operator")
    """

    try:
        import torch
        from torch_geometric.data import HeteroData
    except ImportError as exc:
        raise ImportError(
            "PyTorch and PyTorch Geometric are required."
        ) from exc

    data = HeteroData()

    node_indices = {
        "component": {},
        "operator": {},
    }

    node_tokens = {
        "component": [],
        "operator": [],
    }

    vocabularies = {
        "component": component_vocab,
        "operator": operator_vocab,
    }

    # --------------------------------------------------------
    # Node encoding
    # --------------------------------------------------------

    for node in graph["nodes"]:
        node_type = node["type"]
        value = node["value"]

        vocab = vocabularies[node_type]

        if value in vocab:
            token_id = vocab[value]
        elif (
            unknown_token is not None
            and unknown_token in vocab
        ):
            token_id = vocab[unknown_token]
        else:
            raise ValueError(
                f"Token {value!r} is missing from "
                f"{node_type} vocabulary."
            )

        local_index = len(node_tokens[node_type])

        node_indices[node_type][node["id"]] = local_index
        node_tokens[node_type].append(token_id)

    for node_type in ("component", "operator"):
        data[node_type].x = torch.tensor(
            node_tokens[node_type],
            dtype=torch.long,
        )

        data[node_type].num_nodes = len(
            node_tokens[node_type]
        )

    # --------------------------------------------------------
    # Edge encoding
    # --------------------------------------------------------

    edge_groups = defaultdict(list)

    for edge in graph["edges"]:
        source_node = graph["nodes"][edge["source_id"]]
        target_node = graph["nodes"][edge["target_id"]]

        source_type = source_node["type"]
        target_type = target_node["type"]

        if source_type != "operator":
            raise ValueError(
                "Only operator nodes can be edge sources."
            )

        source_index = node_indices[source_type][
            edge["source_id"]
        ]

        target_index = node_indices[target_type][
            edge["target_id"]
        ]

        relation = edge["relation"]

        # Прямая связь: оператор -> дочерний узел.
        edge_groups[
            (source_type, relation, target_type)
        ].append((source_index, target_index))

        # Обратная связь: дочерний узел -> оператор.
        reverse_relation = f"rev_{relation}"

        edge_groups[
            (target_type, reverse_relation, source_type)
        ].append((target_index, source_index))

    for edge_type, edge_list in edge_groups.items():
        if edge_list:
            edge_index = torch.tensor(
                edge_list,
                dtype=torch.long,
            ).t().contiguous()
        else:
            edge_index = torch.empty(
                (2, 0),
                dtype=torch.long,
            )

        data[edge_type].edge_index = edge_index

    # --------------------------------------------------------
    # Root node metadata
    # --------------------------------------------------------

    root_id = graph["root_id"]
    root_node = graph["nodes"][root_id]

    data.root_index = torch.tensor(
        [node_indices[root_node["type"]][root_id]],
        dtype=torch.long,
    )

    # 0 = component, 1 = operator
    data.root_type_id = torch.tensor(
        [0 if root_node["type"] == "component" else 1],
        dtype=torch.long,
    )

    return data


# ============================================================
# Example and validation
# ============================================================

if __name__ == "__main__":

    examples = [
        "⿰木火",
        "⿱日月",
        "⿲木言木",
        "⿳木⿲言言言木",
        "⿴囗木",
        "⿱&U+6C34;⿰&U+6728;&U+76EE;",
        "河",
    ]

    parser = IDSParser()
    builder = GraphBuilder()

    graphs = []

    for ids_string in examples:
        tree = parser.parse() if False else IDSParser(
            ids_string
        ).parse()

        graph = builder.build(tree)
        graphs.append(graph)

        print(f"\nIDS: {ids_string}")
        print("Root:", graph["root_id"])
        print("Nodes:")

        for node in graph["nodes"]:
            print(" ", node)

        print("Edges:")

        for edge in graph["edges"]:
            print(" ", edge)

    # Словари формируются по всему набору графов.
    component_vocab, operator_vocab = build_graph_vocabs(
        graphs
    )

    print("\nComponent vocabulary:", component_vocab)
    print("Operator vocabulary:", operator_vocab)

    # Проверка повторного использования GraphBuilder.
    single_tree = IDSParser("⿰木火").parse()
    single_graph = builder.build(single_tree)

    assert len(single_graph["nodes"]) == 3
    assert len(single_graph["edges"]) == 2

    # Проверка структуры позиционных отношений.
    relations = {
        edge["relation"]
        for edge in single_graph["edges"]
    }

    assert relations == {"left", "right"}

    # Проверка обработки некорректного IDS.
    invalid_examples = [
        "⿰木",
        "⿰木火水",
        "⿱&U+110000;月",
        "⿰&U+12G4;木",
    ]

    for invalid_ids in invalid_examples:
        try:
            IDSParser(invalid_ids).parse()
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"Invalid IDS was accepted: {invalid_ids}"
            )

    print("\nAll parser and graph tests passed.")
