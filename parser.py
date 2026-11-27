"""
МОДУЛЬ ПАРСИНГА И ПОСТРОЕНИЯ ГРАФОВ ДЛЯ ИЕРОГЛИФОВ (IDS)
====================================================================
Данный модуль реализует пайплайн предобработки данных для графовой 
нейросетевой модели (Graph VAE). Он решает задачу перевода линейной 
текстовой записи иероглифа в его структурное графовое представление.

Основные компоненты:
1. IDSParser: Рекурсивный парсер строк IDS (Ideographic Description Sequence).
   Разбирает префиксную нотацию (например, '⿰木目') и строит иерархическое 
   дерево. Поддерживает обработку Unicode-ссылок вида '&U+XXXX;'.

2. GraphBuilder: Обходчик дерева, который конвертирует иерархию в 
   гетерогенный граф. 
   - Узлы (Nodes): радикалы иероглифа и виртуальные узлы-операторы.
   - Ребра (Edges): направленные связи от оператора к компонентам. 
     Каждому ребру присваивается тип (ID от 0 до 11), соответствующий 
     пространственному отношению (например, 0 - слева-справа, 1 - сверху-вниз).

3. create_pyg_data: Функция сборки графа в формат HeteroData (библиотека 
   PyTorch Geometric) для последующей подачи в GNN-энкодер.

Пайплайн: IDS-строка -> Дерево (dict) -> Списки узлов/ребер -> HeteroData.
"""
import re
from typing import Union, Dict, Any, List, Tuple
import torch
from torch_geometric.data import HeteroData

# список всех 12 операторов IDS
IDS_OPERATORS = {'⿰', '⿱', '⿲', '⿳', '⿴', '⿵', '⿶', '⿷', '⿸', '⿹', '⿺', '⿻'}

# словарь: сколько аргументов требует каждый оператор
OPERATOR_ARITY = {
    '⿰': 2, '⿱': 2, '⿴': 2, '⿵': 2, '⿶': 2, '⿷': 2, 
    '⿸': 2, '⿹': 2, '⿺': 2,
    '⿲': 3, '⿳': 3,
    '⿻': 2
}

class IDSParser:
    def __init__(self, ids_string: str):
        # очищаем от пробелов и комментариев (на случай сырых строк из файлов)
        self.ids_string = ids_string.strip()
        self.pos = 0

    def parse(self) -> Dict[str, Any]:
        tree = self._parse_node()
        
        if self.pos < len(self.ids_string):
            raise ValueError(f"ошибка парсинга: лишние символы на позиции {self.pos}: '{self.ids_string[self.pos:]}'")
            
        return tree

    def _parse_node(self) -> Dict[str, Any]:
        if self.pos >= len(self.ids_string):
            raise ValueError("неожиданный конец строки")

        char = self.ids_string[self.pos]
        
        # 1. если оператор
        if char in IDS_OPERATORS:
            operator = char
            self.pos += 1
            arity = OPERATOR_ARITY[operator]
            
            children = []
            for _ in range(arity):
                children.append(self._parse_node())
                
            return {
                "type": "operator",
                "value": operator,
                "children": children
            }
            
        # 2. если ссылка на юникод вида &U+4E00; или &4E00;
        elif char == '&':
            # ищем закрывающую точку с запятой
            end_pos = self.ids_string.find(';', self.pos)
            if end_pos == -1:
                raise ValueError(f"незакрытая ссылка на юникод с позиции {self.pos}")
            
            ref_str = self.ids_string[self.pos:end_pos+1]
            
            # извлекаем код (U+4E00 или 4E00)
            match = re.search(r'([0-9A-Fa-f]+)', ref_str)
            if not match:
                raise ValueError(f"невалидная ссылка: {ref_str}")
                
            hex_code = match.group(1)
            
            # восстанавливаем реальный символ из юникода
            try:
                component_char = chr(int(hex_code, 16))
            except ValueError:
                raise ValueError(f"невалидный код юникода: {hex_code}")
                
            self.pos = end_pos + 1
            return {
                "type": "component",
                "value": component_char,
                "children": []
            }

        # 3. если обычный радикал/символ
        else:
            self.pos += 1
            return {
                "type": "component",
                "value": char,
                "children": []
            }


class GraphBuilder:
    def __init__(self):
        self.node_features = []  # список словарей с данными узлов
        self.edges = []          # список кортежей (src, dst, edge_type)
        self.node_map = {}       # чтобы переиспользовать одинаковые узлы (опционально)
        
        # маппинг операторов в числовые id для типов ребер
        self.edge_type_map = {
            '⿰': 0, '⿱': 1, '⿲': 2, '⿳': 3, 
            '⿴': 4, '⿵': 5, '⿶': 6, '⿷': 7, 
            '⿸': 8, '⿹': 9, '⿺': 10, '⿻': 11
        }

    def build(self, tree: Dict[str, Any]) -> Tuple[List, List]:
        # запуск обхода
        self._traverse(tree)
        return self.node_features, self.edges

    def _traverse(self, node: Dict[str, Any]) -> int:
        # создаем индекс для текущего узла
        node_idx = len(self.node_features)
        
        if node["type"] == "component":
            self.node_features.append({
                "type": "component",
                "value": node["value"]
            })
            return node_idx
            
        elif node["type"] == "operator":
            self.node_features.append({
                "type": "operator",
                "value": node["value"]
            })
            
            edge_type = self.edge_type_map[node["value"]]
            
            # 1. сначала обходим всех детей и собираем их индексы
            child_indices = []
            for child in node["children"]:
                child_idx = self._traverse(child)
                child_indices.append(child_idx)
                
            # 2. теперь добавляем ребра в правильном порядке
            for child_idx in child_indices:
                self.edges.append((node_idx, child_idx, edge_type))
                
            return node_idx

# создание HeteroData
def create_pyg_data(nodes: List[Dict], edges: List[Tuple[int, int, int]], vocab: Dict[str, int]) -> HeteroData:
    """
    Превращает списки узлов и ребер в объект HeteroData.
    vocab: словарь, сопоставляющий символ (например, '木') его числовому индексу в общем словаре.
    """
    data = HeteroData()
    
    # 1. признаки узлов (x)
    # берем индекс каждого узла из словаря. если символа нет (для теста), ставим 0.
    node_indices = [vocab.get(n["value"], 0) for n in nodes]
    data['node'].x = torch.tensor(node_indices, dtype=torch.long)
    
    # 2. группируем ребра по типам
    edge_dict = {}
    for src, dst, etype in edges:
        if etype not in edge_dict:
            edge_dict[etype] = []
        edge_dict[etype].append((src, dst))
        
    # 3. добавляем в HeteroData
    for etype, edge_list in edge_dict.items():
        # edge_index должен быть формы [2, num_edges]
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        # строковое имя типа ребра (например, '0' для ⿰)
        data['node', str(etype), 'node'].edge_index = edge_index
        
    return data


# test
if __name__ == "__main__":
    # Создаем искусственный словарь (в реальности он будет строиться по всему датасету).
    # Пусть: 0 - unknown, 1 - ⿰, 2 - 言, 3 - ⿱, 4 - 五, 5 - 口, 6 - 木, 7 - 囗
    test_vocab = {'⿰': 1, '言': 2, '⿱': 3, '五': 4, '口': 5, '木': 6, '囗': 7}
    
    control_tests = [
        "⿲木言木",                          # арность 3
        "⿳木⿲言言言木",                     # вложенность
        "⿴囗木",                            # окружение
        "⿱&U+6C34;⿰&U+6728;&U+76EE;",      # юникод-ссылки
        "⿰木"                               # невалидная (не хватает ребенка)
    ]

    for test_str in control_tests:
        print(f"\n--- ТЕСТ: {test_str} ---")
        try:
            parser = IDSParser(test_str)
            tree = parser.parse()
            
            builder = GraphBuilder()
            nodes, edges = builder.build(tree)
            
            print("кол-во узлов:", len(nodes))
            print("кол-во ребер:", len(edges))
            print("edges:", edges)
            
            # проверка производства HeteroData
            pyg_data = create_pyg_data(nodes, edges, test_vocab)
            print("HeteroData:")
            print(pyg_data)
            print("node features (x):", pyg_data['node'].x)
            
        except Exception as e:
            print(f"ожидаемая ошибка (так как пример заведомо невалидный): {e}")