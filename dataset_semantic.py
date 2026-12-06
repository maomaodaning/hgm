import json
import torch
import random
from collections import defaultdict
from pathlib import Path
from torch_geometric.data import HeteroData

# ============================================================
# Конфигурация
# ============================================================
GRAPH_PATH = "output/graph_dataset/graphs.pt"
METADATA_PATH = "output/graph_dataset/metadata.json" 
SEMANTIC_LABELS_PATH = "data/semantic_labels.json" 
OUTPUT_DIR = Path("output/semantic_dataset")

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
NUM_CLASSES = 20 
SEED = 42

def load_metadata(path):
    """Загружает маппинг graph_id -> character_id из JSON или JSONL."""
    mapping = {}
    p = Path(path)
    
    if not p.exists():
        print(f"ВНИМАНИЕ: Файл {path} не найден! Попробуй указать другой путь.")
        return mapping

    if p.suffix == ".jsonl":
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                mapping[record["graph_id"]] = record["character_id"]
    else:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
            
            #
            if isinstance(data, dict) and "records" in data:
                for item in data["records"]:
                    mapping[item["graph_id"]] = item["character_id"]
            
            # Если это просто список словарей
            elif isinstance(data, list):
                for item in data:
                    mapping[item["graph_id"]] = item["character_id"]
            # Если это уже готовый словарь
            elif isinstance(data, dict):
                for k, v in data.items():
                    if isinstance(v, dict) and "character_id" in v:
                        mapping[k] = v["character_id"]
                    else:
                        mapping[k] = v 
                        
    return mapping

def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Загрузка маппинга (шпаргалки)
    print(f"Загрузка метаданных из {METADATA_PATH}...")
    graph_to_char = load_metadata(METADATA_PATH)
    print(f"Загружено записей в маппинге: {len(graph_to_char)}")

    # 2. Загрузка графов
    print(f"Загрузка графов из {GRAPH_PATH}...")
    graphs = torch.load(GRAPH_PATH, map_location="cpu", weights_only=False)

    # 3. Загрузка семантических меток
    print(f"Загрузка семантических меток из {SEMANTIC_LABELS_PATH}...")
    with open(SEMANTIC_LABELS_PATH, "r", encoding="utf-8") as f:
        semantic_labels = json.load(f)

    # 4. Обработка
    char_to_graphs = defaultdict(list)
    valid_graphs_count = 0
    skipped_count = 0

    # В graphs.pt графы лежат в том же порядке, что и в graphs.jsonl.
    # Если маппинга нет, мы не сможем сопоставить.
    if not graph_to_char:
        raise ValueError("Маппинг пуст. Проверь путь к metadata.json или graphs.jsonl!")

    # Создаем список ключей в том порядке, в котором они шли в jsonl
    ordered_graph_ids = list(graph_to_char.keys())

    for i, data in enumerate(graphs):
        # Берем graph_id по индексу
        if i >= len(ordered_graph_ids):
            break
            
        graph_id = ordered_graph_ids[i]
        char_id = graph_to_char[graph_id]

        if char_id not in semantic_labels:
            skipped_count += 1
            continue
            
        label_indices = semantic_labels[char_id]
        y = torch.zeros(1, NUM_CLASSES, dtype=torch.float)
        for idx in label_indices:
            if 0 <= idx < NUM_CLASSES:
                y[0, idx] = 1.0

        # Присваиваем тензор
        data.y = y
        data.character_id = char_id # На всякий случай сохраняем внутрь графа
            
        char_to_graphs[char_id].append(data)
        valid_graphs_count += 1

    print(f"\nУспешно обработано графов: {valid_graphs_count}")
    print(f"Пропущено: {skipped_count}")
    print(f"Уникальных иероглифов: {len(char_to_graphs)}")

    if valid_graphs_count == 0:
        print("Ошибка: не удалось сопоставить ни один граф. Проверь ключи в JSON.")
        return

    # 5. Разделение
    all_char_ids = list(char_to_graphs.keys())
    random.shuffle(all_char_ids)

    total_chars = len(all_char_ids)
    train_split = int(total_chars * TRAIN_RATIO)
    val_split = int(total_chars * (TRAIN_RATIO + VAL_RATIO))

    train_chars = all_char_ids[:train_split]
    val_chars = all_char_ids[train_split:val_split]
    test_chars = all_char_ids[val_split:]

    train_dataset = []
    for char_id in train_chars:
        train_dataset.extend(char_to_graphs[char_id])

    val_dataset = []
    for char_id in val_chars:
        val_dataset.extend(char_to_graphs[char_id])

    test_dataset = []
    for char_id in test_chars:
        test_dataset.extend(char_to_graphs[char_id])

    print(f"\nРазбиение:")
    print(f"Train: {len(train_chars)} иероглифов, {len(train_dataset)} графов")
    print(f"Val:   {len(val_chars)} иероглифов, {len(val_dataset)} графов")
    print(f"Test:  {len(test_chars)} иероглифов, {len(test_dataset)} графов")

    # 6. Сохранение
    torch.save(train_dataset, OUTPUT_DIR / "train.pt")
    torch.save(val_dataset, OUTPUT_DIR / "val.pt")
    torch.save(test_dataset, OUTPUT_DIR / "test.pt")

    print(f"\nДатасеты сохранены в {OUTPUT_DIR}")

if __name__ == "__main__":
    main()