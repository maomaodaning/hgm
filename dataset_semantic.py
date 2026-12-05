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
SEMANTIC_LABELS_PATH = "data/semantic_labels.json" 
OUTPUT_DIR = Path("output/semantic_dataset")

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
NUM_CLASSES = 20 # равно кол-ву категорий в auto_label.py
SEED = 42

def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Загрузка графов
    print(f"Загрузка графов из {GRAPH_PATH}...")
    graphs = torch.load(GRAPH_PATH, map_location="cpu", weights_only=False)

    # 2. Загрузка семантических меток
    print(f"Загрузка семантических меток из {SEMANTIC_LABELS_PATH}...")
    if not Path(SEMANTIC_LABELS_PATH).exists():
        raise FileNotFoundError(f"Файл {SEMANTIC_LABELS_PATH} не найден. Сначала запусти auto_label.py!")
        
    with open(SEMANTIC_LABELS_PATH, "r", encoding="utf-8") as f:
        semantic_labels = json.load(f)

    # 3. Группировка графов по character_id и присоединение меток
    char_to_graphs = defaultdict(list)
    valid_graphs_count = 0
    skipped_count = 0

    for i, data in enumerate(graphs):
        # Проверка, что это HeteroData
        if not isinstance(data, HeteroData):
            print(f"Внимание: объект {i} не является HeteroData. Пропуск.")
            skipped_count += 1
            continue

        # Достаем character_id (он был сохранен в граф при сборке)
        # Если его нет как атрибута, пробуем найти в словаре (на всякий случай)
        char_id = getattr(data, "character_id", None)
        if char_id is None:
            # Если в сборке character_id лежал внутри data["character_id"] или в metadata
            print(f"Внимание: у графа {i} нет атрибута character_id. Пропуск.")
            skipped_count += 1
            continue
            
        # Если для иероглифа нет семантической метки, пропускаем
        if char_id not in semantic_labels:
            skipped_count += 1
            continue
            
        # Создаем multi-hot вектор
        label_indices = semantic_labels[char_id]
        y = torch.zeros(1, NUM_CLASSES, dtype=torch.float)
        for idx in label_indices:
            if 0 <= idx < NUM_CLASSES:
                y[0, idx] = 1.0

        # Присваиваем тензор графу
        data.y = y
            
        char_to_graphs[char_id].append(data)
        valid_graphs_count += 1

    print(f"\nУспешно обработано графов: {valid_graphs_count}")
    print(f"Пропущено (нет метки или ошибка): {skipped_count}")
    print(f"Уникальных иероглифов с метками: {len(char_to_graphs)}")

    if valid_graphs_count == 0:
        print("Ошибка: не найдено ни одного графа с метками. Проверь совпадение ключей в JSON.")
        return

    # 4. Разделение на train/val/test СТРОГО по character_id
    all_char_ids = list(char_to_graphs.keys())
    random.shuffle(all_char_ids)

    total_chars = len(all_char_ids)
    train_split = int(total_chars * TRAIN_RATIO)
    val_split = int(total_chars * (TRAIN_RATIO + VAL_RATIO))

    train_chars = all_char_ids[:train_split]
    val_chars = all_char_ids[train_split:val_split]
    test_chars = all_char_ids[val_split:]

    # 5. Сборка итоговых списков графов
    train_dataset = []
    for char_id in train_chars:
        train_dataset.extend(char_to_graphs[char_id])

    val_dataset = []
    for char_id in val_chars:
        val_dataset.extend(char_to_graphs[char_id])

    test_dataset = []
    for char_id in test_chars:
        test_dataset.extend(char_to_graphs[char_id])

    print(f"\nРазбиение датасета:")
    print(f"Train: {len(train_chars)} иероглифов, {len(train_dataset)} графов")
    print(f"Val:   {len(val_chars)} иероглифов, {len(val_dataset)} графов")
    print(f"Test:  {len(test_chars)} иероглифов, {len(test_dataset)} графов")

    # 6. Сохранение
    torch.save(train_dataset, OUTPUT_DIR / "train.pt")
    torch.save(val_dataset, OUTPUT_DIR / "val.pt")
    torch.save(test_dataset, OUTPUT_DIR / "test.pt")

    print(f"\nДатасеты успешно сохранены в {OUTPUT_DIR}")

if __name__ == "__main__":
    main()