import json
import torch
import random
from collections import defaultdict
from pathlib import Path
from torch_geometric.data import Data, HeteroData

# ============================================================
# Конфигурация
# ============================================================
GRAPH_PATH = "output/graph_dataset/graphs.pt"
SEMANTIC_LABELS_PATH = "data/semantic_labels.json" # Подготовить заранее
OUTPUT_DIR = Path("output/semantic_dataset")

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
NUM_CLASSES = 20 # Потом реальное количество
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
    with open(SEMANTIC_LABELS_PATH, "r", encoding="utf-8") as f:
        semantic_labels = json.load(f)

    # 3. Группировка графов по character_id и присоединение меток
    char_to_graphs = defaultdict(list)
    valid_graphs_count = 0

    for data in graphs:
        char_id = data.character_id if hasattr(data, 'character_id') else data["character_id"]
        
        # Если для иероглифа нет семантической метки, пропускаем его (мы не можем его обучать)
        if char_id not in semantic_labels:
            continue
            
        # Создаем multi-hot вектор для целевой переменной
        label_indices = semantic_labels[char_id]
        y = torch.zeros(1, NUM_CLASSES, dtype=torch.float)
        for idx in label_indices:
            if 0 <= idx < NUM_CLASSES:
                y[0, idx] = 1.0

        # Присваиваем тензор графуы
        if isinstance(data, dict):
            # Если вдруг попался dict вместо HeteroData
            data_obj = HeteroData()
            # ... (тут нужно будет сконвертировать обратно, но в graphs.pt должны быть HeteroData)
            continue 
        else:
            data.y = y
            
        char_to_graphs[char_id].append(data)
        valid_graphs_count += 1

    print(f"Найдено {valid_graphs_count} графов с семантическими метками.")
    print(f"Уникальных иероглифов: {len(char_to_graphs)}")

    # 4. Разделение на train/val/test СТРОГО по character_id
    # Это предотвращает утечку данных (data leakage) между альтернативами одного иероглифа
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

    print(f"\nРазбиение датасета (по иероглифам, а не по графам!):")
    print(f"Train: {len(train_chars)} иероглифов, {len(train_dataset)} графов")
    print(f"Val:   {len(val_chars)} иероглифов, {len(val_dataset)} графов")
    print(f"Test:  {len(test_chars)} иероглифов, {len(test_dataset)} графов")

    # 6. Сохранение
    torch.save(train_dataset, OUTPUT_DIR / "train.pt")
    torch.save(val_dataset, OUTPUT_DIR / "val.pt")
    torch.save(test_dataset, OUTPUT_DIR / "test.pt")

    # Сохраняем словарь классов для дальнейшего использования
    with open(OUTPUT_DIR / "class_info.json", "w", encoding="utf-8") as f:
        json.dump({"num_classes": NUM_CLASSES}, f)

    print(f"\nДатасеты успешно сохранены в {OUTPUT_DIR}")

if __name__ == "__main__":
    main()