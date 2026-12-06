from torch_geometric.loader import DataLoader
import torch
import torch.nn.functional as F
import json
from pathlib import Path

# Импортируем нашу модель (model.py должен лежать рядом)
from model import HeteroIDSModel 

# ============================================================
# Конфигурация
# ============================================================
MODEL_PATH = "best_model.pt"
GRAPH_PATH = "output/graph_dataset/graphs.pt"
METADATA_PATH = "output/graph_dataset/metadata.json"
VOCAB_PATH = "output/graph_dataset/vocab.json"
HIDDEN_DIM = 128
NUM_CLASSES = 20

# Список категорий (должен совпадать с тем, что был в auto_label_hf.py)
CATEGORIES = [
    "nature", "water", "fire", "plant", "animal", "human",
    "body_part", "action", "emotion", "tool", "building",
    "abstract", "time", "space", "color", "sound",
    "speech", "movement", "state", "other"
]

def load_model(device):
    """Загружает модель и словари."""
    print("Загрузка словарей и метаданных...")
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    num_components = len(vocab["component_vocab"])
    num_operators = len(vocab["operator_vocab"])

    # Загружаем один граф, чтобы получить metadata
    print("Загрузка графов (это может занять пару секунд)...")
    graphs = torch.load(GRAPH_PATH, map_location="cpu", weights_only=False)
    metadata = graphs[0].metadata()

    # Инициализируем модель
    model = HeteroIDSModel(
        hidden_dim=HIDDEN_DIM,
        num_classes=NUM_CLASSES,
        num_components=num_components,
        num_operators=num_operators,
        metadata=metadata
    ).to(device)

    # Загружаем веса
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(f"Файл {MODEL_PATH} не найден. Сначала обучите модель!")
    
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    
    return model, graphs

def predict_character(model, graphs, char, device):
    """Делает предсказание для одного иероглифа."""
    # Нам нужно найти граф, который соответствует этому иероглифу.
    # Так как в HeteroData нет самого символа (только индексы), 
    # мы будем искать его через metadata.json
    
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    
    target_graph_id = None
    for record in meta["records"]:
        if record["character"] == char:
            target_graph_id = record["graph_id"]
            break
            
    if not target_graph_id:
        return None, f"Иероглиф '{char}' не найден в датасете."

    # Находим индекс этого графа в списке (порядок сохраняется)
    graph_index = None
    for i, record in enumerate(meta["records"]):
        if record["graph_id"] == target_graph_id:
            graph_index = i
            break

    if graph_index is None or graph_index >= len(graphs):
        return None, "Ошибка индексации графа."

    # Берем граф
    data = graphs[graph_index].to(device)
    
    # Создаем батч из одного графа (PyG требует batch_dict)
    # Для этого просто добавляем нулевой batch-вектор
    from torch_geometric.data import Batch
    batch = next(iter(DataLoader([data], batch_size=1))).to(device)

    with torch.no_grad():
        out = model(batch.x_dict, batch.edge_index_dict, batch.batch_dict)
        probs = torch.sigmoid(out).squeeze().cpu().numpy()

    # Сортируем результаты
    results = []
    for i, prob in enumerate(probs):
        if prob > 0.1: # Отсекаем совсем невероятные
            results.append((CATEGORIES[i], prob))
            
    results.sort(key=lambda x: x[1], reverse=True)
    return results, None

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Устройство: {device}")
    
    try:
        model, graphs = load_model(device)
    except Exception as e:
        print(f"Ошибка загрузки: {e}")
        return

    print("\n" + "="*50)
    print("HeteroIDS model v0.1")
    print("="*50)
    print("Введите иероглиф: ")

    while True:
        char = input("\nИероглиф: ").strip()
        if char.lower() == 'exit':
            break
        if not char:
            continue

        results, error = predict_character(model, graphs, char, device)
        
        if error:
            print(f"{error}")
            continue
            
        if not results:
            print("Модель не смогла определить семантику (все вероятности < 10%).")
            continue
            
        print(f"\nПредсказание для '{char}':")
        for cat, prob in results[:3]: # Топ-3
            bar = "█" * int(prob * 20)
            print(f"  • {cat:<10} : {prob*100:>5.1f}% {bar}")

if __name__ == "__main__":
    main()