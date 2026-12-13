from torch_geometric.loader import DataLoader
import torch
import torch.nn.functional as F
import json
from pathlib import Path
import sys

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

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Устройство: {device}")
    
    print("Загрузка словарей и метаданных...")
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    num_components = len(vocab["component_vocab"])
    num_operators = len(vocab["operator_vocab"])
    
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
        
    char_to_index = {}
    for i, record in enumerate(meta["records"]):
        char_to_index[record["character"]] = i
        
    print("Загрузка графов (это может занять время)...")
    graphs = torch.load(GRAPH_PATH, map_location="cpu", weights_only=False)
    metadata = graphs[0].metadata()
    
    print("Инициализация модели...")
    model = HeteroIDSModel(
        hidden_dim=HIDDEN_DIM,
        num_classes=NUM_CLASSES,
        num_components=num_components,
        num_operators=num_operators,
        metadata=metadata
    ).to(device)
    
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(f"Файл модели {MODEL_PATH} не найден. Сначала обучите модель.")
        
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    
    print("\n" + "="*50)
    print("HeteroIDS model v0.1")
    print("="*50)
    print("Введите иероглиф (или 'exit' для выхода): ")

    while True:
        try:
            char = input("\nИероглиф: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nВыход...")
            break

        if char.lower() in ['exit', 'quit']:
            print("Выход...")
            break
        if not char:
            continue

        if char not in char_to_index:
            print(f"Иероглиф '{char}' не найден в датасете.")
            continue
            
        graph_idx = char_to_index[char]
        data = graphs[graph_idx].to(device)
        
        batch = next(iter(DataLoader([data], batch_size=1))).to(device)

        with torch.no_grad():
            out = model(batch.x_dict, batch.edge_index_dict, batch.batch_dict)
            probs = torch.sigmoid(out).squeeze().cpu().numpy()

        results = []
        for i, prob in enumerate(probs):
            if prob > 0.1:
                results.append((CATEGORIES[i], prob))
                
        results.sort(key=lambda x: x[1], reverse=True)
        
        if not results:
            print("Модель не смогла определить семантику (все вероятности < 10%).")
            continue
            
        print(f"\nПредсказание для '{char}':")
        for cat, prob in results[:3]:
            bar = "█" * int(prob * 20)
            print(f"  • {cat:<10} : {prob*100:>5.1f}% {bar}")

    # Принудительная очистка и выход без трейсбеков
    sys.exit(0)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # Если нажали Ctrl+C прямо во время работы
        print("\nПринудительное завершение.")
        sys.exit(0)