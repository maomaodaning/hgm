import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from sklearn.metrics import f1_score, precision_score, recall_score
import json
from pathlib import Path
from model import HeteroIDSModel

# ============================================================
# Конфигурация
# ============================================================
DATA_DIR = Path("output/semantic_dataset")
BATCH_SIZE = 64
HIDDEN_DIM = 128
NUM_CLASSES = 20 # Должно совпадать с auto_label_hf.p
EPOCHS = 30
LR = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_data():
    print("Загрузка данных...")
    train_data = torch.load(DATA_DIR / "train.pt", weights_only=False)
    val_data = torch.load(DATA_DIR / "val.pt", weights_only=False)
    test_data = torch.load(DATA_DIR / "test.pt", weights_only=False)
    
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)
    
    return train_loader, val_loader, test_loader, train_data

def evaluate(model, loader):
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0
    
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            out = model(batch.x_dict, batch.edge_index_dict, batch.batch_dict)
            loss = F.binary_cross_entropy_with_logits(out, batch.y)
            total_loss += loss.item() * batch.num_graphs
            
            # Применяем сигмоиду и порог 0.5 для multi-label
            preds = (torch.sigmoid(out) > 0.5).cpu().numpy()
            labels = batch.y.cpu().numpy()
            
            all_preds.extend(preds)
            all_labels.extend(labels)
            
    # Считаем метрики
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    micro_f1 = f1_score(all_labels, all_preds, average='micro', zero_division=0)
    
    return total_loss / len(loader.dataset), macro_f1, micro_f1

def main():
    train_loader, val_loader, test_loader, train_data = load_data()
    
    # Получаем метаданные (типы узлов и ребер) из первого графа
    metadata = train_data[0].metadata()
    
    # Получаем количество компонентов и операторов из словарей
    # vocab.json лежит в output/graph_dataset/
    with open("output/graph_dataset/vocab.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)
    num_components = len(vocab["component_vocab"])
    num_operators = len(vocab["operator_vocab"])
    
    print(f"Устройство: {DEVICE}")
    print(f"Узлов component: {num_components}, Узлов operator: {num_operators}")
    
    model = HeteroIDSModel(
        hidden_dim=HIDDEN_DIM, 
        num_classes=NUM_CLASSES,
        num_components=num_components,
        num_operators=num_operators,
        metadata=metadata
    ).to(DEVICE)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    
    best_val_f1 = 0.0
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            
            out = model(batch.x_dict, batch.edge_index_dict, batch.batch_dict)
            loss = F.binary_cross_entropy_with_logits(out, batch.y)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * batch.num_graphs
            
        train_loss = total_loss / len(train_loader.dataset)
        
        # Валидация
        val_loss, val_macro_f1, val_micro_f1 = evaluate(model, val_loader)
        
        print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Macro F1: {val_macro_f1:.4f} | Val Micro F1: {val_micro_f1:.4f}")
        
        # Сохраняем лучшую модель
        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            torch.save(model.state_dict(), "best_model.pt")
            print(f"  --> Сохранена лучшая модель (Macro F1: {best_val_f1:.4f})")
            
    print("\nОбучение завершено!")
    
    # Тестирование
    print("\nЗагрузка лучшей модели для теста...")
    model.load_state_dict(torch.load("best_model.pt"))
    test_loss, test_macro_f1, test_micro_f1 = evaluate(model, test_loader)
    
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Macro F1: {test_macro_f1:.4f}")
    print(f"Test Micro F1: {test_micro_f1:.4f}")

if __name__ == "__main__":
    main()