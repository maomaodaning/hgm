import torch
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, SAGEConv, Linear
from torch_geometric.nn import global_mean_pool

class HeteroIDSModel(torch.nn.Module):
    def __init__(self, hidden_dim, num_classes, num_components, num_operators, metadata):
        super().__init__()
        
        # 1. Эмбеддинги для узлов (x — это int64 индексы)
        self.comp_emb = torch.nn.Embedding(num_components, hidden_dim)
        self.op_emb = torch.nn.Embedding(num_operators, hidden_dim)
        
        # 2. Слой HeteroConv (агрегация соседей)
        # Создаем отдельный SAGEConv для каждого типа ребра (например, 'left', 'rev_left' и т.д.)
        self.conv1 = HeteroConv({
            edge_type: SAGEConv(hidden_dim, hidden_dim)
            for edge_type in metadata[1]
        }, aggr='sum')
        
        # 3. Второй слой для более глубокого понимания
        self.conv2 = HeteroConv({
            edge_type: SAGEConv(hidden_dim, hidden_dim)
            for edge_type in metadata[1]
        }, aggr='sum')
        
        # 4. Классификатор (MLP)
        self.classifier = torch.nn.Sequential(
            Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            Linear(hidden_dim, num_classes)
        )

    def forward(self, x_dict, edge_index_dict, batch_dict):
        # Применяем эмбеддинги
        x_dict = {
            'component': self.comp_emb(x_dict['component']),
            'operator': self.op_emb(x_dict['operator'])
        }
        
        # GNN слои (передаем информацию по ребрам)
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {key: F.relu(x) for key, x in x_dict.items()}
        
        x_dict = self.conv2(x_dict, edge_index_dict)
        
        # Global Pooling: собираем признаки всех узлов в один вектор для каждого графа
        # У нас два типа узлов, поэтому мы усредняем их и складываем
        comp_pool = global_mean_pool(x_dict['component'], batch_dict['component'])
        op_pool = global_mean_pool(x_dict['operator'], batch_dict['operator'])
        
        # Если в графе нет операторов (одиночный компонент), op_pool будет нулевым. 
        # Поэтому просто складываем.
        graph_emb = comp_pool + op_pool
        
        # Классификация
        out = self.classifier(graph_emb)
        return out