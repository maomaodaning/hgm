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
        # Применяем эмбеддинги. 
        # .view(-1) гарантирует, что тензор будет 1D (даже если в нем 1 элемент),
        # а unsqueeze не нужен, так как Embedding сам вернет 2D.
        x_dict = {
            'component': self.comp_emb(x_dict['component'].view(-1)),
            'operator': self.op_emb(x_dict['operator'].view(-1))
        }
        
        # GNN слои
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {key: F.relu(x) for key, x in x_dict.items()}
        x_dict = self.conv2(x_dict, edge_index_dict)
        
        # Безопасный Global Pooling
        num_graphs = batch_dict['component'].max().item() + 1
        graph_emb = torch.zeros(num_graphs, self.comp_emb.embedding_dim, device=x_dict['component'].device)
        
        comp_pool = global_mean_pool(x_dict['component'], batch_dict['component'])
        graph_emb[:comp_pool.size(0)] += comp_pool
        
        if x_dict['operator'].size(0) > 0:
            op_pool = global_mean_pool(x_dict['operator'], batch_dict['operator'])
            graph_emb[:op_pool.size(0)] += op_pool
            
        return self.classifier(graph_emb)