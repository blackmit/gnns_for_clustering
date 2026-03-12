import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric as pyg
from torch_geometric.data import Data
from torch_geometric.nn.conv import RGCNConv

class RecurrentRelationalGCN(nn.Module):
    """ Recurrent Relational Graph Convolutional Network """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int,
        num_repeats: int,
        num_relations: int,
        **kwargs
    ):
        super(RecurrentRelationalGCN, self).__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.num_repeats = num_repeats

        self.encoder = torch.nn.Linear(in_channels, hidden_channels)
        self.hidden_layers = torch.nn.ModuleList([
            RGCNConv(hidden_channels, hidden_channels, num_relations, **kwargs)
            for _ in range(num_layers)
        ])
        self.decoder = torch.nn.Linear(hidden_channels, out_channels)

    def forward(
        self, 
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor
    ) -> torch.Tensor:
        x = self.encoder(x)
        for _ in range(self.num_repeats): 
            for layer in self.hidden_layers:
                x = F.relu(layer(x, edge_index, edge_type))
        x = self.decoder(x)
        return x
        

    def partial_forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        x = F.relu(self.encoder(x))
        xs = [x]
        for _ in range(self.num_repeats):
            for layer in self.hidden_layers:
                x = F.relu(layer(x, edge_index, edge_type))
                xs.append(x)
        return xs
    
    def partial_forward_pre_relu(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> list[torch.Tensor]:
        x = self.encoder(x)
        xs = [x]
        for _ in range(self.num_repeats):
            for layer in self.hidden_layers:
                x = layer(x, edge_index, edge_type)
                xs.append(x)
                x = F.relu(x)
        return xs

class VNRecurrentRelationalGCN(RecurrentRelationalGCN):
    def forward(self, data: pyg.data.Data) -> torch.Tensor:
        return super().forward(data.x, data.vn_edge_index, data.vn_edge_type)
    
    def partial_forward(self, data: pyg.data.Data) -> torch.Tensor:
        return super().partial_forward(data.x, data.vn_edge_index, data.vn_edge_type)
    
    def partial_forward_pre_relu(self, data: pyg.data.Data) -> torch.Tensor:
        return super().partial_forward_pre_relu(data.x, data.vn_edge_index, data.vn_edge_type)
    
class CompleteRecurrentRelationalGCN(RecurrentRelationalGCN):
    def forward(self, data: pyg.data.Data) -> torch.Tensor:
        return super().forward(data.x, data.complete_edge_index, data.complete_edge_type)
    
    def partial_forward(self, data: pyg.data.Data) -> torch.Tensor:
        return super().partial_forward(data.x, data.complete_edge_index, data.complete_edge_type)
