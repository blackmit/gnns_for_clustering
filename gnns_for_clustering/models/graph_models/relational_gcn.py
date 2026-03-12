import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric as pyg
from torch_geometric.data import Data
from torch_geometric.nn.conv import RGCNConv

def get_activation(activation_name: str):
    match activation_name.lower():
        case "relu":
            return F.relu
        case "none":
            return nn.Identity()

class RelationalGCN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int,
        num_relations: int,
        activation_name: str="ReLU",
        **kwargs
    ):
        super(RelationalGCN, self).__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.activation = get_activation(activation_name)

        self.encoder = nn.Linear(in_channels, hidden_channels) 
        layers = [
            RGCNConv(hidden_channels, hidden_channels, num_relations, **kwargs)
            for _ in range(num_layers)
        ]  
        self.layers = nn.ModuleList(layers)
        self.decoder = nn.Linear(hidden_channels, out_channels)

    def forward(
        self, 
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor
    ) -> torch.Tensor:
        x = self.encoder(x)
        for layer in self.layers:
            x = layer(x, edge_index, edge_type)
            x = self.activation(x)
            
        return self.decoder(x)
    
    def partial_forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> list[torch.Tensor]:
        x = self.encoder(x)
        xs = [x]
        for layer in self.layers:
            x = layer(x, edge_index, edge_type)
            x = self.activation(x)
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
        for layer in self.layers:
            x = layer(x, edge_index, edge_type)
            xs.append(x)
            x = self.activation(x)
        return xs
    
    def partial_forward_with_activations(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor
    ) -> list[torch.Tensor]:
        x = self.encoder(x)
        xs = [x]
        for layer in self.layers:
            x = layer(x, edge_index, edge_type)
            xs.append(x)
            if not isinstance(self.activation, torch.nn.Identity):
                x = self.activation(x)
                xs.append(x)
        return xs
    
    def partial_forward_separated(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor
    ) -> list[torch.Tensor]:
        x = self.encoder(x)
        message_passing_edge_mask = (edge_type == 0)
        xs = [x]
        for layer in self.layers:
            x_mp = layer(x, edge_index[:,message_passing_edge_mask], edge_type[message_passing_edge_mask])
            xs.append(x_mp)
            x = layer(x, edge_index, edge_type)
            xs.append(x) 
            if not isinstance(self.activation, torch.nn.Identity):
                x = self.activation(x)
                xs.append(x)
        return xs

class VNRGCN(RelationalGCN):
    def forward(self, data: pyg.data.Data) -> torch.Tensor:
        return super().forward(data.x, data.vn_edge_index, data.vn_edge_type)
    
    def partial_forward(self, data: pyg.data.Data) -> torch.Tensor:
        return super().partial_forward(data.x, data.vn_edge_index, data.vn_edge_type)
    
    def partial_forward_pre_relu(self, data: pyg.data.Data) -> torch.Tensor:
        return super().partial_forward_pre_relu(data.x, data.vn_edge_index, data.vn_edge_type)
    
    def partial_forward_with_activations(self, data: pyg.data.Data) -> list[torch.Tensor]:
        return super().partial_forward_with_activations(data.x, data.vn_edge_index, data.vn_edge_type)
    
    def partial_forward_separated(self, data: pyg.data.Data) -> list[torch.Tensor]:
        return super().partial_forward_separated(data.x, data.vn_edge_index, data.vn_edge_type)
    
class CompleteRGCN(RelationalGCN):
    def forward(self, data: pyg.data.Data) -> torch.Tensor:
        return super().forward(data.x, data.complete_edge_index, data.complete_edge_type)
    
    def partial_forward(self, data: pyg.data.Data) -> torch.Tensor:
        return super().partial_forward(data.x, data.complete_edge_index, data.complete_edge_type)
