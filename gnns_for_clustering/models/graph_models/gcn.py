import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric as pyg
from torch_geometric.data import Data
from torch_geometric.nn.conv import GCNConv

class GCN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int,
        use_residual: bool=False,
        use_normalization: bool=False,
        use_centering: bool=False,
        **kwargs
    ):
        super(GCN, self).__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.use_normalization = use_normalization
        self.use_centering = use_centering
        self.use_residual = use_residual

        self.encoder = nn.Linear(in_channels, hidden_channels) 
        layers = [
            GCNConv(hidden_channels, hidden_channels, **kwargs)
            for _ in range(num_layers)
        ]  
        self.layers = nn.ModuleList(layers)
        self.decoder = nn.Linear(hidden_channels, out_channels)

    def forward(
        self, 
        data: pyg.data.Data
    ) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, getattr(data, "batch", None)
        x = self.encoder(x)
        for layer in self.layers:
            if self.use_residual:
                residual = x
            x = layer(x, edge_index)
            if self.use_centering:
                mean = pyg.nn.pool.global_mean_pool(x, batch)
                x = x - mean[batch]
            if self.use_normalization:
                norm = torch.norm(pyg.utils.to_dense_batch(x, batch)[0], dim=1)
                x = x / norm[batch]
            x = F.relu(x)
            if self.use_residual:
                x = x + residual
            
        return self.decoder(x)
    
    def partial_forward(
        self,
        data: pyg.data.Data,
    ) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, getattr(data, "batch", None)
        x = self.encoder(x)
        xs = [x]
        for layer in self.layers: # zip with range iterates for min length of the two arrays
            if self.use_residual:
                residual = x
            x = layer(x, edge_index)
            if self.use_centering:
                mean = pyg.nn.pool.global_mean_pool(x, batch)
                x = x - mean[batch]
            if self.use_normalization:
                norm = torch.norm(pyg.utils.to_dense_batch(x, batch)[0], dim=1)
                x = x / norm[batch]
            x = F.relu(x)
            if self.use_residual:
                x = x + residual
            xs.append(x)
        return xs

    
    def all_forward(
        self,
        data: pyg.data.Data
    ) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, getattr(data, "batch", None)
        xs = []
        x = self.encoder(x)
        xs.append(x)
        for layer in self.layers: # zip with range iterates for min length of the two arrays
            x = layer(x, edge_index)
            x = F.relu(x)
            if self.use_centering:
                mean = pyg.nn.pool.global_mean_pool(x, batch)
                x = x - mean[batch]
            if self.use_normalization:
                norm = torch.norm(pyg.utils.to_dense_batch(x, batch)[0], dim=1)
                x = x / norm[batch]
            xs.append(x)
        return self.decoder(torch.stack(xs, dim=1))  
    
    def partial_forward_pre_relu(
        self,
        data: pyg.data.Data
    ) -> list[torch.Tensor]:
        x, edge_index, batch = data.x, data.edge_index, getattr(data, "batch", None)
        x = self.encoder(x)
        xs = [x]
        for layer in self.layers:
            x = layer(x, edge_index)
            if self.use_centering:
                mean = pyg.nn.pool.global_mean_pool(x, batch)
                x = x - mean[batch]
            if self.use_normalization:
                norm = torch.norm(pyg.utils.to_dense_batch(x, batch)[0], dim=1)
                x = x / norm[batch]
            xs.append(x)
            x = F.relu(x)
        return xs
    
