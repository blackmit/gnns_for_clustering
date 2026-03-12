import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric as pyg
from torch_geometric.data import Data
from torch_geometric.nn.conv import GCNConv

from gnns_for_clustering.layers.deepsets import DeepSetsLayer


BATCH_NODE_DIM = BATCH_DIM_NODE = (0, 2, 1)

class GCNDeepsets(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_message_passing_layers: int,
        num_deepsets_layers: int,
        use_residual: bool=False,
        **kwargs
    ):
        super(GCNDeepsets, self).__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_message_passing_layers = num_message_passing_layers
        self.num_deepsets_layers = num_deepsets_layers
        self.use_residual = use_residual

        self.encoder = nn.Linear(in_channels, hidden_channels) 
        self.message_passing_layers = nn.ModuleList([
            GCNConv(hidden_channels, hidden_channels, **kwargs)
            for _ in range(num_message_passing_layers)
        ])
        self.deepsets_layers = nn.ModuleList([
            DeepSetsLayer(hidden_channels, hidden_channels)
            for _ in range(num_deepsets_layers)
        ])
        self.decoder = nn.Linear(hidden_channels, out_channels)

    def forward(
        self, 
        data: pyg.data.Data
    ) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, getattr(data, "batch", None)
        x = self.encoder(x)
        for layer in self.message_passing_layers:
            if self.use_residual:
                residual = x
            x = layer(x, edge_index)
            x = F.relu(x)
            if self.use_residual:
                x = x + residual
        x, real_nodes_mask = pyg.utils.to_dense_batch(x, batch) # (n_tot, d) -> (b, n_max, d)
        x = x.permute(BATCH_DIM_NODE) # (b, n_max, d) -> (b, d, n_max)
        for layer in self.deepsets_layers:
            x = layer(x)
            x = F.relu(x)
        x = x.permute(BATCH_NODE_DIM)[real_nodes_mask] # (b, d, n_max) -> (b, n_max, d) -> (n_tot, d)
        return self.decoder(x)
    
    def partial_forward(
        self,
        data: pyg.data.Data,
    ) -> torch.Tensor:
        x, edge_index = data.x, data.edge_index
        x = self.encoder(x)
        xs = [x]
        for layer in self.message_passing_layers: 
            if self.use_residual:
                residual = x
            x = layer(x, edge_index)
            x = F.relu(x)
            if self.use_residual:
                x = x + residual
            xs.append(x)
        return xs

    
    def all_forward(
        self,
        data: pyg.data.Data
    ) -> torch.Tensor:
        x, edge_index = data.x, data.edge_index
        xs = []
        x = self.encoder(x)
        xs.append(x)
        for layer in self.layers: # zip with range iterates for min length of the two arrays
            x = layer(x, edge_index)
            x = F.relu(x)
            xs.append(x)
        return self.decoder(torch.stack(xs, dim=1))  
    