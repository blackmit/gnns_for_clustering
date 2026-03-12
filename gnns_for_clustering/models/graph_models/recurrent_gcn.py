import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric as pyg
from torch_geometric.nn.conv import GCNConv

class RecurrentGCN(nn.Module):
    """ Recurrent Graph Convolutional Network """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int,
        num_repeats: int,
        **kwargs
    ):
        super(RecurrentGCN, self).__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.num_repeats = num_repeats

        self.encoder = torch.nn.Linear(in_channels, hidden_channels)
        self.hidden_layers = torch.nn.ModuleList([
            GCNConv(hidden_channels, hidden_channels, **kwargs)
            for _ in range(num_layers)
        ])
        self.decoder = torch.nn.Linear(hidden_channels, out_channels)

    def forward(
        self, 
        data: pyg.data.Data
    ) -> torch.Tensor:
        x, edge_index = data.x, data.edge_index
        x = self.encoder(x)
        for _ in range(self.num_repeats): 
            for layer in self.hidden_layers:
                x = F.relu(layer(x, edge_index))
        x = self.decoder(x)
        return x
        

    def partial_forward(
        self,
        data: pyg.data.Data
    ) -> torch.Tensor:
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.encoder(x))
        xs = [x]
        for _ in range(self.num_repeats):
            for layer in self.hidden_layers:
                x = F.relu(layer(x, edge_index))
            xs.append(x)
        return xs
