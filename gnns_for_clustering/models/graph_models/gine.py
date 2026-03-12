import torch
import torch.nn as nn 
import torch.nn.functional as F 
import torch_geometric as pyg 

class GINE(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        edge_channels: int,
        out_channels: int,
        num_layers: int,
        **kwargs
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.edge_channels = edge_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        
        layers = []
        batch_norms = []
        layers.append(
            pyg.nn.conv.GINEConv(
                self.mlp(in_channels, hidden_channels),
                edge_dim=edge_channels,
                ** kwargs
            )
        )
        batch_norms.append(pyg.nn.norm.BatchNorm(hidden_channels))
        for _ in range(num_layers-2):
            layers.append(
                pyg.nn.conv.GINEConv(
                    self.mlp(hidden_channels, hidden_channels),
                    edge_dim=edge_channels,
                    ** kwargs
                )   
            )
            batch_norms.append(pyg.nn.norm.BatchNorm(hidden_channels))
        layers.append(
            pyg.nn.conv.GINEConv(
                self.mlp(hidden_channels, out_channels),
                edge_dim=edge_channels,
                ** kwargs
            ) 
        )
        batch_norms.append(None)
        self.batch_norms = nn.ModuleList(batch_norms)
        self.layers = nn.ModuleList(layers)


    def mlp(self, in_channels: int, out_channels: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(in_channels, out_channels),
            pyg.nn.norm.BatchNorm(out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels)
        )
    
    def forward(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor
    ) -> torch.Tensor:
        for i, (layer, bn) in enumerate(zip(self.layers, self.batch_norms)):
            x = layer(x, edge_index, edge_attr)
            if i != len(self.layers)-1:
                x = bn(x)
                x = F.relu(x)
        return x