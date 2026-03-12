import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric as pyg
from torch_geometric.data import Data
from torch_geometric.nn.conv import GINConv
from yacs.config import CfgNode

BATCH_DIM_NODE = BATCH_NODE_DIM = (0, 2, 1)

def MLP(in_channels: int, out_channels: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(in_channels, out_channels),
            pyg.nn.norm.BatchNorm(out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels)
        )

class GIN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int,
        normalization_config: CfgNode,
        use_residual: bool=False,
        **kwargs
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.use_residual = use_residual
        self.normalization_config = normalization_config
        
        self.encoder = torch.nn.Linear(in_channels, hidden_channels)
        self.layers = torch.nn.ModuleList([
            pyg.nn.conv.GINConv(MLP(hidden_channels, hidden_channels))
            for _ in range(num_layers)
        ])
        self.decoder = torch.nn.Linear(hidden_channels, out_channels)
        self.normalization_layers = nn.ModuleList()    
        for _ in range(num_layers):
            self.normalization_layers.append(self.get_normalization(normalization_config, hidden_channels))

    def forward(
        self, 
        data: pyg.data.Data
    ) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, getattr(data, "batch", None)
        x = self.encoder(x)
        for layer, norm in zip(self.layers, self.normalization_layers): 
            if self.use_residual:
                residual = x
            x = layer(x, edge_index)
            if self.normalization_config.type.lower() == "instancenorm":
                x = norm(x, batch)
            else: 
                x = norm(x)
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
        for layer, norm in zip(self.layers, self.normalization_layers): 
            if self.use_residual:
                residual = x
            x = layer(x, edge_index)
            if self.normalization_config.type.lower() == "instancenorm":
                x = norm(x, batch)
            else: 
                x = norm(x)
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
            xs.append(x)
        return self.decoder(torch.stack(xs, dim=1))  
    
    def partial_forward_pre_relu(
        self,
        data: pyg.data.Data
    ) -> list[torch.Tensor]:
        x, edge_index, batch = data.x, data.edge_index, getattr(data, "batch", None)
        x = self.encoder(x)
        xs = [x]
        for layer, norm in zip(self.layers, self.normalization_layers):
            if self.use_residual:
                residual = x 
            x = layer(x, edge_index)
            if self.normalization_config.type.lower() == "instancenorm":
                x = norm(x, batch)
            else: 
                x = norm(x)
            xs.append(x)
            x = F.relu(x)
            if self.use_residual:
                x = x + residual
        return xs

    def partial_forward_with_activations(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> list[torch.Tensor]:
        x = self.encoder(x)
        xs = [x]
        for layer, norm in zip(self.layers, self.normalization_layers): 
            if self.use_residual:
                residual = x 
            x = layer(x, edge_index, edge_type)
            if self.normalization_config.type.lower() == "instancenorm":
                x = norm(x, batch)
            else: 
                x = norm(x)
            xs.append(x)
            x = F.relu(x)
            if self.use_residual:
                x = x + residual
            xs.append(x)
        return xs

    def get_normalization(self, config: CfgNode, hidden_channels: int):
        match config.type.lower():
            case "batchnorm":
                return pyg.nn.norm.BatchNorm(hidden_channels)
            case "instancenorm":
                return pyg.nn.norm.InstanceNorm(hidden_channels)
            case _:
                return torch.nn.Identity()
    
    def eval(self):
        for layer in self.layers:
            layer.eval()
        if getattr(self.normalization_config, "use_test_norm", False):
            for norm in self.normalization_layers:
                norm.train()
        else: 
            for norm in self.normalization_layers:
                norm.eval()
