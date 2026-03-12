import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric as pyg
from torch_geometric.data import Data
from torch_geometric.nn.conv import RGATConv
from yacs.config import CfgNode


class RelationalGAT(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_heads: int,
        num_layers: int,
        num_relations: int,
        normalization_config: CfgNode,
        **kwargs
    ):
        super(RelationalGAT, self).__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.normalization_config = normalization_config

        self.encoder = nn.Linear(in_channels, hidden_channels) 
        layers = [
            RGATConv(
                hidden_channels, 
                hidden_channels, 
                num_relations, 
                heads=num_heads,
                concat=False,
                attention_mode="additive-self-attention",
                **kwargs
            )
            for _ in range(num_layers)
        ] 
        self.layers = nn.ModuleList(layers)
        self.decoder = nn.Linear(hidden_channels, out_channels)
        self.normalization_layers = nn.ModuleList([
            self.get_normalization(normalization_config, hidden_channels)
            for _ in range(num_layers)
        ])
            

    def forward(
        self, 
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        batch: torch.Tensor | None=None
    ) -> torch.Tensor:
        x = self.encoder(x)
        for layer, norm in zip(self.layers, self.normalization_layers): 
            x = layer(x, edge_index, edge_type)
            if self.normalization_config.type.lower() == "instancenorm":
                x = norm(x, batch)
            else: 
                x = norm(x)
            x = F.relu(x)
        return self.decoder(x)
    
    def partial_forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        batch: torch.Tensor | None=None
    ) -> list[torch.Tensor]:
        x = self.encoder(x)
        xs = [x]
        for layer, norm in zip(self.layers, self.normalization_layers): 
            x = layer(x, edge_index, edge_type)
            if self.normalization_config.type.lower() == "instancenorm":
                x = norm(x, batch)
            else: 
                x = norm(x)
            x = F.relu(x)
            xs.append(x)
        return xs
    
    def partial_forward_pre_relu(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        batch: torch.Tensor | None=None
    ) -> list[torch.Tensor]:
        x = self.encoder(x)
        xs = [x]
        for layer, norm in zip(self.layers, self.normalization_layers): 
            x = layer(x, edge_index, edge_type)
            if self.normalization_config.type.lower() == "instancenorm":
                x = norm(x, batch)
            else: 
                x = norm(x)
            xs.append(x)
            x = F.relu(x)
        return xs
    
    def eval(self):
        for layer in self.layers:
            layer.eval()
        if getattr(self.normalization_config, "use_test_norm", False):
            for norm in self.normalization_layers:
                norm.train()
        else: 
            for norm in self.normalization_layers:
                norm.eval()

    def get_normalization(self, config: CfgNode, hidden_channels: int):
        match config.type.lower():
            case "batchnorm":
                return pyg.nn.norm.BatchNorm(hidden_channels)
            case "instancenorm":
                return pyg.nn.norm.InstanceNorm(hidden_channels)
            case _:
                return torch.nn.Identity()
    

class VirtualNodeRelationalGAT(RelationalGAT):
    def forward(self, data: pyg.data.Data) -> torch.Tensor:
        return super().forward(
            data.x, 
            data.vn_edge_index, 
            data.vn_edge_type   
        )
    
    def partial_forward(self, data: pyg.data.Data) -> torch.Tensor:
        return super().partial_forward(
            data.x, 
            data.vn_edge_index, 
            data.vn_edge_type
        )
    
    def partial_forward_pre_relu(self, data: pyg.data.Data) -> torch.Tensor:
        return super().partial_forward_pre_relu(
            data.x, 
            data.vn_edge_index, 
            data.vn_edge_type
        )
    
class CompleteRelationalGIN(RelationalGAT):
    def forward(self, data: pyg.data.Data) -> torch.Tensor:
        return super().forward(
            data.x, 
            data.complete_edge_index, 
            data.complete_edge_type
        )
    
    def partial_forward(self, data: pyg.data.Data) -> torch.Tensor:
        return super().partial_forward(
            data.x, 
            data.complete_edge_index, 
            data.complete_edge_type
        )
