import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric as pyg
from torch_geometric.data import Data
from torch_geometric.nn.conv import GINConv
from yacs.config import CfgNode

class MLP(torch.nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        use_batch_norm: bool=False,
        batch_norm_momentum: float=0.1
    ):
        super(MLP, self).__init__()
        layers = []
        layers.append(nn.Linear(in_features, out_features))
        if use_batch_norm:
            layers.append(nn.BatchNorm1d(out_features, momentum=batch_norm_momentum))
        layers.append(nn.ReLU())
        layers.append(nn.Linear(out_features, out_features))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

class RGINConv(torch.nn.Module):
    def __init__(
        self, 
        in_features: int,
        out_features: int,
        num_relations: int,
        use_batch_norm: bool=False,
        batch_norm_momentum: float=0.1
    ):
        super(RGINConv, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_relations = num_relations
        self.self_loop_conv = torch.nn.Linear(in_features, out_features)
        self.convs = torch.nn.ModuleList([
            GINConv(MLP(in_features, out_features, use_batch_norm, batch_norm_momentum))
            for _ in range(self.num_relations)
        ])

    def forward(self, x, edge_index, edge_type):
        x_new = self.self_loop_conv(x)
        for i, conv in enumerate(self.convs):
            rel_edge_index = edge_index[:, edge_type==i]
            x_new += conv(x, rel_edge_index)
        return x_new

class RelationalGIN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int,
        num_relations: int,
        normalization_config: CfgNode,
        **kwargs
    ):
        super(RelationalGIN, self).__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.num_relations = num_relations
        self.normalization_config = normalization_config

        self.encoder = nn.Linear(in_channels, hidden_channels) 
        layers = [
            RGINConv(
                hidden_channels, 
                hidden_channels, 
                num_relations, 
                use_batch_norm=False, 
                batch_norm_momentum=0.0,
                **kwargs
            )
            for _ in range(num_layers)
        ] 
        self.layers = nn.ModuleList(layers)
        self.decoder = nn.Linear(hidden_channels, out_channels)
        self.normalization_layers = nn.ModuleList()    
        for _ in range(num_layers):
            self.normalization_layers.append(self.get_normalization(normalization_config, hidden_channels))
            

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
    
    def partial_forward_with_activations(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor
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
    

class VirtualNodeRelationalGIN(RelationalGIN):
    def forward(self, data: pyg.data.Data) -> torch.Tensor:
        return super().forward(
            data.x, 
            data.vn_edge_index, 
            data.vn_edge_type, 
            getattr(data, "batch", None)
        )
    
    def partial_forward(self, data: pyg.data.Data) -> torch.Tensor:
        return super().partial_forward(
            data.x, 
            data.vn_edge_index, 
            data.vn_edge_type, 
            getattr(data, "batch", None)
        )
    
    def partial_forward_pre_relu(self, data: pyg.data.Data) -> torch.Tensor:
        return super().partial_forward_pre_relu(
            data.x, 
            data.vn_edge_index, 
            data.vn_edge_type, 
            getattr(data, "batch", None)
        )
    
    def partial_forward_with_activations(self, data: pyg.data.Data) -> list[torch.Tensor]:
        return super().partial_forward_with_activations(data.x, data.vn_edge_index, data.vn_edge_type)
    
class CompleteRelationalGIN(RelationalGIN):
    def forward(self, data: pyg.data.Data) -> torch.Tensor:
        return super().forward(
            data.x, 
            data.complete_edge_index, 
            data.complete_edge_type, 
            getattr(data, "batch", None)
        )
    
    def partial_forward(self, data: pyg.data.Data) -> torch.Tensor:
        return super().partial_forward(
            data.x, 
            data.complete_edge_index, 
            data.complete_edge_type,
            getattr(data, "batch", None)
        )
