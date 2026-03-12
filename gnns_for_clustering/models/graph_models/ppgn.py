# Adapted from https://github.com/hadarser/ProvablyPowerfulGraphNetworks_torch/

import torch
import torch.nn as nn
from torch.nn import BatchNorm2d, InstanceNorm2d, LayerNorm
import torch_geometric as pyg
from typing import Optional, Type

from yacs.config import CfgNode

from .ign import IGNLayer2to1

# Permutes from (batch, node, node, dim) to (batch, dim, node, node)
BATCH_DIM_NODE_NODE = (0, 3, 1, 2)
# Permutes from (batch, dim, node) to (batch, node, dim)
BATCH_NODE_DIM = (0, 2, 1)

class GraphLayerNorm(torch.nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.ln = LayerNorm(dims)

    def create_batch_mask(self, batch: torch.Tensor) -> torch.Tensor:
        """ Given a batch mask `batch` \in \Z^{n_tot} 
        where batch[i] = batch of node i,
        return a tensor mask \in {0,1}^{b x n_max x n_max} where 
        mask[b, i, j] indicates whether there is an ith and jth node in graph b
        """
        num_nodes_per_batch = torch.bincount(batch)
        mask = torch.zeros(len(num_nodes_per_batch), torch.max(num_nodes_per_batch), torch.max(num_nodes_per_batch))
        for graph, num_nodes in enumerate(num_nodes_per_batch):
            mask[graph,:num_nodes,:num_nodes] = 1
        return mask.bool()
    
    def get_complete_graph_edge_index(self, batch: torch.Tensor) -> torch.Tensor:
        """ Return the edge index of the complete graph on `n` nodes"""
        num_nodes_per_batch = torch.bincount(batch)
        edge_index =  torch.cat([
            torch.stack(
                torch.meshgrid(
                    torch.arange(n),

                    torch.arange(n)
                )
            ).flatten(1).to(batch.device) + offset
            for n, offset in zip(num_nodes_per_batch, [0] + list(torch.cumsum(num_nodes_per_batch, dim=0)))
        ], dim=1)
        return edge_index
        
    def from_dense_adj(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """ Given a tensor of shape b x n_max x n_max (x dim), return a tensor of size n_tot (x dim) """
        x_flattened = x.flatten(end_dim=2)
        mask = self.create_batch_mask(batch)
        mask_flattened = mask.flatten()
        if x.dim() == 3:
            return x_flattened[mask_flattened]
        else: 
            return x_flattened[mask_flattened,:]

    def forward(self, x: torch.Tensor, batch: torch.Tensor):
        x = x.permute(0, 2, 3, 1)
        x = self.from_dense_adj(x, batch)
        x = self.ln(x)
        complete_graph_edge_index = self.get_complete_graph_edge_index(batch)
        x = pyg.utils.to_dense_adj(complete_graph_edge_index, batch, x)
        return x.permute(0, 3, 1, 2)

class GraphSizeNormalization(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        num_nodes_per_batch = torch.bincount(batch).float()
        return x * num_nodes_per_batch.pow(-0.5)[:,None,None,None]

class DiagonalDecoder(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.linear = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.diagonal(dim1=-1, dim2=-2)
        x = self.linear(x)
        return x

def get_decoder(decoder_type: str) -> Type[nn.Module]:
    if decoder_type.lower() == "ign":
        return IGNLayer2to1
    elif decoder_type.lower() == "diagonal":
        return DiagonalDecoder
    else:
        raise ValueError(f"No decoder type {decoder_type}")

class RegularBlock(nn.Module):
    """
    Main component of the PPGN discriminator
    Takes input through 2 parallel MLP networks, multiplies the results together, and passes through a skip-connection.
    In paper a third MLP network is mentioned, but this is set to the identity matrix and therefore isn't present
    in the implementation.
    At the skip-connection, reduce the dimension back to out_depth
    :param mlp_depth: how many MLPs to chain together
    :param in_features: dimension of input (batch_size x in_features x num_nodes x num_nodes)
    :param out_features: dimension of output (batch_size x out_features x num_nodes x num_nodes)
    """

    def __init__(self, mlp_depth: int, in_features: int, out_features: int):
        super().__init__()

        self.mlp1 = MLPBlock(in_features, out_features, mlp_depth)
        self.mlp2 = MLPBlock(in_features, out_features, mlp_depth)
        self.skip = SkipConnection(in_features + out_features, out_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        mlp1 = self.mlp1(inputs)
        mlp2 = self.mlp2(inputs)

        mult = torch.matmul(mlp1, mlp2)

        out = self.skip(in1=inputs, in2=mult)
        return out


class MLPBlock(nn.Module):
    """
    Sequential MLP layers with activation function after each (1x1 conv layers).
    """

    def __init__(self, in_features: int, out_features: int, depth_of_mlp: int, activation_fn: any = nn.functional.relu):
        super().__init__()
        self.activation = activation_fn
        self.convs = nn.ModuleList()
        for _ in range(depth_of_mlp):
            self.convs.append(nn.Conv2d(in_features, out_features, kernel_size=1, padding=0, bias=True))
            _init_weights(self.convs[-1])
            in_features = out_features

    def forward(self, inputs: torch.Tensor) -> torch.Tensor: 
        out = inputs
        for conv_layer in self.convs:
            out = self.activation(conv_layer(out))

        return out


class SkipConnection(nn.Module):
    """
    Connects the two given inputs with concatenation and then passes through a convolution
    :param in_features: d1+d2
    :param out_features: output num of features
    :return: Tensor of shape (batch_size x out_features x num_nodes x num_nodes)
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.conv = nn.Conv2d(in_features, out_features, kernel_size=1, padding=0, bias=True)
        _init_weights(self.conv)

    def forward(self, in1: torch.Tensor, in2: torch.Tensor) -> torch.Tensor:
        out = torch.cat((in1, in2), dim=1)
        out = self.conv(out)
        return out


class FullyConnected(nn.Module):
    """
    Fully connected layers, used in the 'suffix' of the PPGN discriminator
    """
    def __init__(self, in_features: int, out_features: int, activation_fn: any = nn.functional.relu):
        super().__init__()

        self.fc = nn.Linear(in_features, out_features)
        _init_weights(self.fc)

        self.activation = activation_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.fc(x)
        if self.activation is not None:
            out = self.activation(out)

        return out


def diag_offdiag_maxpool(x: torch.Tensor) -> torch.Tensor:
    # TODO: update for node-wise functions
    """
    Used in the network 'suffix' - an invariant max pooling function described in a previous work on k-order GNNs (Maron19)
    """
    N = x.shape[-1]

    max_diag = torch.max(torch.diagonal(x, dim1=-2, dim2=-1), dim=2)[0]  # BxS

    # with torch.no_grad():
    max_val = torch.max(max_diag)
    min_val = torch.max(-1 * x)
    val = torch.abs(torch.add(max_val, min_val))

    min_mat = torch.mul(val, torch.eye(N, device=x.device)).view(1, 1, N, N)

    max_offdiag = torch.max(torch.max(x - min_mat, dim=3)[0], dim=2)[0]  # BxS

    return torch.cat((max_diag, max_offdiag), dim=1)  # output Bx2S


def _init_weights(layer: torch.nn.Module) -> None:
    nn.init.xavier_uniform_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    

class PPGN(nn.Module):
    def __init__(
        self, 
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int,
        mlp_depth: int, 
        decoder_type: str,
        normalization_config: CfgNode
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.encoder = nn.Linear(in_channels, hidden_channels-1)
        self.normalization_config = normalization_config
        # First part - sequential mlp blocks
        self.reg_blocks = nn.ModuleList()
        for _ in range(num_layers):
            mlp_block = RegularBlock(
                mlp_depth, hidden_channels, hidden_channels
            )
            self.reg_blocks.append(mlp_block)
        self.decoder = get_decoder(decoder_type)(hidden_channels, out_channels)
        # Second part - 'suffix' added to network
        # self.fc_layers = nn.ModuleList()
        # self.fc_layers.append(FullyConnected(hidden_channels, 2*hidden_channels))
        # self.fc_layers.append(FullyConnected(2*hidden_channels, out_channels, activation_fn=None))

        # batch normalization
        self.normalization_layers = nn.ModuleList()    
        for _ in range(num_layers):
            self.normalization_layers.append(self.get_normalization(normalization_config, hidden_channels))

    def forward(self, data: pyg.data.Data) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, getattr(data, "batch", None)
        x = self.encoder(x)
        x, real_nodes = pyg.utils.to_dense_batch(x, batch) # (n_tot x d) -> (b x n_max x d)
        x = torch.diag_embed(x.permute(BATCH_NODE_DIM)) # (b x n x d) -> (b x d x n x n)
        A = pyg.utils.to_dense_adj(edge_index, batch)[:,None,:,:] # (b x 1 x n x n)
        x = torch.cat([x, A], dim=1) # (b x (d+1) x n x n)
        for block, norm in zip(self.reg_blocks, self.normalization_layers):
            x = block(x)
            if self.normalization_config.type == "LayerNorm":
                x = norm(x, batch)
            else: 
                x = norm(x)
        x = self.decoder(x).permute(BATCH_NODE_DIM) # (b x (d+1) x n x n) -> (b x od x n) -> (b x n x od)
        # for fc in self.fc_layers:
        #     x = fc(x)
        return x[real_nodes]
    
    def partial_forward(
        self, 
        data: pyg.data.Data,
    ) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, getattr(data, "batch", None)
        x = self.encoder(x)
        x, _ = pyg.utils.to_dense_batch(x, batch) # (n_tot x d) -> (b x n_max x d)
        x = torch.diag_embed(x.permute(BATCH_NODE_DIM)) # (b x n x d) -> (b x d x n x n)
        A = pyg.utils.to_dense_adj(edge_index, batch)[:,None,:,:] # (b x 1 x n x n)
        x = torch.cat([x, A], dim=1) # (b x (d+1) x n x n)
        xs = [x]
        for block, norm in zip(self.reg_blocks, self.normalization_layers):
            x = block(x)
            if self.normalization_config.type == "LayerNorm":
                x = norm(x, batch)
            else: 
                x = norm(x)
            xs.append(x)
        return xs
        # for fc in self.fc_layers:
        #     x = fc(x)
        # x = torch.diagonal(x, dim1=-1, dim2=-2).permute(BATCH_NODE_DIM)
        # return x[real_nodes]
        
    
    def eval(self):
        for block in self.reg_blocks:
            block.eval()
        if getattr(self.normalization_config, "use_test_norm", False):
            for bn in self.normalization_layers:
                bn.train()
        else: 
            for bn in self.normalization_layers:
                bn.eval()

    def get_normalization(self, config: CfgNode, hidden_channels: int):
        match config.type.lower():
            case "layernorm":
                return GraphLayerNorm(hidden_channels) 
            case "batchnorm":
                return BatchNorm2d(
                    num_features=hidden_channels, 
                    momentum=config.momentum, 
                    affine=False
                )
            case "instancenorm":
                return InstanceNorm2d(hidden_channels)
            case _:
                return torch.nn.Identity()


class AllLayerPPGN(PPGN):
    def all_layer_forward(
        self,
        data: pyg.data.Data
    ) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, getattr(data, "batch", None)
        x = self.encoder(x)
        x, real_nodes_mask = pyg.utils.to_dense_batch(x, batch) # (n_tot x d) -> (b x n_max x d)
        x = torch.diag_embed(x.permute(BATCH_NODE_DIM)) # (b x n x d) -> (b x d x n x n)
        A = pyg.utils.to_dense_adj(edge_index, batch)[:,None,:,:] # (b x 1 x n x n)
        x = torch.cat([x, A], dim=1) # (b x (d+1) x n x n)
        xs = []
        for block, norm in zip(self.reg_blocks, self.normalization_layers):
            x = block(x)
            if self.normalization_config.type == "LayerNorm":
                x = norm(x, batch)
            else: 
                x = norm(x)
            xs.append(self.decoder(x).permute(BATCH_NODE_DIM)[real_nodes_mask])
        return torch.stack(xs, dim=0) # l x (n_tot x d) -> (l x n_tot x d)
    
def get_default_ppgn_normalization_config() -> CfgNode:
    config = CfgNode()
    config.type = "None"
    config.use_test_norm = False
    return config
