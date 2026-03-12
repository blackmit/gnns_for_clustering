# Adapted from https://github.com/hadarser/ProvablyPowerfulGraphNetworks_torch/

import torch
import torch.nn as nn
from torch.nn import BatchNorm1d, BatchNorm2d
import torch_geometric as pyg
from typing import Optional

from .ign import IGNLayer2to1

# Permutes from (batch, node, node, dim) to (batch, dim, node, node)
BATCH_DIM_NODE_NODE = (0, 3, 1, 2)
# Permutes from (batch, dim, node) to (batch, node, dim)
BATCH_NODE_DIM = (0, 2, 1)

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
    

class RPPGN(nn.Module):
    def __init__(
        self, 
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int,
        num_repeats: int,
        mlp_depth: int,
        use_batch_norm: bool,
        bn_momentum: float,
        use_test_batch_norm: bool
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.num_repeats = num_repeats
        self.encoder = nn.Linear(in_channels, hidden_channels-1)
        self.use_batch_norm = use_batch_norm
        self.use_test_batch_norm = use_test_batch_norm
        # First part - sequential mlp blocks
        layers = []
        for _ in range(num_layers):
            layers.append(RegularBlock(mlp_depth, hidden_channels, hidden_channels))
        self.layers = torch.nn.Sequential(*layers)
        
        if self.use_batch_norm:
            self.bn_layers = torch.nn.ModuleList()
            for _ in range(num_repeats):
                self.bn_layers.append(BatchNorm2d(num_features=hidden_channels, momentum=bn_momentum, affine=False))

        # Second part - 'suffix' added to network
        self.decoder = IGNLayer2to1(hidden_channels, out_channels)

    def forward(self, data: pyg.data.Data) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, getattr(data, "batch", None)
        x = self.encoder(x)
        x, real_nodes = pyg.utils.to_dense_batch(x, batch) # (n_tot x d) -> (b x n_max x d)
        x = torch.diag_embed(x.permute(BATCH_NODE_DIM)) # (b x n x d) -> (b x d x n x n)
        A = pyg.utils.to_dense_adj(edge_index, batch)[:,None,:,:] # (b x 1 x n x n)
        x = torch.cat([x, A], dim=1) # (b x (d+1) x n x n)
        if self.use_batch_norm:
            for _, bn in zip(range(self.num_repeats), self.bn_layers):
                x = self.layers(x)
                x = bn(x)
        else:
            for _ in range(self.num_repeats):
                x = self.layers(x)
        x = self.decoder(x).permute(BATCH_NODE_DIM) # (b x (d+1) x n x n) -> (b x od x n) -> (b x n x od)
        return x[real_nodes]
    
    def partial_forward(self, data: pyg.data.data) -> list[torch.Tensor]:
        x, edge_index, batch = data.x, data.edge_index, getattr(data, "batch", None)
        x = self.encoder(x)
        x, _ = pyg.utils.to_dense_batch(x, batch) # (n_tot x d) -> (b x n_max x d)
        x = torch.diag_embed(x.permute(BATCH_NODE_DIM)) # (b x n x d) -> (b x d x n x n)
        A = pyg.utils.to_dense_adj(edge_index, batch)[:,None,:,:] # (b x 1 x n x n)
        x = torch.cat([x, A], dim=1) # (b x (d+1) x n x n)
        xs = [x]
        if self.use_batch_norm:
            for _, bn in zip(range(self.num_repeats), self.bn_layers):
                x = self.layers(x)
                x = bn(x)
                xs.append(x)
        else:
            for _ in range(self.num_repeats):
                x = self.layers(x)
                xs.append(x)
        return xs

    def eval(self):
        for block in self.layers:
            block.eval()
        if self.use_test_batch_norm:
            for bn in self.bn_layers:
                bn.train()
        else: 
            for bn in self.bn_layers:
                bn.eval()


class AllLayerRPPGN(RPPGN):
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
        if self.use_batch_norm:
            for _, bn in zip(range(self.num_repeats), self.bn_layers):
                x = self.layers(x)
                x = bn(x)
                xs.append(self.decoder(x).permute(BATCH_NODE_DIM)[real_nodes_mask]) # (n_tot x d)
        else:
            for _ in range(self.num_repeats):
                x = self.layers(x)
                xs.append(self.decoder(x).permute(BATCH_NODE_DIM)[real_nodes_mask])
        return torch.stack(xs, dim=0) # l x (n_tot x d) -> (l x n_tot x d)