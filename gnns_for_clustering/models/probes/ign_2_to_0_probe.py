import numpy as np
import torch
import torch.nn as nn
import torch_geometric as pyg


BATCH_NODE_DIM = (0, 2, 1)

class IGNLayer2to0(nn.Module):
    ''' DeepSets Layers, i.e. an IGN layer mapping 1-tensors to 1-tensors

    Copied from Truong Son Hy: https://github.com/HyTruongSon/InvariantGraphNetworks-PyTorch 

    :param name: name of layer
    :param input_depth: D
    :param output_depth: S
    :param inputs: N x D x m tensor
    :return: output: N x S x m tensor
    '''

    def __init__(
        self, 
        input_depth : int, 
        output_depth : int, 
        normalization : str | None=None, 
        normalization_val : float=1.0
    ):
        super().__init__()

        self.input_depth = input_depth
        self.output_depth = output_depth
        self.normalization = normalization
        self.normalization_val = normalization_val
        self.basis_dimension = 2

        # initialization values for variables
        self.coeffs = torch.nn.Parameter(
            torch.randn(self.input_depth, self.output_depth, self.basis_dimension) * np.sqrt(2.0) / (self.input_depth + self.output_depth),
            requires_grad = True
        )
        self.bias = torch.nn.Parameter(torch.zeros(1, self.output_depth))

    def forward(
        self, 
        inputs : torch.Tensor
    ):
        dim = inputs.size(1)  # extract dimension
        ops_out = self.contractions_2_to_0(inputs, dim, normalization=self.normalization)
        output = torch.einsum('iot,bit->bo', self.coeffs, ops_out)  # N x S x m
        output = output + self.bias
        return output
    
    # ops_1_to_1
    def contractions_2_to_0(
        self, 
        inputs : torch.Tensor,
        dim : int,
        normalization : str = 'inf',
        normalization_val : float = 1.0
    ):
        sum_all = torch.sum(inputs, dim = (2,3))  # (b, d, n, n) -> (b, d)
        sum_diag = torch.sum(torch.diagonal(inputs, dim1=2, dim2=3), dim = 2)  # (b, d, n, n) -> (b, d)
        if normalization is not None:
            if normalization == 'inf':
                sum_all = sum_all / (dim*dim)
                sum_diag = sum_diag / dim
        return torch.stack([sum_all, sum_diag], dim=2) # (b, d) -> (b, d, 2)

    
class IGN2to0Probe(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_linear_layers: int
    ):
        super().__init__()
        self.ign_layer = IGNLayer2to0(in_channels, hidden_channels)
        linear_layers = []
        for _ in range(num_linear_layers-1):
            linear_layers.append(torch.nn.Linear(hidden_channels, hidden_channels))
            linear_layers.append(torch.nn.ReLU())
        linear_layers.append(torch.nn.Linear(hidden_channels, out_channels))
        self.linear_layers = torch.nn.Sequential(*linear_layers)
        
    def forward(self, x: torch.Tensor, data: pyg.data.Data) -> torch.Tensor:
        del data
        x = self.ign_layer(x)
        x = self.linear_layers(x)
        return x