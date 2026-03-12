import numpy as np
import torch
import torch.nn as nn
import torch_geometric as pyg

BATCH_NODE_DIM = (0, 2, 1)

class IGNLayer2to1(nn.Module):
    ''' IGN layer mapping 2-tensor to 2-tensors

    Copied from Truong Son Hy: https://github.com/HyTruongSon/InvariantGraphNetworks-PyTorch 

    :param name: name of layer
    :param input_depth: D
    :param output_depth: S
    :param inputs: N x D x m x m tensor
    :return: output: N x S x m tensor
    '''
    def __init__(
        self, 
        input_depth : int, 
        output_depth : int, 
        normalization : str='inf', 
        normalization_val : float=1.0
    ):
        super().__init__()

        self.input_depth = input_depth
        self.output_depth = output_depth
        self.normalization = normalization
        self.normalization_val = normalization_val

        self.basis_dimension = 5

        # initialization values for variables
        self.coeffs = torch.nn.Parameter(torch.randn(self.input_depth, self.output_depth, self.basis_dimension) * np.sqrt(2.0) / (self.input_depth + self.output_depth), requires_grad = True)

        # bias
        self.bias = torch.nn.Parameter(torch.zeros(1, self.output_depth, 1))

        # params
        # self.params = torch.nn.ParameterList([self.coeffs, self.bias])

    def contractions_2_to_1(
        self,
        inputs : torch.Tensor, # N x D x m x m
        dim : int, 
        normalization : str='inf', 
        normalization_val : float=1.0
    ) -> list[torch.Tensor]:  
        """ Helper function for the forward pass """
        diag_part = torch.diagonal(inputs, dim1 = 2, dim2 = 3)  # N x D x m

        sum_diag_part = torch.sum(diag_part, dim = 2).unsqueeze(dim = 2)  # N x D x 1
        sum_of_rows = torch.sum(inputs, dim = 3)  # N x D x m
        sum_of_cols = torch.sum(inputs, dim = 2)  # N x D x m
        sum_all = torch.sum(inputs, dim = (2, 3))  # N x D

        # op1 - (123) - extract diag
        op1 = diag_part  # N x D x m

        # op2 - (123) + (12)(3) - tile sum of diag part
        op2 = torch.cat([sum_diag_part for d in range(dim)], dim = 2)  # N x D x m

        # op3 - (123) + (13)(2) - place sum of row i in element i
        op3 = sum_of_rows  # N x D x m

        # op4 - (123) + (23)(1) - place sum of col i in element i
        op4 = sum_of_cols  # N x D x m

        # op5 - (1)(2)(3) + (123) + (12)(3) + (13)(2) + (23)(1) - tile sum of all entries
        op5 = torch.cat([sum_all.unsqueeze(dim = 2) for d in range(dim)], dim = 2)  # N x D x m

        if normalization is not None:
            if normalization == 'inf':
                op2 = op2 / dim
                op3 = op3 / dim
                op4 = op4 / dim
                op5 = op5 / (dim ** 2)

        return [op1, op2, op3, op4, op5]

    def forward(self, inputs : torch.Tensor) -> torch.Tensor:
        m = inputs.size(3)  # extract dimension

        ops_out = self.contractions_2_to_1(inputs, m, normalization = self.normalization)
        ops_out = torch.stack(ops_out, dim = 2)  # N x D x B x m

        output = torch.einsum('dsb,ndbi->nsi', self.coeffs, ops_out)  # N x S x m

        # bias
        output = output + self.bias

        return output
    
class IGNProbe(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_linear_layers: int
    ):
        super().__init__()
        self.ign_layer = IGNLayer2to1(in_channels, hidden_channels)
        linear_layers = []
        for _ in range(num_linear_layers-1):
            linear_layers.append(torch.nn.Linear(hidden_channels, hidden_channels))
            linear_layers.append(torch.nn.ReLU())
        linear_layers.append(torch.nn.Linear(hidden_channels, out_channels))
        self.linear_layers = torch.nn.Sequential(*linear_layers)
        
    def forward(self, x: torch.Tensor, data: pyg.data.Data) -> torch.Tensor:
        _, real_nodes = pyg.utils.to_dense_batch(data.x, data.batch)
        x = self.ign_layer(x)
        x = x.permute(BATCH_NODE_DIM)[real_nodes]
        x = self.linear_layers(x)
        return x