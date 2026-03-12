"""
    Some code copied from Truong Son Hy: https://github.com/HyTruongSon/InvariantGraphNetworks-PyTorch 
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class DeepSetsLayer(nn.Module):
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
        normalization : str = 'inf', 
        normalization_val : str = 1.0
    ):
        super().__init__()

        self.input_depth = input_depth
        self.output_depth = output_depth
        self.normalization = normalization
        self.normalization_val = normalization_val

        self.basis_dimension = 2

        # initialization values for variables
        self.coeffs = torch.nn.Parameter(torch.randn(self.input_depth, self.output_depth, self.basis_dimension) * np.sqrt(2.0) / (self.input_depth + self.output_depth), requires_grad = True)

        # bias
        self.bias = torch.nn.Parameter(torch.zeros(1, self.output_depth, 1))

        # params
        # self.params = torch.nn.ParameterList([self.coeffs, self.bias])

    def forward(
        self, 
        inputs : torch.Tensor
    ):
        m = inputs.size(2)  # extract dimension

        ops_out = self.contractions_1_to_1(inputs, m, normalization = self.normalization)
        ops_out = torch.stack(ops_out, dim = 2)  # N x D x B x m

        output = torch.einsum('dsb,ndbi->nsi', self.coeffs, ops_out)  # N x S x m

        # bias
        output = output + self.bias

        return output
    
    # ops_1_to_1
    def contractions_1_to_1(
        self, 
        inputs : torch.Tensor,
        dim : int,
        normalization : str = 'inf',
        normalization_val : float = 1.0
    ):
        sum_all = torch.sum(inputs, dim = 2).unsqueeze(dim = 2)  # N x D x 1

        # op1 - (12) - identity
        op1 = inputs  # N x D x m

        # op2 - (1)(2) - tile sum of all
        op2 = torch.cat([sum_all for d in range(dim)], dim = 2)  # N x D x m

        if normalization is not None:
            if normalization == 'inf':
                op2 = op2 / dim

        return [op1, op2]