"""
    Copied from Truong Son Hy: https://github.com/HyTruongSon/InvariantGraphNetworks-PyTorch 
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Permutes from (batch, node, node, dim) to (batch, dim, node, node)
BATCH_DIM_NODE_NODE = (0, 3, 1, 2)
# Permutes from (batch, dim, node) to (batch, node, dim)
BATCH_NODE_DIM = (0, 2, 1)

class IGNLayer2to2(nn.Module):
    ''' IGN layer mapping 2-tensor to 2-tensors

    Copied from Truong Son Hy: https://github.com/HyTruongSon/InvariantGraphNetworks-PyTorch 

    :param name: name of layer
    :param input_depth: D
    :param output_depth: S
    :param inputs: N x D x m x m tensor
    :return: output: N x S x m x m tensor
    '''
    def __init__(
        self, 
        input_depth: int, 
        output_depth: int, 
        normalization: str='inf', 
        normalization_val: float=1.0
    ):
        super().__init__()

        self.input_depth = input_depth
        self.output_depth = output_depth
        self.normalization = normalization
        self.normalization_val = normalization_val

        self.basis_dimension = 15

        # initialization values for variables
        self.coeffs = torch.nn.Parameter(torch.randn(self.input_depth, self.output_depth, self.basis_dimension) * np.sqrt(2.0) / (self.input_depth + self.output_depth), requires_grad = True)

        # bias
        self.diag_bias = torch.nn.Parameter(torch.zeros(1, self.output_depth, 1, 1))
        self.all_bias = torch.nn.Parameter(torch.zeros(1, self.output_depth, 1, 1))

        # params
        # self.params = torch.nn.ParameterList([self.coeffs, self.diag_bias, self.all_bias])

    def contractions_2_to_2(
        self,
        inputs: torch.Tensor, # N x D x m x m
        dim: int, 
        normalization: str='inf', 
        normalization_val: float=1.0
    ) -> list[torch.Tensor]:  
        """ Helper function for forward pass """
        diag_part = torch.diagonal(inputs, dim1 = 2, dim2 = 3)   # N x D x m
        sum_diag_part = torch.sum(diag_part, dim = 2).unsqueeze(dim = 2)  # N x D x 1
        sum_of_rows = torch.sum(inputs, dim = 3)  # N x D x m
        sum_of_cols = torch.sum(inputs, dim = 2)  # N x D x m
        sum_all = torch.sum(sum_of_rows, dim = 2)  # N x D

        # op1 - (1234) - extract diag
        op1 = torch.diag_embed(diag_part)  # N x D x m x m

        # op2 - (1234) + (12)(34) - place sum of diag on diag
        op2 = torch.diag_embed(torch.cat([sum_diag_part for d in range(dim)], dim = 2))  # N x D x m x m

        # op3 - (1234) + (123)(4) - place sum of row i on diag ii
        op3 = torch.diag_embed(sum_of_rows)  # N x D x m x m

        # op4 - (1234) + (124)(3) - place sum of col i on diag ii
        op4 = torch.diag_embed(sum_of_cols)  # N x D x m x m

        # op5 - (1234) + (124)(3) + (123)(4) + (12)(34) + (12)(3)(4) - place sum of all entries on diag
        op5 = torch.diag_embed(torch.cat([sum_all.unsqueeze(dim = 2) for d in range(dim)], dim = 2))  # N x D x m x m

        # op6 - (14)(23) + (13)(24) + (24)(1)(3) + (124)(3) + (1234) - place sum of col i on row i
        op6 = torch.cat([sum_of_cols.unsqueeze(dim = 3) for d in range(dim)], dim = 3)  # N x D x m x m

        # op7 - (14)(23) + (23)(1)(4) + (234)(1) + (123)(4) + (1234) - place sum of row i on row i
        op7 = torch.cat([sum_of_rows.unsqueeze(dim = 3) for d in range(dim)], dim = 3)  # N x D x m x m

        # op8 - (14)(2)(3) + (134)(2) + (14)(23) + (124)(3) + (1234) - place sum of col i on col i
        op8 = torch.cat([sum_of_cols.unsqueeze(dim = 2) for d in range(dim)], dim = 2)  # N x D x m x m

        # op9 - (13)(24) + (13)(2)(4) + (134)(2) + (123)(4) + (1234) - place sum of row i on col i
        op9 = torch.cat([sum_of_rows.unsqueeze(dim = 2) for d in range(dim)], dim = 2)  # N x D x m x m

        # op10 - (1234) + (14)(23) - identity
        op10 = inputs  # N x D x m x m

        # op11 - (1234) + (13)(24) - transpose
        op11 = inputs.transpose(3, 2)  # N x D x m x m

        # op12 - (1234) + (234)(1) - place ii element in row i
        op12 = torch.cat([diag_part.unsqueeze(dim = 3) for d in range(dim)], dim = 3)  # N x D x m x m

        # op13 - (1234) + (134)(2) - place ii element in col i
        op13 = torch.cat([diag_part.unsqueeze(dim = 2) for d in range(dim)], dim = 2)  # N x D x m x m

        # op14 - (34)(1)(2) + (234)(1) + (134)(2) + (1234) + (12)(34) - place sum of diag in all entries
        op14 = torch.cat([sum_diag_part for d in range(dim)], dim = 2)
        op14 = torch.cat([op14.unsqueeze(dim = 3) for d in range(dim)], dim = 3) # N x D x m x m

        # op15 - sum of all ops - place sum of all entries in all entries
        op15 = torch.cat([sum_all.unsqueeze(dim = 2) for d in range(dim)], dim = 2)
        op15 = torch.cat([op15.unsqueeze(dim = 3) for d in range(dim)], dim = 3) # N x D x m x m
        
        if normalization is not None:
            if normalization == 'inf':
                op2 = op2 / dim
                op3 = op3 / dim
                op4 = op4 / dim
                op5 = op5 / (dim ** 2)
                op6 = op6 / dim
                op7 = op7 / dim
                op8 = op8 / dim
                op9 = op9 / dim
                op14 = op14 / dim
                op15 = op15 / (dim ** 2)

        return [op1, op2, op3, op4, op5, op6, op7, op8, op9, op10, op11, op12, op13, op14, op15]

    def forward(self, inputs):
        m = inputs.size(3)  # extract dimension

        ops_out = self.contractions_2_to_2(inputs, m, normalization = self.normalization)
        ops_out = torch.stack(ops_out, dim = 2)

        output = torch.einsum('dsb,ndbij->nsij', self.coeffs, ops_out)  # N x S x m x m

        # bias
        mat_diag_bias = torch.eye(inputs.size(3)).unsqueeze(dim = 0).unsqueeze(dim = 0).to(device = self.diag_bias.device) * self.diag_bias
        output = output + self.all_bias.float() + mat_diag_bias.float()

        return output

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
        input_depth: int, 
        output_depth: int, 
        normalization: str='inf', 
        normalization_val: float=1.0
    ):
        super().__init__()

        self.input_depth = input_depth
        self.output_depth = output_depth
        self.normalization = normalization
        self.normalization_val = normalization_val

        self.basis_dimension = 5

        # initialization values for variables
        self.coeffs = torch.nn.Parameter(
            torch.randn(
                self.input_depth, 
                self.output_depth, 
                self.basis_dimension
            ) * np.sqrt(2.0) / (self.input_depth + self.output_depth), 
            requires_grad = True
        )

        # bias
        self.bias = torch.nn.Parameter(torch.zeros(1, self.output_depth, 1))

        # params
        # self.params = torch.nn.ParameterList([self.coeffs, self.bias])

    def contractions_2_to_1(
        self,
        inputs: torch.Tensor, # N x D x m x m
        dim: int, 
        normalization: str='inf', 
        normalization_val: float=1.0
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

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        m = inputs.size(3)  # extract dimension

        ops_out = self.contractions_2_to_1(inputs, m, normalization = self.normalization)
        ops_out = torch.stack(ops_out, dim = 2)  # N x D x B x m

        output = torch.einsum('dsb,ndbi->nsi', self.coeffs, ops_out)  # N x S x m

        # bias
        output = output + self.bias

        return output
    
class IGNLayer1to2(nn.Module):
    '''
    :param name: name of layer
    :param input_depth: D
    :param output_depth: S
    :param inputs: N x D x m tensor
    :return: output: N x S x m x m tensor
    '''
    def __init__(
        self, 
        input_depth: int, 
        output_depth: int, 
        normalization: str='inf', 
        normalization_val: float=1.0
    ):
        super().__init__()

        self.input_depth = input_depth
        self.output_depth = output_depth
        self.normalization = normalization
        self.normalization_val = normalization_val

        self.basis_dimension = 5

        # initialization values for variables
        self.coeffs = torch.nn.Parameter(
            torch.randn(
                self.input_depth, 
                self.output_depth, 
                self.basis_dimension
            ) * np.sqrt(2.0) / (self.input_depth + self.output_depth), 
            requires_grad = True
        )

        # bias
        self.bias = torch.nn.Parameter(torch.zeros(1, self.output_depth, 1, 1))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        m = inputs.size(2)  # extract dimension

        ops_out = self.contractions_1_to_2(inputs, m, normalization = self.normalization)
        ops_out = torch.stack(ops_out, dim = 2)  # N x D x B x m x m

        output = torch.einsum('dsb,ndbij->nsij', self.coeffs, ops_out)  # N x S x m x m

        # bias
        output = output + self.bias

        return output

    def contractions_1_to_2(
        self,
        inputs: torch.Tensor, 
        dim: int, 
        normalization: str='inf', 
        normalization_val: float=1.0
    ) -> list[torch.Tensor]:  
        # N x D x m x m
        sum_all = torch.sum(inputs, dim = 2).unsqueeze(dim = 2)  # N x D x 1

        # op1 - (123) - place on diag
        op1 = torch.diag_embed(inputs, dim1 = 2, dim2 = 3)  # N x D x m x m

        # op2 - (123) + (12)(3) - tile sum on diag
        op2 = torch.diag_embed(torch.cat([sum_all for d in range(dim)], dim = 2), dim1 = 2, dim2 = 3)  # N x D x m x m

        # op3 - (123) + (13)(2) - tile element i in row i
        op3 = torch.cat([torch.unsqueeze(inputs, dim = 2) for d in range(dim)], dim = 2)  # N x D x m x m

        # op4 - (123) + (23)(1) - tile element i in col i
        op4 = torch.cat([torch.unsqueeze(inputs, dim = 3) for d in range(dim)], dim = 3)  # N x D x m x m

        # op5 - (1)(2)(3) + (123) + (12)(3) + (13)(2) + (23)(1) - tile sum of all entries
        op5 = torch.cat([sum_all for d in range(dim)], dim = 2)  # N x D x m
        op5 = torch.cat([op5.unsqueeze(dim = 3) for d in range(dim)], dim = 3)  # N x D x m x m

        if normalization is not None:
            if normalization == 'inf':
                op2 = op2 / dim
                op5 = op5 / dim

        return [op1, op2, op3, op4, op5]