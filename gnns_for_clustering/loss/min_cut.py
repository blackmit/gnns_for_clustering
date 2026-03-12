import torch
import torch_geometric as pyg
from typing import Optional

class MinCut(torch.nn.Module):
    def __init__(self):
        super(MinCut, self).__init__()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor]=None
    ) -> torch.Tensor:
        """ Compute the min cut value of a vector X 

        The min-cut of a vector $x$ is 
        $$
            x^{T}Ax/x^{T}Dx.
        $$
        For a n x k tensor x, 
        we compute the min cut value for each column of x
        """
        # Sparsely compute x^{T}Ax using the formula
        #   x^{T}Ax = \sum_{\{u,v\}\in E\} x(u)x(v)
        edge_batch = batch[edge_index[0]] if batch is not None else torch.zeros(edge_index.shape[1], dtype=int)
        xAx = pyg.nn.pool.global_add_pool(x[edge_index[0]]*x[edge_index[1]], edge_batch)
        num_nodes = x.shape[0]
        d = pyg.utils.degree(edge_index[0], num_nodes) + pyg.utils.degree(edge_index[1], num_nodes)
        xDx = pyg.nn.pool.global_add_pool(x * d.unsqueeze(1) * x, batch)
        return xAx/xDx