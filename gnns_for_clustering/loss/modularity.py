import torch
import torch_geometric as pyg
from typing import Optional, Literal

class Modularity(torch.nn.Module):
    def __init__(self, reduction: Literal["none", "mean", "sum"] = "mean"):
        super(Modularity, self).__init__()
        self.reduction = reduction

    def forward(
        self,
        x: torch.Tensor,
        data: pyg.data.Data
    ) -> torch.Tensor:
        """ Compute the modularity of a vector X 

        The modularity of a vector $x$ is 
        $$
            x^{T}(A - dd^{T})x.
        $$
        For a n x k tensor x, 
        we compute the modularity for each column of x

        Args:
            x (torch.Tensor): A size (*, n, d) tensor
            edge_index: A size (2, m) tensor
            batch: A size (n) tensor
        Output:
            If reduction="none", a size (*, d) tensor
                Else, a size (1) tensor
        """
        # Sparsely compute x^{T}Ax using the formula
        #   x^{T}Ax = \sum_{\{u,v\}\in E\} x(u)x(v)
        edge_index, batch = data.edge_index, getattr(data, "batch", None)
        edge_batch = batch[edge_index[0]] if batch is not None else torch.zeros(edge_index.shape[1], dtype=int)
        xAx = pyg.nn.pool.global_add_pool(
            torch.index_select(x, dim=-2, index=edge_index[0])*torch.index_select(x, dim=-2, index=edge_index[1]),
            edge_batch
        )
        d = pyg.utils.degree(edge_index[0], num_nodes=x.shape[-2])
        num_edges = torch.bincount(edge_batch) 
        xddx = torch.square(pyg.nn.pool.global_add_pool(
            x * d.unsqueeze(1),
            batch
        )) / num_edges.unsqueeze(1)
        modularity = (xAx - xddx)/num_edges.unsqueeze(1)
        match self.reduction:
            case "none":
                return modularity
            case "mean":
                return torch.mean(modularity)
            case "sum":
                return torch.sum(modularity)

        