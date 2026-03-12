import torch
import torch_geometric as pyg
from typing import Optional, Literal

class IsoperimetricRatio(torch.nn.Module):
    def __init__(self, reduction: Literal["none", "mean", "sum"] = "mean"):
        super(IsoperimetricRatio, self).__init__()
        self.reduction = reduction

    def forward(
        self, 
        x: torch.Tensor,
        data: pyg.data.Data,
        normalized: bool=False
    ) -> torch.Tensor:
        # sparsely compute the quadratic form x^{T}Lx using the formula
        #   x^{T}Lx = \sum_{\{u,v\}\in E} (x(u) - (x(v))^2
        edge_index, batch = data.edge_index, getattr(data, "batch", None)
        edge_batch = batch[edge_index[0]] if batch is not None else None
        xLx = pyg.nn.pool.global_add_pool(
            torch.square(x[edge_index[0]] - x[edge_index[1]]),
            edge_batch
        ) 
        if normalized:
            num_nodes = x.shape[0]
            D = pyg.utils.degree(edge_index[0], num_nodes) + pyg.utils.degree(edge_index[1], num_nodes)
            xDx = pyg.nn.pool.global_add_pool(x * D.unsqueeze(1) * x, batch)
            isoperimetric_ratio = xLx / xDx 
        else:
            xx = pyg.nn.pool.global_add_pool(x * x, batch) 
            isoperimetric_ratio = xLx / xx
        match self.reduction:
            case "none":
                return isoperimetric_ratio
            case "mean":
                return torch.mean(isoperimetric_ratio)
            case "sum":
                return torch.sum(isoperimetric_ratio)