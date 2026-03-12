from math import sqrt
import torch
import torch_geometric as pyg
from typing import Optional, Literal

class CollapseRegularization(torch.nn.Module):
    """ Collapse regularization from [Tsitsulin el al, 2023] 
    
    Tsitsulin, Anton, et al. "Graph clustering with graph neural networks." 
    Journal of Machine Learning Research 24.127 (2023): 1-21.
    
    """
    def __init__(self, reduction: Literal["none", "mean", "sum"] = "mean"):
        super(CollapseRegularization, self).__init__()
        self.reduction = reduction

    def forward(
        self, 
        x: torch.Tensor,
        data: pyg.data.Data
    ) -> torch.Tensor:
        batch = getattr(data, "batch", None)
        num_nodes, num_clusters = x.shape[-2], x.shape[-1]
        cluster_sum = pyg.nn.pool.global_add_pool(x, batch)
        cluster_norm = torch.norm(cluster_sum, dim=-1)
        graph_sizes = torch.bincount(batch) if batch is not None else num_nodes
        collapse_regularization = sqrt(num_clusters)*cluster_norm/graph_sizes - 1
        match self.reduction:
            case "none":
                return collapse_regularization
            case "mean":
                return torch.mean(collapse_regularization)
            case "sum":
                return torch.sum(collapse_regularization)





