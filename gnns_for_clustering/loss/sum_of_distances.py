import torch
import torch_geometric as pyg
from typing import Optional

class SumOfDistances(torch.nn.Module):
    def __init__(self):
        super(SumOfDistances, self).__init__()

    def forward(
        self, 
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """ Compute the sum of distances between points """
        edge_batch = batch[edge_index[0]]
        return pyg.nn.pool.global_add_pool(
            torch.norm(x[edge_index[0]] - x[edge_index[1]], dim=1),
            edge_batch
        ) # shape: num_features x batch_size
        
        