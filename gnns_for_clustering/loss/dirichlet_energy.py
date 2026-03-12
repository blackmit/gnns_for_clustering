import torch 
import torch_geometric as pyg
from typing import Optional, Literal

class DirichletEnergy(torch.nn.Module):
    def __init__(
        self, 
        reduction: Literal["none", "mean", "sum"] = "mean",
        normalized: bool=False
    ):
        super(DirichletEnergy, self).__init__()
        self.reduction = reduction 
        self.normalized = normalized

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor | None = None,
        # weighted: bool=False
    ) -> torch.Tensor:
        """ Given an n node graph `data` and a n (x d) tensor `X`, compute the Dirichlet energy of `X` wrt `data`  """
        if self.normalized:
            degree = pyg.utils.degree(edge_index[0])
            x = x / torch.sqrt(degree+1).unsqueeze(1)
        edge_batch = batch[edge_index[0]] if batch is not None else None
        xLx = 0.5 * pyg.nn.pool.global_add_pool(
            torch.norm(x[edge_index[0]] - x[edge_index[1]], dim=1),
            edge_batch
        ) 
        match self.reduction:
            case "none":
                return xLx 
            case "mean":
                return xLx.mean()
            case "sum":
                return xLx.sum()
            case _:
                raise ValueError(f'`reduction` type "{self.reduction}" not supported')
            