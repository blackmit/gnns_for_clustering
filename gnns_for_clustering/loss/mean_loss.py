import torch 
import torch_geometric as pyg

class MeanLoss(torch.nn.Module):
    def __init__(self):
        super(MeanLoss, self).__init__()

    def forward(
        self, 
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del edge_index # unused argument
        return torch.sum(torch.abs(pyg.nn.pool.global_mean_pool(x, batch)))
