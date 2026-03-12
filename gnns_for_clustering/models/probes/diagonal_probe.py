import torch 
import torch_geometric as pyg 

BATCH_NODE_DIM = (0, 2, 1)

class DiagonalProbe(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.linear = torch.nn.Linear(in_channels, out_channels)

    def forward(self, x: torch.Tensor, data: pyg.data.Data) -> torch.Tensor:
        _, real_nodes_mask = pyg.utils.to_dense_batch(data.x, data.batch)
        x = x.diagonal(dim1=-1, dim2=-2).permute(BATCH_NODE_DIM)[real_nodes_mask]
        x = self.linear(x)
        return x