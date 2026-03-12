import torch 
import torch_geometric as pyg 

class LinearProbe(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.linear = torch.nn.Linear(in_channels, out_channels)

    def forward(self, x: torch.Tensor, data: pyg.data.Data) -> torch.Tensor:
        del data # unused argument
        return self.linear(x)