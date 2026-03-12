import torch
from typing import Optional, Literal

class Entropy(torch.nn.Module):
    def __init__(self, reduction: Literal["none", "mean", "sum"] = "mean"):
        super(Entropy, self).__init__()
        self.reduction = reduction

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: Optional[torch.Tensor]=None, dim: int=-1):
        epsilon = 1e-8 # add epsilon to avoid numerical errors with log(0)
        entropy = torch.sum(-x*torch.log2(x+epsilon), dim=dim)
        match self.reduction:
            case "none":
                return entropy
            case "mean":
                return torch.mean(entropy)
            case "sum":
                return torch.sum(entropy)
    
if __name__=="__main__":
    f = Entropy()
    uniform = torch.ones(3, 4) / 4
    one_hot = torch.nn.functional.one_hot(torch.Tensor([0, 0, 0]).long(), 4)
    halfs = torch.zeros(3, 4)
    halfs[:,:2] = 1/2
    assert torch.equal(f(uniform), 2*torch.ones(3))
    assert torch.equal(f(one_hot), torch.zeros(3))
    assert torch.equal(f(halfs), torch.ones(3))