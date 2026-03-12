import torch
import torch_geometric as pyg
from typing import Optional, Literal

class OrthogonalityRegularization(torch.nn.Module):
    """ Orthogonality regularization from [Bansal et al., 2018]
    
    Bansal, Nitin, Xiaohan Chen, and Zhangyang Wang. "Can we gain more from orthogonality regularizations in training deep networks?."
    Advances in Neural Information Processing Systems 31 (2018).
    
    """
    def __init__(self, reduction: Literal["none", "mean", "sum"] = "mean"):
        del reduction # unused argument
        super(OrthogonalityRegularization, self).__init__()
        

    def forward(
        self,
        x: torch.Tensor,
        data: pyg.data.Data
    ) -> torch.Tensor:
        batch = getattr(data, "batch", None)
        x = pyg.utils.to_dense_batch(x, batch)[0]
        _, _, num_features = x.shape
        x = torch.einsum("bnk,bnK->bkK", x, x)
        return torch.norm(x - torch.eye(num_features, device=x.device).unsqueeze(0), dim=[-1,-2])
    
if __name__=="__main__":
    x = torch.eye(3)
    y = torch.ones(3,3)
    z = torch.vstack([x,y])
    batch = torch.Tensor([0,0,0,1,1,1]).long()
    f = OrthogonalityRegularization()
    print(f(z, batch))