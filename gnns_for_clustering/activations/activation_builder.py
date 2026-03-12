import torch
from yacs.config import CfgNode


class Hardmax(torch.nn.Module):
    def __init__(self, dim: int = -1):
        super().__init__()
        self.dim = dim

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        indices = torch.argmax(logits, dim=self.dim)
        return torch.nn.functional.one_hot(indices, num_classes=logits.size(self.dim)).float()

def build_activation(activation_config: CfgNode):
    match activation_config.type.lower():
        case "softmax":
            return torch.nn.Softmax(dim=-1)
        case "gumbelsoftmax":
            return torch.nn.functional.gumbel_softmax
        case "max" | "hardmax":
            return Hardmax(dim=-1)
        case _:
            raise torch.nn.Softmax(dim=-1)
