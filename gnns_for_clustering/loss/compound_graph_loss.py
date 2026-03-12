from __future__ import annotations

from copy import deepcopy
from typing import Optional, Literal

import torch
import torch_geometric as pyg
from yacs.config import CfgNode

from .cluster_bce_loss import ClusterBCELoss
from .collapse_regularization import CollapseRegularization
from .entropy import Entropy
from .isoperimetric_ratio import IsoperimetricRatio
from .mean_loss import MeanLoss
from .min_cut import MinCut
from .modularity import Modularity
from .orthogonality_regularization import OrthogonalityRegularization

class CompoundGraphLossDict(dict):
    def __add__(self, other: CompoundGraphLossDict):
        new_dict = CompoundGraphLossDict()
        for k in self.keys() | other.keys():
            new_dict[k] = self.get(k, 0) + other.get(k, 0)
        return new_dict

    def add_means(self, loader: pyg.loader.DataLoader):
        mean_dict = dict()
        for k, v in self.items():
            mean_dict['_'.join(["Mean", k])] = v / len(loader.dataset)
        self.update(mean_dict)


class CompoundGraphLoss(torch.nn.Module):
    def __init__(self, loss_functions: list[torch.nn.Module], coefficients: list[float]):
        super().__init__()
        self.loss_functions = loss_functions
        self.coefficients = coefficients

    def forward(self, x: torch.Tensor, data: pyg.data.Data) -> float:
        total_loss = 0.0
        loss_dict = CompoundGraphLossDict()
        for loss_function, coefficient in zip(self.loss_functions, self.coefficients):
            loss = loss_function(x, data)
            total_loss += coefficient*loss
            loss_dict[loss_function.__class__.__name__] = loss.item()
        loss_dict["Total Loss"] = total_loss
        return loss_dict

def get_loss(loss_name: str):
    match loss_name:
        case "CollapseRegularization":
            return CollapseRegularization(reduction="sum")
        case "Entropy":
            return Entropy(reduction="sum")
        case "IsoperimetricRatio":
            return IsoperimetricRatio(reduction="sum")
        case "MinCut":
            return MinCut(reduction="sum")
        case "Mean":
            return MeanLoss(reduction="sum")
        case "Modularity":
            return Modularity(reduction="sum")
        case "OrthogonalityRegularization":
            return OrthogonalityRegularization(reduction="sum")
        case "BCELoss" | "BCE" | "BinaryCrossEntroy":
            return ClusterBCELoss()
        case _:
            raise ValueError(f"Loss function '{loss_name}' not currently supported")
    

def create_compound_loss(loss_config: CfgNode):
    losses, coefficients = list(zip(*[ 
        (get_loss(loss_name), loss_coefficient)
        for loss_name, loss_coefficient in dict(loss_config).items() 
    ]))
    return CompoundGraphLoss(losses, coefficients)


