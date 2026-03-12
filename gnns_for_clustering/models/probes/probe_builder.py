import torch
from yacs.config import CfgNode

from .diagonal_probe import DiagonalProbe
from .ign_probe import IGNProbe
from .ign_2_to_0_probe import IGN2to0Probe
from .linear_probe import LinearProbe


def build_probe(probe_config: CfgNode) -> torch.nn.Module:
    match probe_config.type.lower():
        case "diagonal":
            return DiagonalProbe(
                probe_config.in_channels, 
                probe_config.out_channels 
            )
        case "linear":
            return LinearProbe(
                probe_config.in_channels, 
                probe_config.out_channels
            )
        case "ign":
            return IGNProbe(
                probe_config.in_channels,
                probe_config.hidden_channels,
                probe_config.out_channels,
                probe_config.num_linear_layers
            )
        case "ign2to0":
            return IGN2to0Probe(
                probe_config.in_channels,
                probe_config.hidden_channels,
                probe_config.out_channels,
                probe_config.num_linear_layers
            )
        case _:
            raise ValueError(f"No implemented network type {probe_config.type}")
