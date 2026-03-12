from typing import Callable

import torch
import torch_geometric as pyg
from yacs.config import CfgNode

from .adjcency_rpe_transformer import AdjacencyRPETransformer
from .ign import IGN
from .ppgn import PPGN, AllLayerPPGN, get_default_ppgn_normalization_config
from .rppgn import RPPGN, AllLayerRPPGN
from .gat import GAT
from .gcn import GCN
from .gin import GIN
from .gcn_deepsets import GCNDeepsets
from .recurrent_relational_gcn import RecurrentRelationalGCN, VNRecurrentRelationalGCN, CompleteRecurrentRelationalGCN
from .recurrent_gcn import RecurrentGCN
from .relational_gat import VirtualNodeRelationalGAT
from .relational_gcn import RelationalGCN, VNRGCN, CompleteRGCN
from .relational_gin import VirtualNodeRelationalGIN, CompleteRelationalGIN
from gnns_for_clustering.utils.graphs import add_complete_edge_index, add_complete_edge_type, add_virtual_node

def build_model(network_config: CfgNode) -> torch.nn.Module:
    match network_config.type:
        case "PPGN":
            return PPGN(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_layers=network_config.num_layers,
                mlp_depth=network_config.mlp_depth,
                decoder_type=getattr(network_config, "decoder_type", "IGN"),
                normalization_config=getattr(network_config, "normalization", get_default_ppgn_normalization_config())
            )
        case "RPPGN":
            return RPPGN(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_layers=network_config.num_layers,
                num_repeats=network_config.num_repeats,
                mlp_depth=network_config.mlp_depth,
                use_batch_norm=getattr(network_config, "use_batch_norm", True),
                bn_momentum=getattr(network_config, "batch_norm_momentum", 0.1),
                use_test_batch_norm=getattr(network_config, "use_test_batch_norm", True)
            )
        case "GCN":
            return GCN(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_layers=network_config.num_layers,
                use_residual=getattr(network_config, "use_residual", False),
                use_normalization=getattr(network_config, "use_normalization", False),
                use_centering=getattr(network_config, "use_centering", False)
            )
        
        case "RelationalGCN":
            return RelationalGCN(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_layers=network_config.num_layers,
                num_relations=network_config.num_relations,
                is_sorted=True
            )
        case "RecurrentRelationalGCN" | "RRGCN":
            return RecurrentRelationalGCN(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_layers=network_config.num_layers,
                num_repeats=network_config.num_repeats,
                num_relations=network_config.num_relations,
                is_sorted=True
            )
        case "VNRGCN":
            return VNRGCN(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_layers=network_config.num_layers,
                num_relations=3,
                activation_name=getattr(network_config, "activation_name", "ReLU")
            )
        case "VNRecurrentRelationalGCN" | "VNRRGCN":
            return VNRecurrentRelationalGCN(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_layers=network_config.num_layers,
                num_repeats=network_config.num_repeats,
                num_relations=3,
            )
        case "RecurrentGCN":
            return RecurrentGCN(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_layers=network_config.num_layers,
                num_repeats=network_config.num_repeats
            )
        case "CompleteRGCN":
            return CompleteRGCN(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_layers=network_config.num_layers,
                num_relations=2
            )
        case "CompleteRRGCN":
            return CompleteRecurrentRelationalGCN(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_layers=network_config.num_layers,
                num_repeats=network_config.num_repeats,
                num_relations=2
            )
        case "IGN":
            return IGN(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_layers=network_config.num_layers,
                use_batch_norm=network_config.use_batch_norm
            )
        case "GCNDeepsets" | "GCN+Deepsets":
            return GCNDeepsets(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_message_passing_layers=network_config.num_message_passing_layers,
                num_deepsets_layers=network_config.num_deepsets_layers,
                use_residual=network_config.use_residual
            )
        case "VirtualNodeRelationalGIN" | "VNRGIN":
            return VirtualNodeRelationalGIN(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_layers=network_config.num_layers,
                num_relations=3,
                normalization_config=getattr(network_config, "normalization", get_default_ppgn_normalization_config())
            )
        case "GIN":
            return GIN(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_layers=network_config.num_layers,
                normalization_config=getattr(network_config, "normalization", get_default_ppgn_normalization_config())
            )
        case "CompleteRelationalGIN" | "CompleteRGIN":
            return CompleteRelationalGIN(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_layers=network_config.num_layers,
                num_relations=2,
                normalization_config=getattr(network_config, "normalization", get_default_ppgn_normalization_config())
            )
        case "VirtualNodeRelationalGAT" | "VNRGAT":
            return VirtualNodeRelationalGAT(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_heads=network_config.num_heads,
                num_layers=network_config.num_layers,
                num_relations=3,
                normalization_config=getattr(network_config, "normalization", get_default_ppgn_normalization_config())
            )
        case "GAT":
            return GAT(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_heads=network_config.num_heads,
                num_layers=network_config.num_layers,
                normalization_config=getattr(network_config, "normalization", get_default_ppgn_normalization_config())
            )
        case "AllLayerPPGN":
            return AllLayerPPGN(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_layers=network_config.num_layers,
                mlp_depth=network_config.mlp_depth,
                decoder_type=getattr(network_config, "decoder_type", "IGN"),
                normalization_config=getattr(network_config, "normalization", get_default_ppgn_normalization_config())
            )
        case "AllLayerRPPGN":
            return AllLayerRPPGN(
                in_channels=network_config.in_channels,
                hidden_channels=network_config.hidden_channels,
                out_channels=network_config.out_channels,
                num_layers=network_config.num_layers,
                num_repeats=network_config.num_repeats,
                mlp_depth=network_config.mlp_depth,
                normalization_type=getattr(network_config, "normalization_type",),
                bn_momentum=getattr(network_config, "batch_norm_momentum", 0.1),
                use_test_batch_norm=getattr(network_config, "use_test_norm", True)
            )
        case "AdjacencyRPETransformer":
            return AdjacencyRPETransformer(
                input_dim=network_config.in_channels,
                embed_dim=network_config.hidden_channels,
                output_dim=network_config.out_channels,
                num_heads=network_config.num_heads,
                num_layers=network_config.num_layers,
                dropout=network_config.dropout,
                use_add_bias=network_config.use_add_bias,
                use_mult_bias=network_config.use_mult_bias
            )
        case _:
            raise ValueError(f"No implemented network type {network_config.type}")


def get_transform(network_config: CfgNode) -> Callable:
    if not hasattr(network_config, "type"):
        return torch.nn.Identity()
    if "VN" in network_config.type:
        return add_virtual_node
    elif "Complete" in network_config.type:
        return pyg.transforms.compose.Compose([add_complete_edge_index, add_complete_edge_type])
    else:
        return torch.nn.Identity()
