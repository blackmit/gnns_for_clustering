import matplotlib as mpl
import matplotlib.pyplot as plt 
import networkx as nx
import numpy as np
import sys
import torch
import torch_geometric as pyg
import torch_geometric.transforms as T
from tqdm import tqdm
from typing import Optional
import wandb
from yacs.config import CfgNode

from gnns_for_clustering.activations import build_activation
from gnns_for_clustering.data.graphs import generate_pyg_block_stochastic, get_data_loaders
from gnns_for_clustering.loss.compound_graph_loss import create_compound_loss
from gnns_for_clustering.loss import *
from gnns_for_clustering.plotting import *
from gnns_for_clustering.models.graph_models.model_builder import build_model, get_transform
from gnns_for_clustering.models.graph_models.ign import IGNLayer2to1
from gnns_for_clustering.models.probes.probe_builder import build_probe
from gnns_for_clustering.trainers.graph_clustering_trainer import GraphClusteringTrainer
from gnns_for_clustering.trainers.graph_probe_trainer import GraphProbeTrainer
from gnns_for_clustering.utils.configs import load_config_from_file, convert_config_to_dict, get_config_from_args
from gnns_for_clustering.utils.graphs import add_complete_edge_index, add_complete_edge_type, add_virtual_node

def get_grid_config(side_length: int=7, side_length_noise: int=3):
    config = CfgNode()
    config.type = "Grid"
    config.side_length = side_length
    config.side_length_noise = side_length_noise
    config.feature_dimensions = 8
    config.feature_type = "normal"
    config.num_samples = 128
    return config

###################################################################
#
#                   Build models
#
###################################################################
config = get_config_from_args()
transform = get_transform(config.network)
network = build_model(config.network) 
loss_function = create_compound_loss(config.loss)
output_activation_function = build_activation(config.output_activation) if hasattr(config, "output_activation") else torch.nn.Softmax(dim=-1)
###################################################################
#
#                   Train models
#
###################################################################
trainer = GraphClusteringTrainer(
    network, 
    loss_function, 
    output_activation_function,
    transform,
    name=config.name, 
    network_name=config.network.name, 
)
trainer.load_model()

loss_dicts = []
min_side_length = 7
max_side_length = 35
side_length_step = 2
for side_length in range(min_side_length, max_side_length, side_length_step):
    grid_config = get_grid_config(side_length)
    loader = get_data_loaders(grid_config, config.train, transform, seed=17)["Grid"]
    loss_dict = trainer.eval(loader)
    loss_dicts.append(loss_dict)
losses: dict[str, list[float]] = {}
for loss_dict in loss_dicts:
    for loss_name, loss in loss_dict.items():
        losses[loss_name] = losses.get(loss_name, []) + [loss]
for loss_name, loss in losses.items():
    plt.scatter(range(min_side_length, max_side_length, side_length_step), loss)
    # plt.plot(range(len(loss)), [baseline_dict[loss_name]]*len(loss))
    plt.xlabel("Side Length")
    plt.ylabel(f"{loss_name}")
    plt.title(trainer.name)
    plt.xticks(range(min_side_length, max_side_length, side_length_step))
    directory_name = os.path.join(".", "figures", trainer.name)
    os.makedirs(directory_name, exist_ok=True)
    plt.savefig(f"{directory_name}/grid_size_generalization_{loss_name}.png", dpi=400) 
    plt.clf()
