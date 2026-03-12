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

###################################################################
#
#                   Create probes
#
###################################################################
config = get_config_from_args()
transform = get_transform(config.network)
network = build_model(config.network) 
loss_function = create_compound_loss(config.loss)
validation_loss_function = create_compound_loss(getattr(config, "validation_loss", config.loss))
evaluation_loss_function = create_compound_loss(getattr(config, "evaluation_loss", config.loss))
output_activation_function = build_activation(config.output_activation) if hasattr(config, "output_activation") else torch.nn.Softmax(dim=-1)
num_layers = network.num_layers * network.num_repeats if hasattr(network, "num_repeats") else network.num_layers
probes = [
    build_probe(config.probe)
    for _ in range(num_layers+1)
]
probe_trainer = GraphProbeTrainer(
    network,
    probes,
    loss_function,
    output_activation_function,
    validation_loss_function,
    evaluation_loss_function,
    config,
    name=config.name+"_probes"
)
probe_trainer.load_model(config.network.name)
probe_trainer.load_probes()
###################################################################
#
#                   Load data
#
###################################################################
test_loaders = get_data_loaders(config.test_data, config.train, transform, seed=17)
###################################################################
#
#                   Plot graphs probes
#
###################################################################
for name, loader in test_loaders.items():
    plot_per_layer_losses(probe_trainer, loader, name)
    plot_per_layer_predictions(probe_trainer, loader, name, num_samples=config.plotting.num_samples)
    save_per_layer_losses(probe_trainer, loader, name)
    

