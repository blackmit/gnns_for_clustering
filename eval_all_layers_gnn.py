import matplotlib as mpl
import matplotlib.pyplot as plt 
import networkx as nx
import numpy as np
import torch
import torch_geometric as pyg
import torch_geometric.transforms as T
import sys
from tqdm import tqdm
import wandb

from gnns_for_clustering.activations import build_activation
from gnns_for_clustering.data.graphs import generate_pyg_block_stochastic, get_data_loaders
from gnns_for_clustering.loss.compound_graph_loss import create_compound_loss
from gnns_for_clustering.models.graph_models.model_builder import build_model, get_transform
from gnns_for_clustering.models.graph_models.relational_gcn import RelationalGCN, VNRGCN
from gnns_for_clustering.models.graph_models.recurrent_relational_gcn import RecurrentRelationalGCN
from gnns_for_clustering.models.graph_models.ppgn import PPGN
from gnns_for_clustering.plotting import plot_per_layer_predictions, plot_per_layer_losses, save_per_layer_losses
from gnns_for_clustering.trainers.graph_all_layers_trainer import GraphAllLayersTrainer
from gnns_for_clustering.utils.configs import load_config_from_file, convert_config_to_dict, get_config_from_args
from gnns_for_clustering.utils.graphs import add_complete_edge_index, add_complete_edge_type, add_virtual_node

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
trainer = GraphAllLayersTrainer(
    network, 
    loss_function, 
    output_activation_function,
    config,
    name=config.name, 
    network_name=config.network.name, 
)
trainer.load_model()
test_loaders = get_data_loaders(config.test_data, config.train, transform, seed=17)
###################################################################
#
#                   Finish and save output graphs
#
###################################################################
for name, loader in test_loaders.items():
    plot_per_layer_losses(trainer, loader, name)
    plot_per_layer_predictions(trainer, loader, name, num_samples=config.plotting.num_samples)
    save_per_layer_losses(trainer, loader, name)

