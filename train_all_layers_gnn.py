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
from gnns_for_clustering.plotting import plot_per_layer_predictions, plot_per_layer_losses
from gnns_for_clustering.trainers.graph_all_layers_trainer import GraphAllLayersTrainer
from gnns_for_clustering.utils.configs import load_config_from_file, convert_config_to_dict, get_config_from_args
from gnns_for_clustering.utils.graphs import add_complete_edge_index, add_complete_edge_type, add_virtual_node
from gnns_for_clustering.utils.random import set_all_seeds

###################################################################
#
#                   Build models
#
###################################################################
config = get_config_from_args()
print(config)
transform = get_transform(config.network)
set_all_seeds(getattr(config, "seed", 0))
network = build_model(config.network) 
loss_function = create_compound_loss(config.loss)
validation_loss_function = create_compound_loss(getattr(config, "validation_loss", config.loss))
evaluation_loss_function = create_compound_loss(getattr(config, "evaluation_loss", config.loss))
output_activation_function = build_activation(config.output_activation) if hasattr(config, "output_activation") else torch.nn.Softmax(dim=-1)
if config.wandb.use and config.train.num_epochs > 0:
    wandb_run = wandb.init(
        entity=config.wandb.entity, 
        project=config.wandb.project,
        name=config.name
    ) 
    # save config in wandb run
    wandb_run.config.update(convert_config_to_dict(config)) 
else:
    wandb_run = None
###################################################################
#
#                   Train models
#
###################################################################
trainer = GraphAllLayersTrainer(
    network, 
    loss_function, 
    output_activation_function,
    config,
    name=config.name, 
    network_name=config.network.name, 
    wandb_run=wandb_run
)
if config.train.load_model:
    trainer.load_model()
train_loaders = get_data_loaders(config.train_data, config.train, transform)
test_loaders = get_data_loaders(config.test_data, config.train, transform, seed=17)
validation_loaders = get_data_loaders(config.train_data, config.train, transform, seed=19)
set_all_seeds(getattr(config, "seed", 0))
train_loaders = get_data_loaders(config.train_data, config.train, transform)

for epoch in range(1, config.train.num_epochs+1):
    if config.train.online:
        train_loaders = get_data_loaders(config.train_data, config.train, transform)
    for name, loader in train_loaders.items():
        trainer.train_epoch(loader, epoch, dataset_name=name)
    trainer.validation_epoch(validation_loaders, epoch)
    for name, loader in test_loaders.items():
        trainer.test_epoch(loader, epoch, dataset_name=name)
        trainer.test_epoch_best(loader, epoch, dataset_name=name)
    if epoch % getattr(config.train, "checkpoint_interval", 100) == 0:
        if config.train.save_model:
            trainer.save_model()
        if config.plotting.num_samples > 0:
            for name, loader in test_loaders.items():
                plot_per_layer_predictions(trainer, loader, name, num_samples=config.plotting.num_samples)

###################################################################
#
#                   Finish and save output graphs
#
###################################################################
if trainer.wandb_run:
    trainer.wandb_run.finish()
if getattr(config.train, "save_model", True):
    trainer.save_model()
if config.plotting.num_samples > 0:
    for name, loader in test_loaders.items():
        plot_per_layer_losses(trainer, loader, name)
        plot_per_layer_predictions(trainer, loader, name, num_samples=config.plotting.num_samples)


