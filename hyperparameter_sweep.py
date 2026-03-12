from functools import partial 
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt 
import networkx as nx
import numpy as np
import torch
import torch_geometric as pyg
import torch_geometric.transforms as T
from tqdm import tqdm
import wandb
from yacs.config import CfgNode

from gnns_for_clustering.activations import build_activation
from gnns_for_clustering.data.graphs import generate_pyg_block_stochastic, get_data_loaders
from gnns_for_clustering.loss.compound_graph_loss import create_compound_loss
from gnns_for_clustering.models.graph_models.model_builder import build_model, get_transform
from gnns_for_clustering.models.graph_models.relational_gcn import RelationalGCN, VNRGCN
from gnns_for_clustering.models.graph_models.recurrent_relational_gcn import RecurrentRelationalGCN
from gnns_for_clustering.models.graph_models.ppgn import PPGN
from gnns_for_clustering.plotting import plot_predictions
from gnns_for_clustering.trainers.graph_clustering_trainer import GraphClusteringTrainer
from gnns_for_clustering.trainers.graph_probe_trainer import GraphProbeTrainer
from gnns_for_clustering.utils.configs import load_config_from_file, convert_config_to_dict, get_config_from_args
from gnns_for_clustering.utils.graphs import add_complete_edge_index, add_complete_edge_type, add_virtual_node

###################################################################
#
#                   Build models
#
###################################################################
def train(config: CfgNode): 
    transform = get_transform(config.network)
    network = build_model(config.network) 
    loss_function = create_compound_loss(config.loss)
    output_activation_function = build_activation(config.output_activation) if hasattr(config, "output_activation") else torch.nn.Softmax(dim=-1)
    if config.wandb.use and config.train.num_epochs > 0:
        wandb_run = wandb.init(
            entity=config.wandb.entity, 
            project=config.wandb.project,
            name='_'.join([config.name, "sweep"])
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
    trainer = GraphClusteringTrainer(
        network, 
        loss_function, 
        output_activation_function,
        name=config.name, 
        network_name=config.network.name, 
        wandb_run=wandb_run
    )
    if config.train.load_model:
        trainer.load_model()
    train_loaders = get_data_loaders(config.train_data, config.train, transform)
    test_loaders = get_data_loaders(config.test_data, config.train, transform, seed=17)

    for epoch in range(1, config.train.num_epochs+1):
        if config.train.online:
            train_loaders = get_data_loaders(config.train_data, config.train, transform)
        for name, loader in train_loaders.items():
            trainer.train_epoch(loader, epoch, dataset_name=name)
        for name, loader in test_loaders.items():
            trainer.test_epoch(loader, epoch, dataset_name=name)
            trainer.compute_optimal_loss(loader, epoch, dataset_name=name)
        if epoch % getattr(config.train, "checkpoint_interval", 100) == 0:
            if config.train.save_model:
                trainer.save_model()
            for name, loader in test_loaders.items():
                plot_predictions(trainer, loader, name, num_samples=config.plotting.num_samples)
    if trainer.wandb_run:
        trainer.wandb_run.finish()
        trainer.wandb_run = None

if __name__=="__main__":
    config = get_config_from_args()
    partial_main = partial(train, config)
    wandb.agent(
        sweep_id=config.wandb.sweep_id, 
        function=partial_main,
        entity=config.wandb.entity,
        project=config.wandb.project,
        count=config.wandb.sweep_count    
    )