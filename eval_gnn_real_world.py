from itertools import product
import sys
from typing import Optional

import matplotlib as mpl
import matplotlib.pyplot as plt 
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch_geometric as pyg
import torch_geometric.transforms as T
from tqdm import tqdm
import wandb

from gnns_for_clustering.activations.activation_builder import Hardmax
from gnns_for_clustering.data.graphs import generate_pyg_block_stochastic, get_data_loaders
from gnns_for_clustering.loss.compound_graph_loss import create_compound_loss
from gnns_for_clustering.loss import *
from gnns_for_clustering.plotting import *
from gnns_for_clustering.models.graph_models.model_builder import build_model, get_transform
from gnns_for_clustering.models.graph_models.ign import IGNLayer2to1
from gnns_for_clustering.models.probes.probe_builder import build_probe
from gnns_for_clustering.trainers.graph_clustering_trainer import GraphClusteringTrainer
from gnns_for_clustering.trainers.graph_probe_trainer import GraphProbeTrainer
from gnns_for_clustering.utils.configs import load_config_from_file, convert_config_to_flat_dict, convert_config_to_dict, get_config_from_args
from gnns_for_clustering.utils.csv import append_dataframe_to_existing_csv
from gnns_for_clustering.utils.graphs import add_complete_edge_index, add_complete_edge_type, add_virtual_node

###################################################################
#
#                   Build models
#
###################################################################
config = get_config_from_args()
print(config)
transform = get_transform(config.network)
network = build_model(config.network) 
loss_function = create_compound_loss(config.loss)
softmax = torch.nn.Softmax(dim=-1)
output_activation_function = hardmax = Hardmax(dim=-1)
if config.wandb.use:
    wandb_run = wandb.init(
        entity=config.wandb.entity, 
        project=config.wandb.project,
        group="Real World Experiments",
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
trainer = GraphClusteringTrainer(
    network, 
    loss_function, 
    output_activation_function,
    name=config.name, 
    network_name=config.network.name,
    wandb_run=wandb_run
)
trainer.load_model()
test_loaders = get_data_loaders(config.test_data, config.train, transform, seed=17)

epoch = 0
results_list = []
for (name, loader), activation in product(test_loaders.items(), [softmax]):
    try:
        trainer.test_epoch_best(loader, epoch, dataset_name=name, output_activation_function=activation)
        results_dict = trainer.test_epoch(loader, epoch, dataset_name=name, output_activation_function=activation)
        results_dict |= {"Status": "Complete"}
        results_dict |= {"Test Dataset": name}
        results_dict |= {"Activation": activation.__class__.__name__}
        results_dict |= convert_config_to_flat_dict(config) 
    except RuntimeError as e:
        if "CUDA out of memory" in str(e):
            trainer.log_oom(os.path.join("Best", name), epoch)
            trainer.log_oom(os.path.join("Test", name), epoch)
            torch.cuda.empty_cache()
            trainer.network.to(trainer.device)
        results_dict = convert_config_to_flat_dict(config) | {"Status": "OOM"}
    results_list.append(results_dict)
###################################################################
#
#                   Plot graphs
#
###################################################################
trainer.wandb_run.finish()
results_df = pd.DataFrame(results_list)
append_dataframe_to_existing_csv("./CSVs/real_world_experiments_final.csv", results_df)
