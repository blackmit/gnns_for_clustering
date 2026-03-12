import os
from typing import Union

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import torch
import torch_geometric as pyg
from yacs.config import CfgNode

from gnns_for_clustering.trainers.graph_clustering_trainer import GraphClusteringTrainer
from gnns_for_clustering.trainers.graph_probe_trainer import GraphProbeTrainer
from gnns_for_clustering.trainers.graph_all_layers_trainer import GraphAllLayersTrainer
from gnns_for_clustering.utils.csv import append_dataframe_to_existing_csv
from gnns_for_clustering.utils.configs import convert_config_to_flat_dict

def plot_probabilities(
    graph: nx.Graph, 
    prob: torch.Tensor,
    removed_isolated_nodes: bool=False,
    ** kwargs
):
    if removed_isolated_nodes:
        isolated_nodes = list(nx.isolates(graph))
        mask = torch.ones(len(graph), dtype=bool)
        mask[isolated_nodes] = False
        graph.remove_nodes_from(isolated_nodes) 
        prob = prob[mask]
    nx.draw_networkx(
        graph, 
        node_size=25,
        node_color=prob, 
        with_labels=False,
        ** kwargs
    )

def plot_predictions(
    trainer: GraphClusteringTrainer,
    loader: pyg.loader.DataLoader,
    dataset_name: str,
    num_samples: int
):
    batch = next(iter(loader))
    pred = trainer.get_pred(batch)
    if num_samples == 1:
        axes = [plt.gca()]
    else:
        _, axes = plt.subplots(1, num_samples, figsize=(2*num_samples, 2))
    adjs = pyg.utils.to_dense_adj(batch.edge_index, batch.batch).cpu()
    mask = pyg.utils.to_dense_batch(batch.x, batch.batch)[1].cpu()
    points = pyg.utils.to_dense_batch(pred, batch.batch)[0].detach().cpu()
    for sample_idx, ax in enumerate(axes):
        adj = adjs[sample_idx][mask[sample_idx]][:,mask[sample_idx]]
        graph = nx.from_numpy_array(adj.numpy())
        pos = get_grid_pos(graph) if "grid" in dataset_name.lower() else nx.kamada_kawai_layout(graph)
        prob = points[sample_idx][mask[sample_idx]]
        ax.axis("off")
        if prob.shape[1] == 2:
            colors = prob[:,0]
        elif prob.shape[1] == 3: 
            colors = prob
        plot_probabilities(graph, colors, removed_isolated_nodes=True, ax=ax, pos=pos)
    plt.title(trainer.name)
    directory_name = os.path.join(".", "figures", trainer.name, trainer.wandb_run.id if trainer.wandb_run is not None else "")
    os.makedirs(directory_name, exist_ok=True)
    plt.savefig(f"{directory_name}/{dataset_name}_examples.png", dpi=400)
    plt.clf()


def plot_per_layer_losses(
    probe_trainer: GraphProbeTrainer,
    loader: pyg.loader.DataLoader,
    dataset_name: str,
):
    loss_dicts = probe_trainer.eval(loader)
    losses: dict[str, list[float]] = {}
    for loss_dict in loss_dicts:
        for loss_name, loss in loss_dict.items():
            losses[loss_name] = losses.get(loss_name, []) + [float(loss)]
    # baseline_dict = probe_trainer.get_baseline(loader)
    for loss_name, loss in losses.items():
        plt.scatter(range(len(loss)), loss)
        # plt.plot(range(len(loss)), [baseline_dict[loss_name]]*len(loss))
        plt.xlabel("Num Layers")
        plt.ylabel(f"{loss_name}")
        plt.title(probe_trainer.name)
        plt.xticks(range(len(loss)))
        directory_name = os.path.join(".", "figures", probe_trainer.name, probe_trainer.wandb_run.id if probe_trainer.wandb_run is not None else "")
        os.makedirs(directory_name, exist_ok=True)
        plt.savefig(f"{directory_name}/{dataset_name}_{loss_name}_per_layer.png", dpi=400) 
        plt.clf()

def save_per_layer_losses(
    probe_trainer: GraphProbeTrainer,
    loader: pyg.loader.DataLoader,
    dataset_name: str,
    layer_idx_offset: int=0,
    config: CfgNode | None = None
):
    loss_dicts = probe_trainer.eval(loader)
    dataframe_rows = []
    cfg_dict = convert_config_to_flat_dict(config) if config is not None else {}
    for layer_idx, loss_dict in enumerate(loss_dicts, start=layer_idx_offset):
        row_dict = {"network_name": probe_trainer.network.__class__.__name__} | loss_dict | {"layer": layer_idx} | {"dataset_name": dataset_name}
        row_dict |= cfg_dict
        dataframe_rows.append(row_dict)
    dataframe = pd.DataFrame(dataframe_rows)
    append_dataframe_to_existing_csv("./CSVs/layerwise_loss_final.csv", dataframe)


def get_grid_pos(graph: nx.Graph):
    corners = sorted([node for node, degree in graph.degree() if degree==2])
    side_length = corners[1]+1
    pos = { node: (node//side_length, node%side_length) for node in graph.nodes() }
    return pos

def plot_per_layer_predictions(
    trainer: Union[GraphProbeTrainer, GraphAllLayersTrainer],
    loader: pyg.loader.DataLoader,
    dataset_name: str,
    num_samples: int
):
    batch = next(iter(loader))
    preds = trainer.get_pred(batch)        
    mask = pyg.utils.to_dense_batch(batch.x, batch.batch)[1].cpu()
    adjs = pyg.utils.to_dense_adj(batch.edge_index, batch.batch).cpu()
    for sample_idx in range(num_samples):
        _, axes = plt.subplots(1, len(preds), figsize=(2*len(preds), 2))
        adj = adjs[sample_idx][mask[sample_idx]][:,mask[sample_idx]]
        graph = nx.from_numpy_array(adj.numpy())
        pos = get_grid_pos(graph) if dataset_name.lower() == "grid" else nx.kamada_kawai_layout(graph)
        for layer_idx, (pred, ax) in enumerate(zip(preds, axes)):
            points = pyg.utils.to_dense_batch(pred, batch.batch)[0].detach().cpu()
            prob = points[sample_idx][mask[sample_idx]]
            ax.axis("off")
            ax.set_title(f"Layer {layer_idx}")
            plot_probabilities(graph, prob[:,0], ax=ax, pos=pos)
        directory_name = os.path.join(".", "figures", trainer.name, trainer.wandb_run.id if trainer.wandb_run is not None else "")
        os.makedirs(directory_name, exist_ok=True)
        plt.savefig(f"{directory_name}/{dataset_name}_examples_per_layer_{sample_idx}.png", dpi=400)
        plt.clf()