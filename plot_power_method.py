import faulthandler
from functools import partial
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt 
import networkx as nx
import pandas as pd
import torch
import torch.nn.functional as F
import torch_geometric as pyg

from gnns_for_clustering.data.graphs import get_dataset_list, get_data_loaders
from gnns_for_clustering.loss.compound_graph_loss import create_compound_loss
from gnns_for_clustering.loss import *
from gnns_for_clustering.loss.dirichlet_energy import DirichletEnergy
from gnns_for_clustering.models.graph_models.model_builder import build_model, get_transform
from gnns_for_clustering.models.graph_models.ign import IGNLayer2to1
from gnns_for_clustering.models.probes.probe_builder import build_probe
from gnns_for_clustering.plotting import plot_probabilities
from gnns_for_clustering.trainers.graph_clustering_trainer import GraphClusteringTrainer
from gnns_for_clustering.trainers.graph_probe_trainer import GraphProbeTrainer
from gnns_for_clustering.utils.configs import load_config_from_file, convert_config_to_dict, get_config_from_args
from gnns_for_clustering.utils.csv import append_dataframe_to_existing_csv
from gnns_for_clustering.utils.graphs import get_normalized_adjacency_edge_attr


@torch.no_grad()
def get_activations_ppgn(network: torch.nn.Module, batch: pyg.data.Data, featurization: str) -> list[torch.Tensor]:
    # network.eval()
    xs = []
    xs = [pyg.utils.to_dense_batch(batch.x, batch.batch)[0]]
    xs += network.partial_forward(batch) 
    xs.append(network.decoder(xs[-1]).permute(0, 2, 1))
    xs.append(torch.nn.functional.softmax(xs[-1], dim=-1)) 
    xs = [
        get_features_from_array(x, batch.batch, featurization)
        for x in xs
    ]
    return xs

def get_features_from_array(x: torch.Tensor, batch: torch.Tensor, featurization: str):
    match featurization:
        case "diagonal":
            return x if x.dim() <= 3 else torch.diagonal(x, dim1=-1, dim2=-2).permute(0, 2, 1)
        case "concatenation":
            # TODO: many need to use real node masks,
            # as batching creates empty entries. However, 
            # their value is 0, so maybe won't affect PCA
            # TODO: finish vectorization
            if x.dim() <= 3:
                return x
            return torch.cat([
                torch.diagonal(x, dim1=-1, dim2=-2),
                torch.flatten(x, start_dim=1, end_dim=2),
                torch.flatten(x.permute(0, 1, 3, 2), start_dim=1, end_dim=2), 
            ], dim=1).permute(0, 2, 1)
        case "mean":
            if x.dim() <= 3:
                return x
            num_nodes_per_batch = torch.bincount(batch)
            return torch.cat([
                torch.diagonal(x, dim1=-1, dim2=-2),
                (torch.sum(x, dim=-1) - torch.diagonal(x, dim1=-1, dim2=-2)) / num_nodes_per_batch[:,None,None]-1,
                (torch.sum(x, dim=-2) - torch.diagonal(x, dim1=-1, dim2=-2)) / num_nodes_per_batch[:,None,None]-1, 
            ], dim=1).permute(0, 2, 1)
        case _:
            raise ValueError(f"No valid featurization {featurization}")

@torch.no_grad()
def get_first_singular_vector(W: torch.Tensor) -> torch.Tensor:
    return torch.linalg.svd(W).Vh[0]

def project_axis_onto_vector(data: pyg.data.Data, v: torch.Tensor) -> pyg.data.Data:
    data.x = data.x @ torch.outer(v, v)
    return data

def project_onto_vector(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return x @ v

@torch.no_grad()
def layerwise_power_method(data: pyg.data.Data, xs: list[torch.Tensor], matrix: str="adjacency", normalization: str|None=None) -> torch.Tensor:
    if matrix.lower() == "adjacency":
        A = pyg.utils.to_dense_adj(data.edge_index, edge_attr=get_normalized_adjacency_edge_attr(data, normalization), max_num_nodes=len(xs[0]))[0]
    elif matrix.lower() == "laplacian":
        laplacian_edge_index, laplacian_edge_attr = pyg.utils.get_laplacian(data.edge_index, normalization=normalization, num_nodes=len(xs[0]))
        A = pyg.utils.to_dense_adj(laplacian_edge_index, edge_attr=laplacian_edge_attr)[0]
    elif matrix.lower() == "modularity":
        adjacency_matrix = pyg.utils.to_dense_adj(data.edge_index, max_num_nodes=len(xs[0]))[0]
        degree_vector = pyg.utils.degree(data.edge_index[0], num_nodes=len(xs[0])).float() 
        degree_outer_product = torch.einsum("n,N->nN", degree_vector, degree_vector)
        two_m = data.edge_index.shape[1]
        A = (1/two_m) * (adjacency_matrix - (1/two_m)*degree_outer_product)
    ys = [xs[0]]
    for x in xs[1:]:
        Ax = A@x 
        x = Ax / torch.linalg.norm(Ax)
        ys.append(x)
    return ys

@torch.no_grad()
def power_method(data: pyg.data.Data, x: torch.Tensor, num_iterations: int, matrix: str="adjacency", normalization: str|None=None) -> torch.Tensor:
    if matrix.lower() == "adjacency":
        A = pyg.utils.to_dense_adj(data.edge_index, edge_attr=get_normalized_adjacency_edge_attr(data, normalization), max_num_nodes=len(x))[0]
    elif matrix.lower() == "laplacian":
        laplacian_edge_index, laplacian_edge_attr = pyg.utils.get_laplacian(data.edge_index, normalization=normalization, num_nodes=len(x))
        A = pyg.utils.to_dense_adj(laplacian_edge_index, edge_attr=laplacian_edge_attr)[0]
    elif matrix.lower() == "modularity":
        adjacency_matrix = pyg.utils.to_dense_adj(data.edge_index, max_num_nodes=len(x))[0]
        degree_vector = pyg.utils.degree(data.edge_index[0], num_nodes=len(x)).float() 
        degree_outer_product = torch.einsum("n,N->nN", degree_vector, degree_vector)
        two_m = data.edge_index.shape[1]
        A = (1/two_m) * (adjacency_matrix - (1/two_m)*degree_outer_product)
    xs = [x]
    for _ in range(num_iterations):
        Ax = A@x 
        x = Ax / torch.linalg.norm(Ax)
        xs.append(x)
    return xs

def get_grid_pos(graph: nx.Graph):
    corners = sorted([node for node, degree in graph.degree() if degree==2])
    side_length = corners[1]+1
    pos = { node: (node//side_length, node%side_length) for node in graph.nodes() }
    return pos

def plot_xs_on_graph(
    data: pyg.data.Data,
    xs: list[torch.Tensor]
):
    _, axes = plt.subplots(1, len(xs), figsize=(2*len(xs), 2))
    axes_names = ["$x$", "$Ax$"] + [f"$A^{k}x$" for k in range(2, 2+len(xs)-2)]
    graph = pyg.utils.convert.to_networkx(data, to_undirected=True)
    isolated_nodes = list(nx.isolates(graph))
    mask = torch.ones(len(graph), dtype=bool); mask[isolated_nodes] = False
    graph.remove_nodes_from(isolated_nodes) 
    if "grid" in dataset_name.lower():
        pos = get_grid_pos(graph)
    else:
        pos = nx.kamada_kawai_layout(graph)
    for x, ax, name in zip(xs, axes, axes_names):
        ax.set_title(name)
        plot_probabilities(graph, x, removed_isolated_nodes=False, pos=pos, ax=ax)

@torch.no_grad()
def get_activations(
    network: torch.nn.Module,
    batch: pyg.data.Data,
    device: str="cpu",
    activation_type: str | None = None
) -> list[torch.Tensor]:
    network.eval()
    xs = []    
    network = network.to(device)
    batch = batch.to(device)
    # xs = [batch.x]
    xs = []
    match activation_type:
        case "relu":
            xs += network.partial_forward_with_activations(batch) 
        case "relu_message_passing":
            xs += network.partial_forward_separated(batch)
        case "pre_relu":
            xs += network.partial_forward_pre_relu(batch) 
        case _:
            xs += network.partial_forward(batch) 
    # xs.append(network.decoder(xs[-1]))
    # xs.append(torch.nn.functional.softmax(xs[-1], dim=-1)) 
    xs = [pyg.utils.to_dense_batch(x, batch.batch)[0] for x in xs]
    xs = [x.to("cpu") for x in xs]
    network = network.to("cpu")
    batch = batch.to("cpu")
    return xs


def plot_power_method_main():
    ###################################################################
    #
    #                   Load config
    #
    ###################################################################
    config = get_config_from_args()
    ###################################################################
    #
    #                   Load model
    #
    ###################################################################
    network_name = config.network.name
    network = build_model(config.network)
    network.load_state_dict(torch.load(f"./models/{config.network.name}", weights_only=True)) 
    # transform = get_transform(config.network)
    ###################################################################
    #
    #                   Load data
    #
    ###################################################################
    loaders = get_data_loaders(config.test_data, config.train, torch.nn.Identity(), seed=17)
    ###################################################################
    #
    #                   Perform and plot power method
    #
    ###################################################################
    dataset_name = "Grid"
    loader = loaders[dataset_name]
    output_filename_prefix = '_'.join([network_name, dataset_name])
    batch = next(iter(loader))
    for i in range(config.plotting.num_samples):
        data = batch.get_example(i)
        x = project_onto_vector(data.x, get_first_singular_vector(network.encoder.weight))
        xs = power_method(data, x, num_iterations=network.num_layers)
        plot_xs_on_graph(data, xs)
        plt.savefig("./figures/" + output_filename_prefix + '_'.join(['power_method', str(i)]) + '.png', dpi=400)
        plt.clf()

def project_top_k_pcs(X: torch.Tensor, *, k: int=2, center: bool = True, return_S: bool = False) -> torch.Tensor:
    """
    Project an :math:`n \\times d` matrix onto its top two principal components.

    Parameters
    ----------
    X : torch.Tensor
        A two-dimensional tensor of shape ``(n, d)``, where *n* is the number of
        samples (rows) and *d* is the dimensionality of each sample (columns).
    center : bool, optional
        If ``True`` (default), subtract the column-wise mean before computing the
        principal components.  Disable if *X* is already zero-mean.

    Returns
    -------
    torch.Tensor
        A tensor of shape ``(n, 2)`` whose columns are the coordinates of *X*
        along the two leading principal components.

    Notes
    -----
    This implementation uses an SVD-based PCA, which is numerically stable and
    efficient for dense matrices.  The right singular vectors of the centered
    data matrix correspond to principal directions in feature space.

    Examples
    --------
    >>> X = torch.randn(100, 20)
    >>> X_proj = project_top2_pcs(X)          # (100, 2)
    """
    if X.ndim != 2:
        raise ValueError(f"Expected a 2-D tensor, got shape {tuple(X.shape)}")

    # Optionally center the data.
    X_centered = X - X.mean(dim=0, keepdim=True) if center else X

    # Compute SVD.  For PCA we only need the right singular vectors (V^T).
    # Using full_matrices=False yields the economy-size decomposition.
    _, S, Vt = torch.linalg.svd(X_centered, full_matrices=False)

    # Take the first two principal directions (d x 2) and project.
    principal_directions = Vt[:k].T        # shape: (d, 2)
    X_proj = X_centered @ principal_directions
    if return_S:
        return X_proj, S
    return X_proj

def compare_gnn_and_power_method_main(matrix: str="adjacency", normalization: str|None=None):
    ###################################################################
    #
    #                   Load config
    #
    ###################################################################
    config = get_config_from_args()
    ###################################################################
    #
    #                   Load model
    #
    ###################################################################
    network_name = config.network.name
    network = build_model(config.network)
    network.load_state_dict(torch.load(f"./models/{config.network.name}", weights_only=True)) 
    ###################################################################
    #
    #                   Load data
    #
    ###################################################################
    transform = get_transform(config.network)
    if "random" in config.network.name.lower():
        transform = pyg.transforms.Compose([
            partial(project_axis_onto_vector, v=get_first_singular_vector(network.encoder.weight)),
            transform
        ])
    loaders = get_data_loaders(config.test_data, config.train, transform, seed=17)
    ###################################################################
    #
    #                  Compare activations to power method
    #
    ###################################################################
    print(config.network.name)
    results_list = []
    for dataset_name, loader in loaders.items():
        batch = next(iter(loader))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        xs_batch = get_activations(network, batch, device, activation_type="pre_relu")
        mask = pyg.utils.to_dense_batch(batch.x, batch.batch)[1].cpu()
        cosine_similarites = []
        for i in range(batch.batch_size):
            xs_network = [x[i][mask[i]] for x in xs_batch]
            if "vn" in network_name.lower():
                xs_network = [remove_virtual_node(x) for x in xs_network]
            data = batch.get_example(i)
            x = xs_network[1]
            # x = remove_virtual_node(data.x) if "vn" in network_name.lower() else data.x 
            # x = project_onto_vector(x, get_first_singular_vector(network.encoder.weight))
            x = project_top_k_pcs(x, k=1)[:,0]
            xs_power_method = power_method(data, x, num_iterations=network.num_layers, matrix=matrix, normalization=normalization)
            cosine_similarites.append([
                F.cosine_similarity(project_top_k_pcs(x1, k=1)[:,0], x2, dim=0).item()
                for x1, x2 in zip(xs_network[1:], xs_power_method)
            ])
        cosine_similarites = torch.Tensor(cosine_similarites)
        mean = torch.mean(cosine_similarites, dim=0)
        std = torch.std(cosine_similarites, dim=0)
        print(f"{dataset_name}")
        print(f"\tMean: {mean}, Std: {std}")
        for i, (mean, std) in enumerate(zip(torch.mean(cosine_similarites, dim=0), torch.std(cosine_similarites, dim=0))):
            results_dict = { "Network": network_name, "Dataset": dataset_name, "Layer": i } 
            results_dict |= { "Mean Cosine Similarity": mean.item(), "STD Cosine Similarity": std.item() } 
            results_dict |= { "Normalization": normalization, "Matrix": matrix }
            results_dict |= { "Note": "Start at Layer 1"}
            results_list.append(results_dict)
    results_df = pd.DataFrame(results_list)
    append_dataframe_to_existing_csv("./CSVs/power_method_comparision_final.csv", results_df)

def center(x: torch.Tensor):
    return x - torch.mean(x)

def compare_gnn_and_layerwise_power_method_main(matrix: str="adjacency", normalization: str|None=None):
    ###################################################################
    #
    #                   Load model
    #
    ###################################################################
    config = get_config_from_args()
    network_name = config.network.name
    network = build_model(config.network)
    network.load_state_dict(torch.load(f"./models/{config.network.name}", weights_only=True)) 
    ###################################################################
    #
    #                   Load data
    #
    ###################################################################
    transform = get_transform(config.network)
    if "random" in config.network.name.lower():
        transform = pyg.transforms.Compose([
            partial(project_axis_onto_vector, v=get_first_singular_vector(network.encoder.weight)),
            transform
        ])
    loaders = get_data_loaders(config.test_data, config.train, transform, seed=17)
    ###################################################################
    #
    #                  Compare activations to power method
    #
    ###################################################################
    print(config.network.name)
    results_list = []
    normalization = None
    for dataset_name, loader in loaders.items():
        batch = next(iter(loader))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if "ppgn" in network_name.lower(): 
            featurization = "diagonal"
            # output_filename_prefix += f"_{featurization}"
            xs_batch = get_activations_ppgn(network, batch, featurization)
        else:
            xs_batch = get_activations(network, batch, device, activation_type="pre_relu")
        mask = pyg.utils.to_dense_batch(batch.x, batch.batch)[1].cpu()
        cosine_similarites = []
        for i in range(batch.batch_size):
            xs_network = [x[i][mask[i]] for x in xs_batch]
            if "vn" in network_name.lower():
                xs_network = [remove_virtual_node(x) for x in xs_network]
            xs_network = [project_top_k_pcs(x, k=1)[:,0] for x in xs_network]
            data = batch.get_example(i)
            # x = project_onto_vector(x, get_first_singular_vector(network.encoder.weight))
            xs_power_method = layerwise_power_method(data, xs_network, matrix, normalization)
            # xs_power_method = [project_top_k_pcs(x, k=1)[:,0] for x in xs_network]
            cosine_similarites.append([
                F.cosine_similarity(center(x1), center(x2), dim=0).item()
                for x1, x2 in zip(xs_network, xs_power_method)
            ])
        cosine_similarites = torch.Tensor(cosine_similarites)
        mean = torch.mean(cosine_similarites, dim=0)
        std = torch.std(cosine_similarites, dim=0)
        print(f"{dataset_name}")
        print(f"\tMean: {mean}, Std: {std}")
        for i, (mean, std) in enumerate(zip(torch.mean(cosine_similarites, dim=0), torch.std(cosine_similarites, dim=0))):
            results_dict = { "Network": network_name, "Dataset": dataset_name, "Layer": i } 
            results_dict |= { "Mean Cosine Similarity": mean.item(), "STD Cosine Similarity": std.item() } 
            results_dict |= { "Matrix": matrix, "Normalization": normalization }
            results_list.append(results_dict)
    results_df = pd.DataFrame(results_list)
    append_dataframe_to_existing_csv("./CSVs/layerwise_power_method_comparision_final.csv", results_df)


def compare_gnn_and_eigenvectors_main():
    ###################################################################
    #
    #                   Load config
    #
    ###################################################################
    config = get_config_from_args()
    ###################################################################
    #
    #                   Load model
    #
    ###################################################################
    network_name = config.network.name
    network = build_model(config.network)
    network.load_state_dict(torch.load(f"./models/{config.network.name}", weights_only=True)) 
    ###################################################################
    #
    #                   Load data
    #
    ###################################################################
    k = 2
    normalization = "rw"
    transform = pyg.transforms.Compose([
        partial(set_eigenvector_features, k=k, normalization=normalization, center=get_first_singular_vector(network.encoder.weight)), 
        get_transform(config.network)
    ])
    loaders = get_data_loaders(config.test_data, config.train, transform, seed=17)
    ###################################################################
    #
    #                   Compare activations to power method
    #
    ###################################################################
    print(config.name)
    results_list = []
    for dataset_name, loader in loaders.items():
        batch = next(iter(loader))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        xs_batch = get_activations(network, batch, device)
        mask = pyg.utils.to_dense_batch(batch.x, batch.batch)[1].cpu()
        cosine_similarites = []
        for i in range(batch.batch_size):
            xs_network = [x[i][mask[i]] for x in xs_batch]
            if "vn" in network_name.lower():
                xs_network = [remove_virtual_node(x) for x in xs_network]
            data = batch.get_example(i)
            eigenvector = get_eigenvector(data, k=k)
            cosine_similarites.append([
                abs(F.cosine_similarity(project_top_k_pcs(x1, k=1)[:,0], eigenvector, dim=0).item()) 
                for x1 in xs_network[1:network.num_layers+1]
            ])
        cosine_similarites = torch.Tensor(cosine_similarites)
        for i, (mean, std) in enumerate(zip(torch.mean(cosine_similarites, dim=0), torch.std(cosine_similarites, dim=0))):
            results_dict = { "Network": network_name, "Dataset": dataset_name, "Layer": i } 
            results_dict |= { "Mean Cosine Similarity": mean.item(), "STD Cosine Similarity": std.item() } 
            results_dict |= { "Eigenvector index": k, "Normalization": normalization}
            results_list.append(results_dict)
        print(f"{dataset_name}")
        print(f"\tMean: {torch.mean(cosine_similarites, dim=0)}, Std: {torch.std(cosine_similarites, dim=0)}")
    results_df = pd.DataFrame(results_list)
    append_dataframe_to_existing_csv("./CSVs/eigenvalue_comparision.csv", results_df)
    

def remove_virtual_node(x: torch.Tensor) -> torch.Tensor:
    return x[:-1]

def get_eigenvector(data: pyg.data.Data, k: int, normalization: str | None = None) -> torch.Tensor:
    A = pyg.utils.to_dense_adj(data.edge_index, edge_attr=get_normalized_adjacency_edge_attr(data, normalization))[0]
    L = torch.eye(A.shape[0]) - A
    return torch.linalg.eig(L).eigenvectors[:,k].float()

def set_eigenvector_features(
    data: pyg.data.Data, 
    k: int, 
    normalization: str | None = None,
    center: torch.Tensor | None = None
) -> torch.Tensor:
    eigenvector = get_eigenvector(data, k, normalization)
    if center is None:
        center = get_first_singular_vector(data.x)
    data.x = 0.01*torch.randn_like(data.x) + torch.outer(eigenvector, center)
    return data

if __name__=="__main__":
    faulthandler.enable()
    # print("GNN vs Power Method")
    # compare_gnn_and_power_method_main()
    
    # print("GNN vs Eigenvector")
    # compare_gnn_and_eigenvectors_main()

    print("GNN vs Layerwise Power Method")
    compare_gnn_and_layerwise_power_method_main(matrix="laplacian")
    compare_gnn_and_layerwise_power_method_main(matrix="adjacency")
    compare_gnn_and_layerwise_power_method_main(matrix="modularity")
    compare_gnn_and_power_method_main(matrix="laplacian")
    compare_gnn_and_power_method_main(matrix="adjacency")
    compare_gnn_and_power_method_main(matrix="modularity")
