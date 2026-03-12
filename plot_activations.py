import matplotlib as mpl
import matplotlib.pyplot as plt 
import networkx as nx
import numpy as np
import os
from sklearn.decomposition import SparsePCA
import sys
import torch
import torch_geometric as pyg
import torch_geometric.transforms as T
from tqdm import tqdm
from typing import Optional, Any
import wandb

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
from gnns_for_clustering.utils.configs import get_config_from_args
from gnns_for_clustering.utils.graphs import add_complete_edge_index, add_complete_edge_type, add_virtual_node

def get_multiplicative_color(xy: np.ndarray) -> np.ndarray:
    cmap = mpl.cm.bwr
    x, y = xy
    color1 = np.array(cmap((1-x)/2 + 0.5))
    color2 = np.array(cmap(0.5 - (1-y)/2))
    color = (color1)*(color2)
    return color

def get_color_matrix() -> np.ndarray:
    A = np.stack(np.meshgrid(
        np.arange(0, 1, 0.01),
        np.arange(1, 0,-0.01)
    ),axis=2)
    return np.apply_along_axis(get_multiplicative_color, axis=-1, arr=A)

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

    # Take the first two principal directions (d x 2) 
    principal_directions = Vt[:k].T        # shape: (d, 2)
    # Heuristic canonicalization to (mostly) avoid sign ambiguities
    col_sum_sign = torch.sign(torch.sum(principal_directions, dim=0))
    principal_directions = col_sum_sign * principal_directions
    # Project onto principal directions
    X_proj = X_centered @ principal_directions
    if return_S:
        return X_proj, S
    return X_proj

def get_top_k_pcs(X: torch.Tensor, *, k: int=2, center: bool = True, return_S: bool = False) -> torch.Tensor:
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

    # Take the first two principal directions (d x 2) 
    principal_directions = Vt[:k].T        # shape: (d, 2)
    # Heuristic canonicalization to (mostly) avoid sign ambiguities
    col_sum_sign = torch.sign(torch.sum(principal_directions, dim=0))
    principal_directions = col_sum_sign * principal_directions
    return principal_directions


def project_top_k_sparse_pcs(X: torch.Tensor, *, k: int=2, center: bool = False, return_S: bool = False) -> torch.Tensor:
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

    sparse_pca = SparsePCA(n_components=2).fit(X)

    # Take the first two principal directions (d x 2) and project.
    X_proj = sparse_pca.transform(X_centered)
    return X_proj

def get_grid_pos(graph: nx.Graph):
    corners = sorted([node for node, degree in graph.degree() if degree==2])
    side_length = corners[1]+1
    pos = { node: (node//side_length, node%side_length) for node in graph.nodes() }
    return pos

def get_axes(num_rows: int, num_cols: int, activation_type: str | None=None):
    _, axes = plt.subplots(num_rows, num_cols, figsize=(2*num_cols+0.25, 2*num_rows))
    match activation_type:
        case "relu":
            names = ["Input", "Encoder"] \
            + [
                layer_name
                for i in range(1, (num_cols-4)//2+1)
                for layer_name in (f"Layer {i}", f"Layer {i} Activation")
            ]  \
            + ["Decoder"] + ["Sigmoid"] + [""]
        case "relu_message_passing":
            names = ["Input", "Encoder"] \
            + [
                layer_name
                for i in range(1, (num_cols-4)//3+1)
                for layer_name in (f"Layer {i} MP", f"Layer {i} MP+VN", f"Layer {i} ReLU")
            ]  \
            + ["Decoder"] + ["Sigmoid"] + [""]
        case _:
            names = ["Input", "Encoder"] + [f"Layer {i}" for i in range(1, num_cols-5+1)] + ["Decoder"] + ["Sigmoid"] +["Colorbar"]
    for axes_row in ([axes] if num_rows==1 else axes):
        for ax, name in zip(axes_row, names): 
            ax.set_title(name)
    return axes


def plot_activations_probes(
    xs: list[torch.Tensor], 
    axes: Any | None = None,
    num_pcs: int = 2,
    activation_type: str="relu"       
):
    if axes is None:
        axes = get_axes(1, len(xs))
    # colors = xs[-1] 
    # if colors.shape[1] == 2:
    #     colors = colors[:,0]
    # if "vn" in network_name.lower():
    #     colors = colors[:-1]
    for x, ax in zip(xs, axes):
        if "vn" in network_name.lower():
            x = x[:-1]
        if x.shape[1] > num_pcs:
            center = not((activation_type is None and "layer" in ax.title._text.lower()) \
                or (activation_type == "relu" and "activation" in ax.title._text.lower()))
            x = project_top_k_pcs(x, k=num_pcs, center=center)
        colors = x.numpy()
        colors = colors
        colors_min = colors.min(axis=0, keepdims=True)
        colors_max = colors.max(axis=0,  keepdims=True)
        colors = (colors - colors_min) / (colors_max - colors_min + 0.01)
        if x.dim() > 1 and colors.shape[1] == 2:
            colors = np.apply_along_axis(get_multiplicative_color, axis=-1, arr=colors)
        if num_pcs == 3:
            # if 3 dimensions, update the axis to 3d
            fig = plt.gcf()
            num_rows, num_cols, start, _ = ax.get_subplotspec().get_geometry()
            ax.remove()
            ax = fig.add_subplot(num_rows, num_cols, start+1, projection="3d")
        ax.scatter(*x.T.detach().numpy(), c=colors)
        ax.axis('equal')
        ax.set_xticks([])
        ax.set_yticks([])
    ax = axes[-1]
    ax.matshow(get_color_matrix())
    ax.set_xlabel("Principal Component 1", wrap=True)
    ax.set_ylabel("Principal Component 2", wrap=True)

def plot_activations_pca(
    xs: list[torch.Tensor], 
    axes: Any | None = None,
    num_pcs: int = 2,
    activation_type: str="relu"
):
    if axes is None:
        axes = get_axes(1, len(xs))
    # colors = xs[-1] 
    # if colors.shape[1] == 2:
    #     colors = colors[:,0]
    # if "vn" in network_name.lower():
    #     colors = colors[:-1]
    for x, ax in zip(xs, axes):
        if "vn" in network_name.lower():
            x = x[:-1]
        if x.shape[1] > num_pcs:
            center = not((activation_type is None and "layer" in ax.title._text.lower()) \
                or (activation_type == "relu" and "activation" in ax.title._text.lower()))
            x = project_top_k_pcs(x, k=num_pcs, center=center)
        colors = x.numpy()
        colors = colors
        colors_min = colors.min(axis=0, keepdims=True)
        colors_max = colors.max(axis=0,  keepdims=True)
        colors = (colors - colors_min) / (colors_max - colors_min + 0.01)
        if x.dim() > 1 and colors.shape[1] == 2:
            colors = np.apply_along_axis(get_multiplicative_color, axis=-1, arr=colors)
        if num_pcs == 3:
            # if 3 dimensions, update the axis to 3d
            fig = plt.gcf()
            num_rows, num_cols, start, _ = ax.get_subplotspec().get_geometry()
            ax.remove()
            ax = fig.add_subplot(num_rows, num_cols, start+1, projection="3d")
        ax.scatter(*x.T.detach().numpy(), c=colors)
        ax.axis('equal')
        ax.set_xticks([])
        ax.set_yticks([])
    ax = axes[-1]
    ax.matshow(get_color_matrix())
    ax.set_xlabel("Principal Component 1", wrap=True)
    ax.set_ylabel("Principal Component 2", wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_activations_on_graph(
    data: pyg.data.Data,
    xs: list[torch.Tensor],
    axes: Any | None = None,
    num_pcs: int=2,
    activation_type: str="relu"
):
    if axes is None:
        axes = get_axes(1, len(xs))
    graph = pyg.utils.convert.to_networkx(data, to_undirected=True)
    isolated_nodes = list(nx.isolates(graph))
    mask = torch.ones(len(graph), dtype=bool); mask[isolated_nodes] = False
    graph.remove_nodes_from(isolated_nodes) 
    if "grid" in dataset_name.lower():
        pos = get_grid_pos(graph)
    else:
        pos = nx.kamada_kawai_layout(graph)
    for x, ax in zip(xs, axes):
    # for x, ax in zip(xs[:-1]+[xs[-1][:,0]], axes):
        x = x[mask]
        if x.dim() > 1 and x.shape[1] > num_pcs:
            center = not((activation_type is None and "layer" in ax.title._text.lower()) \
                or (activation_type == "relu" and "activation" in ax.title._text.lower()))
            colors = project_top_k_pcs(x, k=num_pcs, center=center).numpy()
        else:
            colors = x.numpy()
        # colors = colors[mask]
        colors_min = colors.min(axis=0, keepdims=True)
        colors_max = colors.max(axis=0,  keepdims=True)
        colors = (colors - colors_min) / (colors_max - colors_min + 0.01)
        if x.dim() > 1 and colors.shape[1] == 2:
            colors = np.apply_along_axis(get_multiplicative_color, axis=-1, arr=colors)
        plot_probabilities(graph, colors, removed_isolated_nodes=True, pos=pos, ax=ax)
    ax = axes[-1]
    ax.matshow(get_color_matrix())
    ax.set_xlabel("Principal Component 1", wrap=True)
    ax.set_ylabel("Principal Component 2", wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])

def plot_variances(xs: list[torch.Tensor], axes: Any | None = None):
    if axes is None:
        axes = get_axes(1, len(xs))
    for x, ax in zip(xs, axes):
        center = not((activation_type is None and "layer" in ax.title._text.lower()) \
            or (activation_type == "relu" and "activation" in ax.title._text.lower()))
        _, S = project_top_k_pcs(x, k=2, center=center, return_S=True)
        S = torch.square(S)
        S = S / torch.sum(S)
        ax.scatter(range(len(S)), S, color="#0000CC")
        ax.set_yticks(np.linspace(0.0, 1.0, 5))
        # ax.set_yscale("symlog")
    axes[-1].axis("off")
    
def plot_activations_and_variances(xs: list[torch.Tensor]):
    axes = get_axes(2, len(xs))
    plot_activations_pca(xs, axes[0])
    axes[1,0].set_ylabel("Explained Variance")
    plot_variances(xs, axes[1])

def plot_activations_pca_variances_graphs(
    data: pyg.data.Data, 
    xs: list[torch.Tensor],
    num_pcs: int=2,
    activation_type: str | None = None
):
    axes = get_axes(4, len(xs)+1, activation_type)
    axes[0,0].set_ylabel("Hidden Features", wrap=True)
    plot_activations_matrix(xs, axes[0], num_pcs)
    axes[1,0].set_ylabel("PCA Embedding\n of Hidden Features", wrap=True)
    plot_activations_pca(xs, axes[1], num_pcs, activation_type)
    axes[2,0].set_ylabel("PCA Embedding\n of Hidden Features", wrap=True)
    plot_activations_on_graph(data, xs, axes[2], num_pcs, activation_type)
    axes[3,0].set_ylabel("Explained Variance", wrap=True)
    plot_variances(xs, axes[3])
    for axes_row in axes[1:]:
        for ax in axes_row:
            ax.set_title("")
    plt.gcf().align_labels()

def plot_pcs_variances_graphs(
    data: pyg.data.Data, 
    xs: list[torch.Tensor],
    num_pcs: int=2,
    activation_type: str | None = None
):
    axes = get_axes(3, len(xs), activation_type)
    axes[0,0].set_ylabel("Principal Components")
    plot_activations_pca(xs, axes[0], num_pcs)
    axes[1,0].set_ylabel("Principal Components")
    plot_activations_on_graph(data, xs, axes[1], num_pcs)
    axes[2,0].set_ylabel("Explained Variance")
    plot_variances(xs, axes[2])
    for axes_row in axes[1:]:
        for ax in axes_row:
            ax.set_title("")

def plot_activations_and_graphs(
    data: pyg.data.Data, 
    xs: list[torch.Tensor],
    num_pcs: int=2,
    activation_type: str | None=None
):
    axes = get_axes(2, len(xs), activation_type)
    plot_activations_pca(xs, axes[0], num_pcs)
    plot_activations_on_graph(data, xs, axes[1], num_pcs)

def plot_dirichlet_energies(data: pyg.data.Data, xs: list[torch.Tensor]):
    dirichlet_energy = DirichletEnergy(reduction="mean")
    dirichlet_energies = [dirichlet_energy(x, data.edge_index) for x in xs]
    plt.plot(range(len(xs)), dirichlet_energies)
    plt.ylabel("Average Dirichlet Energy")
    plt.xlabel("Networks")

def plot_activations_matrix(xs: list[torch.Tensor], axes: any=None, activation_type: str | None=None):
    if axes is None:
        axes = get_axes(1, len(xs), activation_type)
    for ax, x in zip(axes, xs):
        if "vn" in network_name.lower():
            x = x[:-1]
        mat = ax.matshow(x, cmap=mpl.cm.Blues)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = axes[-1]
    fig = plt.gcf()
    fig.colorbar(mat, cax=ax, orientation="vertical")
    ax.set_xticks([])
    ax.set_yticks([])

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
    xs = [batch.x]
    match activation_type:
        case "relu":
            xs += network.partial_forward_with_activations(batch) 
        case "relu_message_passing":
            print("relu message passing")
            xs += network.partial_forward_separated(batch)
        case _:
            xs += network.partial_forward(batch) 
    xs.append(network.decoder(xs[-1]))
    xs.append(torch.nn.functional.softmax(xs[-1], dim=-1)) 
    xs = [pyg.utils.to_dense_batch(x, batch.batch)[0] for x in xs]
    xs = [x.to("cpu") for x in xs]
    network = network.to("cpu")
    batch = batch.to("cpu")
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

@torch.no_grad()
def set_relational_weights_to_zero(network: torch.nn.Module, s: slice):
    for layer in network.modules():
        if isinstance(layer, pyg.nn.conv.RGCNConv):
            layer.weight[s] = 0

def print_network_weights_svd(network: torch.nn.Module):
    for layer in network.modules():
        if hasattr(layer, "weight") and layer.weight is not None:
            weight = layer.weight
            print(layer.__class__.__name__)
            print(f"V={torch.linalg.svd(weight).Vh}")
            print(f"S={torch.linalg.svd(weight).S}")
            print(f"U={torch.linalg.svd(weight).U}")
            print()

def print_network_weights(network: torch.nn.Module):
    for layer in network.modules():
        if hasattr(layer, "weight") and layer.weight is not None:
            print(layer.weight)
            
def set_virtual_node_weights_to_zero(network: torch.nn.Module):
    """ Set the weights in a relational GCN corresponding to the virtual node to 0 """
    set_relational_weights_to_zero(network, s=slice(1, 3))

def set_message_passing_weights_to_zero(network: torch.nn.Module):
    """ Set the weights in a relational GCN corresponding to message passing to 0 """
    set_relational_weights_to_zero(network, s=0)

def get_message_passing_weights(layer: torch.nn.Module):
    return layer.weight[0]

def compare_activations_and_weights(
    network: torch.nn.Module,
    batch: pyg.data.Data,
    device: str="cpu",
    activation_type: str | None = None
) -> torch.Tensor:
    xs = get_activations(network, batch, device, activation_type)
    masks = pyg.utils.to_dense_batch(batch.x, batch.batch)[1].cpu()
    for xs_layer, layer in zip(xs[1:], filter(lambda layer: hasattr(layer, "weight"), network.layers)):
        for x, mask in zip(xs_layer, masks):
            pcs = get_top_k_pcs(x[mask][:-1], k=2, center=False)
            weight = get_message_passing_weights(layer)
            transformed_pcs = weight@pcs
            print(torch.nn.functional.cosine_similarity(transformed_pcs[:,0], transformed_pcs[:,1], dim=0))
    print()



if __name__=="__main__":
    ###################################################################
    #
    #                   Load model
    #
    ###################################################################
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = get_config_from_args()
    print(config)
    network_name = config.network.name
    network = build_model(config.network)
    network.load_state_dict(torch.load(f"./models/{config.network.name}", weights_only=True)) 
    
    which_weights = None
    activation_type = ""
    match which_weights:
        case "message_passing":
            set_virtual_node_weights_to_zero(network)        
        case "virtual_node":
            set_message_passing_weights_to_zero(network)
    transform = get_transform(config.network)
    num_pcs = config.network.out_channels
    ###################################################################
    #
    #                   Load data
    #
    ###################################################################
    loaders = get_data_loaders(config.test_data, config.train, transform, seed=17)
    ###################################################################
    #
    #                   Plot activation
    #
    ###################################################################
    directory_name = f"./figures/{config.name}/"
    os.makedirs(directory_name, exist_ok=True)
    for dataset_name, loader in loaders.items():
        network.zero_grad()
        output_filename_prefix = '_'.join(
            [dataset_name] 
              + ([which_weights] if which_weights is not None else [])
        )
        batch = next(iter(loader))
        if "ppgn" in network_name.lower(): 
            featurization = "diagonal"
            output_filename_prefix += f"_{featurization}"
            xs = get_activations_ppgn(network, batch, featurization)
        else:
            xs = get_activations(network, batch, device, activation_type)
            if activation_type is not None:
                output_filename_prefix += f"_{activation_type}"
        dirichlet_energy = DirichletEnergy()
        mask = pyg.utils.to_dense_batch(batch.x, batch.batch)[1].cpu()
        ()
        for i in range(config.plotting.num_samples):
            xs_copy = [x[i][mask[i]] for x in xs]
            data = batch.get_example(i)
            plot_activations_pca_variances_graphs(data, xs_copy, num_pcs, activation_type)
            plt.tight_layout()
            plt.savefig(directory_name + '_'.join([output_filename_prefix, "activations_pca_graph_variances", str(i)]) + ".png", dpi=400)
            # plt.show()
            plt.clf()
            # plot_dirichlet_energies(data, xs_copy[1:-2])
            # plt.savefig("./figures/" + '_'.join([network_name, dataset_name, f"dirichlet_energy", str(i)]) + ".png", dpi=400)
            # plt.show()
            # plt.clf()
            # plot_activations_matrix(xs_copy, activation_type)
            # plt.savefig(directory_name + '_'.join([output_filename_prefix, "activation_matrix", str(i)]) + ".png", dpi=400)
            # plt.show()
            plt.clf()
    # device = "cuda" if torch.cuda.is_available() else "cpu"
    # config = get_config_from_args()
    # network_name = config.network.name
    # network = build_model(config.network)
    # network.load_state_dict(torch.load(f"./models/{config.network.name}", weights_only=True)) 
    
    # which_weights = None
    # activation_type = ""
    # match which_weights:
    #     case "message_passing":
    #         set_virtual_node_weights_to_zero(network)        
    #     case "virtual_node":
    #         set_message_passing_weights_to_zero(network)
    # transform = get_transform(config.network)
    # num_pcs = config.network.out_channels
    # ###################################################################
    # #
    # #                   Load data
    # #
    # ###################################################################
    # loaders = get_data_loaders(config.test_data, config.train, transform, seed=17)
    # for dataset_name, loader in loaders.items():
    #     network.zero_grad()
    #     output_filename_prefix = '_'.join(
    #         [dataset_name] 
    #           + ([which_weights] if which_weights is not None else [])
    #     )
    #     batch = next(iter(loader))
    #     compare_activations_and_weights(network, batch, device)
