import sys

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch_geometric as pyg

from gnns_for_clustering.data.graphs import get_dataset_list, get_data_loaders
from gnns_for_clustering.loss.modularity import Modularity
from gnns_for_clustering.models.graph_models.model_builder import get_transform
from gnns_for_clustering.utils.configs import load_config_from_file, convert_config_to_dict, get_config_from_args
from gnns_for_clustering.utils.csv import append_dataframe_to_existing_csv


def to_dense_laplacian(edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    adjacency_matrix = pyg.utils.to_dense_adj(edge_index, batch=batch)
    degree_vector = pyg.utils.degree(edge_index[0], num_nodes=len(batch)) 
    degree_vector, _ = pyg.utils.to_dense_batch(degree_vector, batch)
    degree_matrix = torch.diag_embed(degree_vector)
    return degree_matrix - adjacency_matrix
    

def to_dense_modularity(edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    adjacency_matrix = pyg.utils.to_dense_adj(edge_index, batch=batch)
    degree_vector = pyg.utils.degree(edge_index[0], num_nodes=len(batch)).float() 
    degree_vector, _ = pyg.utils.to_dense_batch(degree_vector, batch)
    degree_outer_product = torch.einsum("bn,bN->bnN", degree_vector, degree_vector)
    two_m = edge_index.shape[1]
    return (1/two_m) * (adjacency_matrix - (1/two_m)*degree_outer_product)

def get_modularity_matrix(graph: nx.Graph) -> np.ndarray:
    A = nx.adjacency_matrix(graph).toarray()
    d = np.array([ graph.degree[v] for v in range(len(graph))])
    m = len(graph.edges)
    return (1/(2*m)) * (A - (1/(2*m))*np.outer(d, d))

def pairwise(iterable):
    return zip(iterable[:-1], iterable[1:])

def rayleigh_quotient(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    return x.T @ A @ x

def gradient_descent_step(A: np.ndarray, x: np.ndarray, l: float=1.0) -> np.ndarray:    
    x -= 2*l*torch.einsum("bnN,bN->bn", A, x)
    x = x - torch.mean(x, dim=-1, keepdim=True)
    x = x / torch.norm(x, dim=-1, keepdim=True)
    return x

def gradient_ascent_step(A: np.ndarray, x: np.ndarray, l: float=1.0) -> np.ndarray:    
    x += 2*l*torch.einsum("bnN,bN->bn", A, x)
    # x = x - x.mean()
    x = x / torch.norm(x, dim=-1, keepdim=True)
    return x

def centered_gradient_ascent_step(A: np.ndarray, x: np.ndarray, l: float=1.0) -> np.ndarray:    
    x += 2*l*torch.einsum("bnN,bN->bn", A, x)
    x = x - x.mean()
    x = x / torch.norm(x, dim=-1, keepdim=True)
    return x
    
def centered_power_method_step(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    x = torch.einsum("bnN,bN->bn", A, x)
    x = x -  torch.mean(x, dim=-1, keepdim=True)
    x = x / torch.norm(x, dim=-1, keepdim=True)
    return x

def power_method_step(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    x = torch.einsum("...nN,...N->...n", A, x)
    x = x / torch.norm(x, dim=-1, keepdim=True)
    return x

def power_method_all_steps(A: np.ndarray, x: np.ndarray, num_steps: int) -> np.ndarray:
    xs = [x.clone()]
    for _ in range(num_steps):
        x = power_method_step(A, x)
        xs.append(x.clone())
    return xs

def exponential_power_method_all_steps(A: np.ndarray, x: np.ndarray, num_steps: int) -> np.ndarray:
    xs = [x.clone()]
    steps = [0] + [2**i for i in range(num_steps)]
    for start_step, end_step in pairwise(steps):
        for _ in range(start_step, end_step):
            x = power_method_step(A, x)
        xs.append(x.clone())
    return xs

def centered_power_method_all_steps(A: np.ndarray, x: np.ndarray, num_steps: int) -> np.ndarray:
    xs = [x.clone()]
    for _ in range(num_steps):
        x = centered_power_method_step(A, x)
        xs.append(x.clone())
    return xs

def exponential_centered_power_method_all_steps(A: np.ndarray, x: np.ndarray, num_steps: int) -> np.ndarray:
    xs = [x.clone()]
    steps = [0] + [2**i for i in range(num_steps)]
    for start_step, end_step in pairwise(steps):
        for _ in range(start_step, end_step):
            x = centered_power_method_step(A, x)
        xs.append(x.clone())
    return xs

def gradient_descent_all_steps(A: np.ndarray, x: np.ndarray, num_steps: int, l: float=0.1) -> np.ndarray:
    xs = [x.clone()]
    for _ in range(num_steps):
        x = gradient_descent_step(A, x, l)
        xs.append(x.clone())
    return xs

def exponential_gradient_descent_all_steps(A: np.ndarray, x: np.ndarray, num_steps: int, l: float=0.1) -> np.ndarray:
    xs = [x.clone()]
    steps = [0] + [2**i for i in range(num_steps)]
    for start_step, end_step in pairwise(steps):
        for _ in range(start_step, end_step):
            x = gradient_descent_step(A, x, l)
        xs.append(x.clone())
    return xs

def gradient_ascent_all_steps(A: np.ndarray, x: np.ndarray, num_steps: int, l: float=0.1) -> np.ndarray:
    xs = [x.clone()]
    for _ in range(num_steps):
        x = gradient_ascent_step(A, x, l)
        xs.append(x.clone())
    return xs

def exponential_gradient_ascent_all_steps(A: np.ndarray, x: np.ndarray, num_steps: int, l: float=0.1) -> np.ndarray:
    xs = [x.clone()]
    steps = [0] + [2**i for i in range(num_steps)]
    for start_step, end_step in pairwise(steps):
        for _ in range(start_step, end_step):
            x = gradient_ascent_step(A, x, l)
        xs.append(x.clone())
    return xs

def centered_gradient_ascent_all_steps(A: np.ndarray, x: np.ndarray, num_steps: int, l: float=0.1) -> np.ndarray:
    xs = [x.clone()]
    for _ in range(num_steps):
        x = centered_gradient_ascent_step(A, x, l)
        xs.append(x.clone())
    return xs

def exponential_centered_gradient_ascent_all_steps(A: np.ndarray, x: np.ndarray, num_steps: int, l: float=0.1) -> np.ndarray:
    xs = [x.clone()]
    steps = [0] + [2**i for i in range(num_steps)]
    for start_step, end_step in pairwise(steps):
        for _ in range(start_step, end_step):
            x = centered_gradient_ascent_step(A, x, l)
        xs.append(x.clone())
    return xs

def modularity_from_vector(G: nx.Graph, x: np.ndarray):
    m = np.median(x)
    C1 = np.where(x >= m)[0]
    C2 = np.where(x < m)[0]
    return nx.community.modularity(G=G, communities=[C1, C2])

def best_modularity_from_vector(data: pyg.data.Data, x: torch.Tensor):
    modularity_function = Modularity(reduction="sum")
    best_modularity = float("-inf")
    for m in torch.unique(x, sorted=True)[1:-1]:
        y = (x>=m).long()
        y = torch.nn.functional.one_hot(y, num_classes=2) 
        modularity = modularity_function(y, data)
        if modularity > best_modularity:
            best_modularity = modularity
    return best_modularity


if __name__=="__main__":
    from functools import partial
    config = get_config_from_args()
    transform = get_transform(None)
    loaders = get_data_loaders(config.test_data, config.train, transform, seed=17)
    algorithms = [
        (to_dense_modularity, centered_power_method_all_steps, "Modularity Centered-Power-Method"),
        (pyg.utils.to_dense_adj, centered_power_method_all_steps, "Adjacency Centered-Power-Method"),
        (to_dense_modularity, exponential_centered_power_method_all_steps, "Modularity Centered-Exponential-Power-Method"),
        (pyg.utils.to_dense_adj, exponential_centered_power_method_all_steps, "Adjacency Centered-Exponential-Power-Method"),
    ] # + [
    #     (to_dense_laplacian, partial(gradient_descent_all_steps, l=lr), f"Laplacian Gradient-Descent {lr}")
    #     for lr in torch.arange(0.025, 1, 0.025)
    # ] + [
    #     (to_dense_modularity, partial(gradient_ascent_all_steps, l=lr), f"Modularity Gradient-Ascent {lr}")
    #     for lr in torch.arange(0.025, 1, 0.025)
    # ] + [
    #     (pyg.utils.to_dense_adj, partial(gradient_ascent_all_steps, l=lr), f"Adjacency Gradient-Ascent {lr}")
    #     for lr in torch.arange(0.025, 1, 0.025)
    # ] + 
    # algorithms = [
    #     (to_dense_laplacian, partial(exponential_gradient_descent_all_steps, l=lr), f"Laplacian Exponential-Gradient-Descent {lr}")
    #     for lr in torch.arange(0.3, 1, 0.025)
    # ] + [
    #     (to_dense_modularity, partial(exponential_gradient_ascent_all_steps, l=lr), f"Modularity Exponential-Gradient-Ascent {lr}")
    #     for lr in torch.arange(0.025, 1, 0.025)
    # ] + [
    #     (pyg.utils.to_dense_adj, partial(exponential_gradient_ascent_all_steps, l=lr), f"Adjacency Exponential-Gradient-Ascent {lr}")
    #     for lr in torch.arange(0.025, 1, 0.025)
    # ]
    for matrix_algorithm, opt_alg, algorithm_name in algorithms:
        for dataset_name, loader in loaders.items():
            modularities_per_layer = torch.zeros(config.network.num_layers+1)
            for batch in loader:
                batch = batch.to("cuda")
                A = matrix_algorithm(batch.edge_index, batch.batch)
                x, masks = pyg.utils.to_dense_batch(batch.x, batch.batch)
                x = x[:,:,0] # pick the first dimension
                xs_per_step = opt_alg(A, x, num_steps=config.network.num_layers)
                batch = batch.to("cpu")
                masks = masks.to("cpu")
                xs_per_step = [x.to("cpu") for x in xs_per_step]
                for step_idx, xs in enumerate(xs_per_step):
                    total_modularity = []
                    for i, (mask, x) in enumerate(zip(masks, xs)):
                        data = batch.get_example(i)
                        x = x[mask]
                        total_modularity.append(best_modularity_from_vector(data, x))
                    modularities_per_layer[step_idx] += sum(total_modularity)
            mean_modularities_per_layer = modularities_per_layer / len(loader.dataset)
            matrix, algorithm, lr = algorithm_name.split(' ')[0], algorithm_name.split(' ')[1], (algorithm_name.split(' ')[2] if len(algorithm_name.split(' '))==3 else "NA")
            stats = [{
                "Algorithm": algorithm,
                "Matrix": matrix,
                "Dataset": dataset_name,
                "LR": lr,
                "Layer": i,
                "Modularity": modularity.item()
            } for i, modularity in enumerate(mean_modularities_per_layer)]
            df = pd.DataFrame(stats)
            append_dataframe_to_existing_csv("CSVs/optimization_benchmark.csv", df)

                


