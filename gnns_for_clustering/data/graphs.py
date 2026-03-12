from math import ceil, floor, log
from typing import Iterable, List, Literal, Optional

import random
import networkx as nx
import torch
import torch_geometric as pyg
from yacs.config import CfgNode

from ..utils.random import set_all_seeds
from .load_ibm_graphs import load_ibm_graphs

def delete_y(data: pyg.data.Data) -> pyg.data.Data:
    del data.y
    return data

def delete_unnecessary_attrs(data: pyg.data.Data) -> pyg.data.Data:
    for key in data._store.keys():
        if key not in ["edge_index", "x"]:
            delattr(data, key)
    return data

def add_features_to_pyg_data(
    data: pyg.data.Data, 
    features_dimensions: int, 
    feature_type: str
) -> pyg.data.Data:
    num_nodes = data.num_nodes
    if feature_type == "normal":
        x = torch.randn(num_nodes, features_dimensions)
    elif feature_type == "uniform":
        x = torch.rand(num_nodes, features_dimensions)
    elif feature_type == "constant":
        x = torch.ones(num_nodes, features_dimensions)
    elif feature_type == "default": 
        del feature_dimensions, feature_type # unused arguments
        return data
    data.x = x
    return data

def convert_nx_to_pyg(
    nx_graph: nx.Graph, 
    features_dimensions: int,
    feature_type: str,
    ** pyg_attrs
) -> pyg.data.Data:
    pyg_graph = pyg.utils.convert.from_networkx(nx_graph)
    pyg_graph = add_features_to_pyg_data(pyg_graph, features_dimensions, feature_type)
    for key, val in pyg_attrs.items():
        setattr(pyg_graph, key, val)
    return pyg_graph

def generate_pyg_roach_graph(k: int, features_dimensions: int, feature_type: str) -> pyg.data.Data:
    """ Returns the kth roach graph (with 4k vertices) from Guattery and Miller (1998) 
    
    Guattery, S., & Miller, G. L. (1998). On the quality of spectral separators. SIAM Journal on Matrix Analysis and Applications, 19(3), 701-719
    
    """
    G = nx.Graph()
    G.update(nx.path_graph(3*k))
    G.update(nx.relabel_nodes(nx.path_graph(3*k), lambda i: 3*k+i))
    G.add_edges_from([(v, v+3*k) for v in range(k)])
    # G.pos = { i : (i, 0) for i in range(3*k) } | {{ 3*k+i : (i, 1) for i in range(3*k) }}
    y = torch.nn.functional.one_hot(
        torch.repeat_interleave(torch.Tensor([0, 1, 0, 1]).long(), torch.Tensor([k, 2*k, k, 2*k]).long()), 
        num_classes=2
    ).float()
    return convert_nx_to_pyg(G, features_dimensions, feature_type, y=y)

def generate_pyg_tree_cross_path(tree_depth: int, path_length: int, features_dimensions: int, feature_type: str) -> pyg.data.Data:
    """ Returns the kth roach graph (with 4k vertices) from Guattery and Miller (1998) 
    
    Guattery, S., & Miller, G. L. (1998). On the quality of spectral separators. SIAM Journal on Matrix Analysis and Applications, 19(3), 701-719
    
    """
    tree = nx.balanced_tree(r=2, h=tree_depth) # 2 means this is a binary tree
    double_tree = nx.disjoint_union(tree, tree)
    double_tree.add_edge(0, tree.number_of_nodes()) # connect the roots of the trees
    path = nx.path_graph(path_length)
    tree_cross_path = nx.cartesian_product(double_tree, path)
    return convert_nx_to_pyg(tree_cross_path, features_dimensions, feature_type)

def generate_pyg_block_stochastic(
    block_sizes: Iterable[int],
    p: float, # intracluster probability
    q: float, # intercluster probability
    features_dimensions: int,
    feature_type: str
) -> pyg.data.Data:
    """ Generate a block stochastic graph with random features """
    num_clusters = len(block_sizes)
    P = (p-q)*torch.eye(num_clusters) + q*torch.ones(num_clusters, num_clusters)
    edge_index = pyg.utils.random.stochastic_blockmodel_graph(block_sizes, P)
    num_nodes = sum(block_sizes)
    if feature_type == "normal":
        x = torch.randn(num_nodes, features_dimensions)
    elif feature_type == "uniform":
        x = torch.rand(num_nodes, features_dimensions)
    elif feature_type == "constant":
        x = torch.ones(num_nodes, features_dimensions)
    y = torch.nn.functional.one_hot(
        torch.repeat_interleave(torch.arange(num_clusters), block_sizes),
        num_classes=num_clusters
    ).float()
    data = pyg.data.Data(x=x, y=y, edge_index=edge_index)
    return data


def cycle_barbell_graph(m1: int, m2: int):
    """Returns the Barbell Graph: two cycle graphs connected by a path.

    .. plot::

        >>> nx.draw(nx.cycle_barbell_graph(4, 2))

    Parameters
    ----------
    m1 : int
        Size of the left and right barbells, must be greater than 2.

    m2 : int
        Length of the path connecting the barbells.

    Returns
    -------
    G : NetworkX graph
        A barbell graph.

    """
    if m1 < 3:
        raise nx.exception.NetworkXError("Invalid graph description, m1 should be >=2")
    if m2 < 0:
        raise nx.exception.NetworkXError("Invalid graph description, m2 should be >=0")

    # left barbell
    G = nx.cycle_graph(m1)
    path = nx.relabel_nodes(nx.path_graph(m2+2), lambda i: i+m1-1)
    G.update(path)
    cycle = nx.relabel_nodes(nx.cycle_graph(m1), lambda i: i+m1+m2)
    G.update(cycle)
    return G


def path_of_cliques(path_length: int, size_complete_graph: int) -> nx.Graph:
    G = nx.complete_graph(size_complete_graph)
    for _ in range(1, path_length):
        total_vertices = len(G)
        G.add_edge(total_vertices-1, total_vertices)
        G.update(nx.relabel_nodes(nx.complete_graph(size_complete_graph), lambda i:i+total_vertices))
    return G

def path_of_expanders(path_length: int, size_expander: int, degree: int):
    G = nx.random_regular_graph(degree, size_expander)
    total_vertices = size_expander   
    for i in range(1, path_length):
        if i == path_length//2:
            G.add_edge(total_vertices-1, total_vertices)
            total_vertices += 1
        G.update(nx.relabel_nodes(nx.complete_graph(size_expander), lambda i:i+total_vertices-1))
        total_vertices += size_expander-1
    return G

def generate_pyg_cycle_barbell(
    cycle_length: int,
    path_length: int,
    features_dimensions: int,
    feature_type: str
):
    nx_graph = cycle_barbell_graph(cycle_length, path_length)
    y = torch.nn.functional.one_hot(
        torch.tensor([0]*(cycle_length+path_length//2) + [1]*(cycle_length+path_length-path_length//2))
    ).float()
    pyg_graph = convert_nx_to_pyg(nx_graph, features_dimensions, feature_type, y=y)
    return pyg_graph


def generate_pyg_barbell(
    clique_size: int,
    path_length: int,
    features_dimensions: int,
    feature_type: str
):
    nx_graph = nx.barbell_graph(clique_size, path_length)
    y = torch.nn.functional.one_hot(
        torch.tensor([0]*(clique_size+path_length//2) + [1]*(clique_size+path_length-path_length//2))
    ).float()
    pyg_graph = convert_nx_to_pyg(nx_graph, features_dimensions, feature_type, y=y)
    return pyg_graph

def generate_pyg_path_of_cliques(
    num_complete_graphs: int, 
    size_complete_graph: int,
    features_dimensions: int,
    feature_type: str
) -> pyg.data.Data:
    nx_graph = path_of_cliques(num_complete_graphs, size_complete_graph)
    cluster_sizes = torch.Tensor([
        floor(num_complete_graphs/2)*size_complete_graph,
        ceil(num_complete_graphs/2)*size_complete_graph
    ]).long()
    y = torch.nn.functional.one_hot(torch.repeat_interleave(torch.arange(2), cluster_sizes)).float()
    pyg_graph = convert_nx_to_pyg(nx_graph, features_dimensions, feature_type, y=y)
    return pyg_graph

def generate_pyg_ring_of_cliques(
    num_complete_graphs: int, 
    size_complete_graph: int,
    features_dimensions: int,
    feature_type: str
) -> pyg.data.Data:
    nx_graph = nx.ring_of_cliques(num_complete_graphs, size_complete_graph)
    cluster_sizes = torch.Tensor([
        floor(num_complete_graphs/2)*size_complete_graph,
        ceil(num_complete_graphs/2)*size_complete_graph
    ]).long()
    y = torch.nn.functional.one_hot(torch.repeat_interleave(torch.arange(2), cluster_sizes)).float()
    pyg_graph = convert_nx_to_pyg(nx_graph, features_dimensions, feature_type, y=y)
    return pyg_graph

def generate_pyg_grid(
    num_rows: int,
    num_cols: int,
    features_dimensions: int,
    feature_type: str
) -> pyg.data.Data:
    # if num_rows == num_cols:
    #     num_cols -= 1
    num_rows, num_cols = max(num_rows, num_cols), min(num_rows, num_cols)
    y = torch.nn.functional.one_hot(torch.tensor([0]*(num_rows*num_cols//2) + [1]*(num_rows*num_cols - num_rows*num_cols//2))).float()
    nx_graph = nx.grid_2d_graph(num_rows, num_cols)
    pyg_graph = convert_nx_to_pyg(nx_graph, features_dimensions, feature_type, y=y)
    return pyg_graph

def generate_pyg_erdos_renyi_graphs(
    num_nodes: int,
    p: float,
    features_dimensions: int,
    feature_type: str
) -> pyg.data.Data:
    pyg_graph = pyg.utils.random.erdos_renyi_graph(num_nodes, p)
    pyg_graph = add_features_to_pyg_data(pyg_graph, features_dimensions, feature_type)
    return pyg_graph

def block_regular_stochastic_graph(
    sizes: List[int],
    degrees: List[int],
    p: float,
) -> nx.Graph:
    """
    Construct a *block–stochastic* graph whose within-block structure is regular.

    For each block ``i`` we first sample a *degrees[i]*-regular graph on
    ``sizes[i]`` vertices (using the configuration model implemented in
    :pyfunc:`networkx.random_regular_graph`).  We then add *inter-block* edges:
    for every unordered pair of blocks ``(a, b)`` with ``a < b`` and every
    vertex ``u`` in block ``a`` and ``v`` in block ``b``,
    an edge ``{u, v}`` is included independently with probability ``p``.

    Parameters
    ----------
    sizes
        List of block sizes.  Must all be positive.
    degrees
        List of within-block degrees *(same length as ``sizes``)*.
        For each ``i`` we require ``0 < degrees[i] < sizes[i]`` and
        ``sizes[i] * degrees[i]`` to be even.
    p
        Inter-block connection probability in ``[0, 1]``.
    Returns
    -------
    G
        A simple, undirected :pyclass:`networkx.Graph` on ``sum(sizes)``
        vertices labelled ``0 … n − 1`` where ``n = sum(sizes)``.

        * Each vertex has **exactly** ``degrees[i]`` neighbours *inside* its
          own block ``i``.
        * Each unordered pair of vertices from *different* blocks is connected
          independently with probability ``p`` (hence the *expected* additional
          degree contributed by external connections is ``p · (n − sizes[i])``).

    Raises
    ------
    ValueError
        If the inputs violate any feasibility constraint.

    Examples
    --------
    >>> import networkx as nx
    >>> G = block_regular_stochastic_graph([30, 40, 20], [3, 4, 5], p=0.05, seed=42)
    >>> len(G), G.number_of_edges()
    (90, 202)
    >>> # Internal degree check (ignores inter-block edges)
    >>> blocks = [range(0, 30), range(30, 70), range(70, 90)]
    >>> max(
    ...     max(sum((v in blocks[i]) for v in G.neighbors(u)) for u in blocks[i])
    ...     for i in range(3)
    ... )
    5
    """
    # -------- validation --------
    if len(sizes) != len(degrees):
        raise ValueError("sizes and degrees must have the same length.")
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in the interval [0, 1].")

    for i, (n_i, d_i) in enumerate(zip(sizes, degrees)):
        if n_i <= 0:
            raise ValueError(f"sizes[{i}] must be positive.")
        if not (0 < d_i < n_i):
            raise ValueError(f"degrees[{i}] must satisfy 0 < d < sizes[{i}].")
        if (n_i * d_i) % 2 != 0:
            raise ValueError(
                f"sizes[{i}] * degrees[{i}] must be even to form a d-regular graph."
            )

    G = nx.Graph()
    block_nodes: List[List[int]] = []

    # -------- sample within-block regular graphs --------
    node_offset = 0
    for n_i, d_i in zip(sizes, degrees):
        H = nx.random_regular_graph(d_i, n_i)
        # Relabel nodes so blocks occupy consecutive labels.
        mapping = {old: old + node_offset for old in H.nodes}
        H = nx.relabel_nodes(H, mapping)
        G.add_nodes_from(H.nodes)
        G.add_edges_from(H.edges)
        block_nodes.append(list(mapping.values()))
        node_offset += n_i

    # -------- add inter-block edges --------
    for a in range(len(block_nodes)):
        for b in range(a + 1, len(block_nodes)):
            for u in block_nodes[a]:
                # Vectorised sampling for speed: draw once per *line* of Bernoulli(p)
                for v in block_nodes[b]:
                    if random.random() < p:
                        G.add_edge(u, v)

    return G

def build_knn_graph(
    points: torch.Tensor,
    k: int,
    mode: Literal["union", "mutual"] = "union",
) -> nx.Graph:
    """
    Build a symmetrized kNN graph from point embeddings using PyTorch.

    Args:
        points: Tensor of shape (n, d) containing point coordinates.
        k: Number of nearest neighbors per node (excluding self).
        mode:
            - "union": add edge (i, j) if j is among kNN(i) OR i among kNN(j)
            - "mutual": add edge (i, j) only if both conditions hold

    Returns:
        An undirected NetworkX graph with edge attribute 'weight'
        equal to the Euclidean distance.
    """
    if points.ndim != 2:
        raise ValueError(f"points must be 2D (n, d), got shape {points.shape}")

    n = points.size(0)
    if not (1 <= k < n):
        raise ValueError(f"k must satisfy 1 <= k < n, got k={k}, n={n}")

    # Compute pairwise distances (n x n)
    # torch.cdist is numerically stable and efficient
    dists = torch.cdist(points, points, p=2)

    # Exclude self-loops
    dists.fill_diagonal_(float("inf"))

    # Indices of k nearest neighbors for each node
    knn_idx = torch.topk(dists, k=k, largest=False).indices  # (n, k)

    # Convert to Python sets for membership testing
    knn_sets = [set(knn_idx[i].tolist()) for i in range(n)]

    # Build graph
    G = nx.Graph()
    G.add_nodes_from(range(n))

    # Add edges
    for i in range(n):
        for j in knn_sets[i]:
            if mode == "union":
                G.add_edge(i, j, weight=float(dists[i, j]))
            elif mode == "mutual":
                if i in knn_sets[j]:
                    G.add_edge(i, j, weight=float(dists[i, j]))
            else:
                raise ValueError("mode must be 'union' or 'mutual'")

    return G


def generate_pyg_block_expander_graph(
    block_sizes: Iterable[int],
    degrees: List[int], # degree
    p: float, # intercluster probability
    features_dimensions: int,
    feature_type: str
):
    nx_graph = block_regular_stochastic_graph(block_sizes, degrees, p)
    pyg_graph = convert_nx_to_pyg(nx_graph, features_dimensions, feature_type)
    return pyg_graph

def build_knn_graph_torch(
    points: torch.Tensor,
    k: int,
    mode: Literal["union", "mutual"] = "union",
) -> nx.Graph:
    """
    Build a symmetrized kNN graph from point embeddings using PyTorch.

    Args:
        points: Tensor of shape (n, d) containing point coordinates.
        k: Number of nearest neighbors per node (excluding self).
        mode:
            - "union": add edge (i, j) if j is among kNN(i) OR i among kNN(j)
            - "mutual": add edge (i, j) only if both conditions hold

    Returns:
        An undirected NetworkX graph with edge attribute 'weight'
        equal to the Euclidean distance.
    """
    if points.ndim != 2:
        raise ValueError(f"points must be 2D (n, d), got shape {points.shape}")

    n = points.size(0)
    if not (1 <= k < n):
        raise ValueError(f"k must satisfy 1 <= k < n, got k={k}, n={n}")

    # Compute pairwise distances (n x n)
    # torch.cdist is numerically stable and efficient
    dists = torch.cdist(points, points, p=2)

    # Exclude self-loops
    dists.fill_diagonal_(float("inf"))

    # Indices of k nearest neighbors for each node
    knn_idx = torch.topk(dists, k=k, largest=False).indices  # (n, k)

    # Convert to Python sets for membership testing
    knn_sets = [set(knn_idx[i].tolist()) for i in range(n)]

    # Build graph
    G = nx.Graph()
    G.add_nodes_from(range(n))

    # Add edges
    for i in range(n):
        for j in knn_sets[i]:
            if mode == "union":
                G.add_edge(i, j, weight=float(dists[i, j]))
            elif mode == "mutual":
                if i in knn_sets[j]:
                    G.add_edge(i, j, weight=float(dists[i, j]))
            else:
                raise ValueError("mode must be 'union' or 'mutual'")

    return G


def generate_2_gaussian_mixtures(
    block_sizes: Iterable[int],
    dim: int,
    separation: float
) -> torch.tensor:
    offset = torch.zeros(dim)
    offset[0] = separation
    return torch.cat([
        torch.randn(block_sizes[0], dim),
        torch.randn(block_sizes[1], dim) + offset
    ], dim=0)
    

def random_mixture_of_gaussian_graphs_networkx(
    block_sizes: Iterable[int],
    dim: int,
    degree_constant: float,
    separation: float
):
    while True: # loop until find connected graphs
        P = generate_2_gaussian_mixtures(block_sizes, dim, separation)
        graph = build_knn_graph(P, ceil(degree_constant*log(sum(block_sizes)/2)), "mutual")
        if nx.is_connected(graph):
            return graph

def generate_pyg_random_geometric_graphs(
    block_sizes: Iterable[int],
    dim: int,
    degree_constant: float,
    separation: float,
    features_dimensions: int,
    feature_type: str
):
    nx_graph = random_mixture_of_gaussian_graphs_networkx(
        block_sizes,
        dim,
        degree_constant,
        separation
    )
    num_clusters = len(block_sizes)
    y = torch.nn.functional.one_hot(
        torch.repeat_interleave(torch.arange(num_clusters), block_sizes),
        num_classes=num_clusters
    ).float()
    pyg_graph = convert_nx_to_pyg(nx_graph, features_dimensions, feature_type, y=y)
    return pyg_graph

def get_dataset_list(data_config: CfgNode):
    if data_config.type == "BlockStochastic":
        return [
            generate_pyg_block_stochastic(
                block_sizes=torch.randint(
                    data_config.block_size-data_config.block_size_noise,
                    data_config.block_size+data_config.block_size_noise,
                    (data_config.num_blocks, )
                ),
                p=data_config.intracluster_probability,
                q=data_config.intercluster_probability,
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type
            )
            for _ in range(data_config.num_samples)
        ]
    elif data_config.type == "CycleBarbell":
        return [
            generate_pyg_cycle_barbell(
                random.randint(
                    data_config.cycle_length-data_config.cycle_length_noise,
                    data_config.cycle_length+data_config.cycle_length_noise
                ),
                random.randint(
                    data_config.path_length-data_config.path_length_noise,
                    data_config.path_length+data_config.path_length_noise
                ),
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type
            ) for _ in range(data_config.num_samples)
        ]
    elif data_config.type == "Barbell":
        return [
            generate_pyg_barbell(
                random.randint(
                    data_config.clique_size-data_config.clique_size_noise,
                    data_config.clique_size+data_config.clique_size_noise
                ),
                random.randint(
                    data_config.path_length-data_config.path_length_noise,
                    data_config.path_length+data_config.path_length_noise
                ),
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type
            ) for _ in range(data_config.num_samples)
        ]
    elif data_config.type == "PathOfCliques":
        return [
            generate_pyg_path_of_cliques(
                random.randint(
                    data_config.path_length-data_config.path_length_noise,
                    data_config.path_length+data_config.path_length_noise
                ),
                random.randint(
                    data_config.clique_size-data_config.clique_size_noise,
                    data_config.clique_size+data_config.clique_size_noise
                ),            
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type
            ) for _ in range(data_config.num_samples)
        ]
    elif data_config.type == "RingOfCliques":
        return [
            generate_pyg_ring_of_cliques(
                random.randint(
                    data_config.path_length-data_config.path_length_noise,
                    data_config.path_length+data_config.path_length_noise
                ),
                random.randint(
                    data_config.clique_size-data_config.clique_size_noise,
                    data_config.clique_size+data_config.clique_size_noise
                ),            
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type
            ) for _ in range(data_config.num_samples)
        ]
    elif data_config.type == "Grid":
        return [
            generate_pyg_grid(
                random.randint(
                    data_config.side_length-data_config.side_length_noise,
                    data_config.side_length+data_config.side_length_noise
                ),
                random.randint(
                    data_config.side_length-data_config.side_length_noise,
                    data_config.side_length+data_config.side_length_noise
                ),
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type
            ) for _ in range(data_config.num_samples)
        ]
    if data_config.type == "RandomGeometricGraphs":
        return [
            generate_pyg_random_geometric_graphs(
                block_sizes=torch.randint(
                    data_config.block_size-data_config.block_size_noise,
                    data_config.block_size+data_config.block_size_noise,
                    (2, )
                ),
                dim=data_config.dim,
                degree_constant=random.uniform(
                    data_config.degree_constant-data_config.degree_constant_noise,
                    data_config.degree_constant+data_config.degree_constant_noise
                ),
                separation=random.uniform(
                    data_config.separation-data_config.separation_noise,
                    data_config.separation+data_config.separation_noise
                ),
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type
            )
            for _ in range(data_config.num_samples)
        ]
    elif data_config.type == "BlockStochasticRegular":
        return [
            generate_pyg_block_expander_graph(
                block_sizes=torch.randint(
                    data_config.block_size-data_config.block_size_noise,
                    data_config.block_size+data_config.block_size_noise,
                    (data_config.num_blocks, )
                ),
                degrees=2*torch.randint(
                    data_config.degree-data_config.degree_noise,
                    data_config.degree+data_config.degree_noise,
                    (data_config.num_blocks, )
                ),
                p=data_config.intercluster_probability,
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type
            )
            for i in range(data_config.num_samples)
        ]
    elif data_config.type == "Roach":
        return [
            generate_pyg_roach_graph(
                random.randint(
                    data_config.k-data_config.k_noise,
                    data_config.k+data_config.k_noise
                ), 
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type
            ) for i in range(data_config.num_samples)
        ]
    elif data_config.type == "TreeCrossPath":
        return [
            generate_pyg_tree_cross_path(
                random.randint(
                    data_config.tree_depth-data_config.tree_depth_noise,
                    data_config.tree_depth+data_config.tree_depth_noise
                ), 
                random.randint(
                    data_config.path_length-data_config.path_length_noise,
                    data_config.path_length+data_config.path_length_noise
                ),
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type
            ) for _ in range(data_config.num_samples)
        ]
    elif data_config.type.lower() == "cora":
        return [
            delete_y(add_features_to_pyg_data(
                data,
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type 
            ))
            for data in pyg.datasets.Planetoid(root="./data", name="Cora")
        ]
    elif data_config.type.lower() == "citeseer":
        return [
            delete_y(add_features_to_pyg_data(
                data,
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type 
            ))
            for data in pyg.datasets.Planetoid(root="./data", name="CiteSeer")
        ]
    elif data_config.type.lower() == "pubmed":
        return [
            delete_y(add_features_to_pyg_data(
                data,
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type 
            ))
            for data in pyg.datasets.Planetoid(root="./data", name="PubMed")
        ]
    elif data_config.type.lower() == "amazon-pc":
        return [
            delete_y(add_features_to_pyg_data(
                data,
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type 
            ))
            for data in pyg.datasets.Amazon(root="./data", name="Computers")
        ]
    elif data_config.type.lower() == "amazon-photo":
        return [
            delete_y(add_features_to_pyg_data(
                data,
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type 
            ))
            for data in pyg.datasets.Amazon(root="./data", name="Photo")
        ]
    elif data_config.type.lower() == "coauthor-cs":
        return [
            delete_y(add_features_to_pyg_data(
                data,
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type 
            ))
            for data in pyg.datasets.Coauthor(root="./data", name="CS")
        ]
    elif data_config.type.lower() == "coauthor-physics":
        return [
            delete_y(add_features_to_pyg_data(
                data,
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type 
            ))
            for data in pyg.datasets.Coauthor(root="./data", name="Physics")
        ]
    elif data_config.type.lower() == "ibm":
        dataset_name = f"ibm{str(data_config.index).zfill(2)}_unclustered"
        return [
            delete_unnecessary_attrs(add_features_to_pyg_data(
                data,
                features_dimensions=data_config.feature_dimensions,
                feature_type=data_config.feature_type 
            ))
            for data in [data[1] for data in load_ibm_graphs(dataset_name)[1]]
        ]
    
    else:
        raise ValueError(f"Data type {data_config.type} not supported.")
    
def get_data_loaders(data_config: CfgNode, train_config: CfgNode, transform: torch.nn.Module, seed: Optional[int]=None):
    data_config_list = [CfgNode(config_dict) for config_dict in data_config] if isinstance(data_config, list) else [data_config]
    loaders = {}
    for config in data_config_list:
        if seed is not None:
            set_all_seeds(seed=17) # use a fixed random seed for testing data
        dataset = [transform(data) for data in get_dataset_list(config)]
        batch_size = data_config.batch_size if hasattr(data_config, "batch_size") else train_config.batch_size
        loader = pyg.loader.DataLoader(dataset, batch_size=batch_size)
        dataset_name = getattr(config, "name", config.type)
        loaders[dataset_name] = loader
    return loaders

    


    