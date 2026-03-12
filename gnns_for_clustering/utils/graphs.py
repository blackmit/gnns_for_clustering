import copy
import torch
import torch_geometric as pyg
from typing import Literal

def add_complete_edge_index(
    data: pyg.data.Data     
) -> pyg.data.Data:
    data.complete_edge_index = torch.stack(
        torch.meshgrid(
            torch.arange(data.num_nodes),
            torch.arange(data.num_nodes)
        )
    ).flatten(1)
    return data

def add_complete_edge_type(
    data: pyg.data.Data
) -> pyg.data.Data:
    adj = torch.ones(data.num_nodes, data.num_nodes, dtype=torch.long)
    adj[data.edge_index[0], data.edge_index[1]] = 0.0
    data.complete_edge_type = adj.flatten()
    return data 


def add_virtual_node(
    data: pyg.data.Data
) -> pyg.data.Data:
    """ Add a virtual node to a graph
    
    Adapted from the PyG source code: 
        https://pytorch-geometric.readthedocs.io/en/2.4.0/_modules/torch_geometric/transforms/virtual_node.html#VirtualNode
    Unlike PyG function, this adds a new edge index for the virtual node, rather than replacing the original edge index.

    """
    num_nodes, (row, col) = data.num_nodes, data.edge_index
    edge_type = data.get('edge_type', torch.zeros_like(row))

    arange = torch.arange(num_nodes, device=row.device)
    full = row.new_full((num_nodes, ), num_nodes)
    row = torch.cat([row, arange, full], dim=0)
    col = torch.cat([col, full, arange], dim=0)
    edge_index = torch.stack([row, col], dim=0)

    new_type = edge_type.new_full((num_nodes, ), int(edge_type.max()) + 1)
    edge_type = torch.cat([edge_type, new_type, new_type + 1], dim=0)

    old_data = copy.copy(data)
    for key, value in old_data.items():
        if 'edge_index' in key  or 'edge_type' in key:
            continue

        if isinstance(value, torch.Tensor):
            # for all node or edge attributes, 

            dim = old_data.__cat_dim__(key, value)
            size = list(value.size())

            fill_value = None
            if key == 'edge_weight':
                size[dim] = 2 * num_nodes
                fill_value = 1.
            elif key == 'batch':
                size[dim] = 1
                fill_value = int(value[0])
            elif old_data.is_edge_attr(key):
                size[dim] = 2 * num_nodes
                fill_value = 0.
            elif old_data.is_node_attr(key):
                size[dim] = 1
                fill_value = 0.

            if fill_value is not None:
                new_value = value.new_full(size, fill_value)
                data[key] = torch.cat([value, new_value], dim=dim)

    data.vn_edge_index = edge_index
    data.vn_edge_type = edge_type
    data.vn_node_mask = torch.Tensor([True]*data.num_nodes+[False])

    if 'num_nodes' in data:
        data.num_nodes = old_data.num_nodes + 1

    return data


def get_normalized_adjacency_edge_attr(data: pyg.data.Data, normalization: Literal["sym", "rw", None]) -> torch.Tensor:
    """ Given a Pyg graph `data`, return the edge_attr of the normalized adjaceny matrix.

    Adapted from the PyG source code: https://pytorch-geometric.readthedocs.io/en/2.3.1/_modules/torch_geometric/utils/get_laplacian.html
    
    Args:
        data (pyg.data.Data): A Torch Geometric graph
        normalization ("rw" or "sym"): Whether to return the "random walk" ("rw") $D^{-1}A$ 
            or "symmetric" ("sym") $D^{-1/2}AD^{-1/2}$ normalized adjacency matrix
    """
    edge_attr = torch.ones(data.edge_index.size(1), device=data.edge_index.device)
    row, col = data.edge_index[0], data.edge_index[1]
    deg = pyg.utils.scatter(edge_attr, row, 0, dim_size=data.num_nodes, reduce='sum')
    if normalization == "sym":
        deg_inv_sqrt = deg.pow_(-0.5)
        deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0)
        return deg_inv_sqrt[row] * edge_attr * deg_inv_sqrt[col]
    elif normalization == "rw":
        # Compute A_norm = D^{-1} A.
        deg_inv = 1.0 / deg
        deg_inv.masked_fill_(deg_inv == float('inf'), 0)
        return deg_inv[row] * edge_attr
    elif normalization is None:
        return None 
    else:
        raise ValueError("`normalization` must have value 'rw', 'sym', or None.")
