from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import re
import sys 
import pathlib
from pathlib import Path
import pickle

import numpy as np
from omegaconf import OmegaConf
import pickle
import torch
from torch_geometric.data import Data

def load_and_parse_graph(path):
    """Loads Data object from pickle file"""

    graph = open_pickle(path) # networkx graph or pytorch geometric
    assert isinstance(graph, Data), "Pickle file must contain pytorch-geometric Data object; networkx is deprecated"
    assert (graph.edge_index.shape[1] % 2 == 0) and (len(graph.edge_attr) % 2 == 0), "graph edges must be undirected"
    # enforce 1D tensor for some keys
    for key in ["is_macros", "is_ports"]:
        if key in graph and len(graph[key].shape) > 1:
            graph[key] = torch.flatten(graph[key]).bool() # TODO remove autoconversions to avoid bugs
    return graph

def load_ibm_graphs(dataset_name, augment = False, train_data_limit = None, val_data_limit = None, noisy_placement_format = None, edge_dist_format = None):
    """
    Load graph data with optional noisy layouts and pre-computed edge distances.
    
    Args:
        dataset_name: Name of the dataset
        augment: Whether to augment data
        train_data_limit: Limit on training samples
        val_data_limit: Limit on validation samples
        noisy_placement_format: Optional format string for noisy placement files (e.g., "noisy_output*.pickle").
                               If provided, loads noisy layouts as x_noisy in addition to clean layouts.
                               Returns tuples of (x_clean, x_noisy, cond) instead of (x_clean, cond).
        edge_dist_format: Optional format string for pre-computed edge distance files (e.g., "edge_dist*.pickle").
                          If provided, loads edge distances and attaches them to cond.edge_dist_gt.
    """
    dataset_sizes = { # name: (train size, val size, chip width, chip height, scale)
    }
    dataset_path = os.path.join(f"data/{dataset_name}")
    if os.path.exists(dataset_path):
        if dataset_name in dataset_sizes:
            TRAIN_SIZE, VAL_SIZE, chip_width, chip_height, scale = dataset_sizes[dataset_name]
        else:
            return load_graph_data_with_config(
                dataset_name, 
                train_data_limit=train_data_limit, 
                val_data_limit=val_data_limit,
                noisy_placement_format=noisy_placement_format,
                edge_dist_format=edge_dist_format
            )
        if train_data_limit is None or train_data_limit == "none":
            train_data_limit = TRAIN_SIZE
        if val_data_limit is None or val_data_limit == "none":
            val_data_limit = VAL_SIZE
        assert train_data_limit <= TRAIN_SIZE and val_data_limit <= VAL_SIZE, "data limits invalid"
        train_set = []
        val_set = []
        missing_data = 0
        for i in range(TRAIN_SIZE + VAL_SIZE):
            if not (i<train_data_limit or (i>=TRAIN_SIZE and i-TRAIN_SIZE<val_data_limit)):
                continue
            cond_path = os.path.join(dataset_path, f"graph{i}.pickle")
            x_path = os.path.join(dataset_path, f"output{i}.pickle")
            if not (os.path.exists(cond_path) and os.path.exists(dataset_path)):
                missing_data += 1
                if missing_data <= 5:
                    print(f"WARNING: {i} of dataset not found in {dataset_path}")
                if missing_data == 5:
                    print(f"Suppressing missing data warnings...")
                continue
            cond = load_and_parse_graph(cond_path)
            x = open_pickle(x_path)
            x, cond = preprocess_graph(x, cond, (chip_width, chip_height), scale)
            if i<TRAIN_SIZE:
                train_set.append((x, cond))
            else:
                val_set.append((x, cond))
        if missing_data > 0:
            print(f"WARNING: total of {missing_data} samples not found. Continuing...")
    else:
        try:
            return load_synthetic_graph_data(dataset_name, train_data_limit, val_data_limit, noisy_placement_format=noisy_placement_format, edge_dist_format=edge_dist_format)
        except NotImplementedError:
            raise
    return train_set, val_set

def preprocess_graph(x, cond, chip_size, scale = 1, chip_offset = (0, 0)):
    # x: numpy float64 array with shape (V, 2) describing 2D position on canvas
    # cond.x: torch float32 tensor (V, 2) describing instance sizes
    # cond.edge_attr: torch float64 tensor (E, 4)
    # chip_size: tuple of length 2; size of canvas in um
    # chip_size: tuple of length 2; bottom left corner coordinates in um

    chip_size = torch.tensor(chip_size, dtype = torch.float32).view(1, 2)
    chip_offset = torch.tensor(chip_offset, dtype = torch.float32).view(1, 2)

    # Store chip_size in cond for later use (e.g., chip_size conditioning)
    # Store as [W, H] tuple (not tensor) for compatibility with existing code
    cond.chip_size = chip_size.squeeze(0).tolist()  # [W, H] in micrometers

    # normalizes input data
    cond.x = 2 * (cond.x / chip_size)
    cond.edge_attr = cond.edge_attr.float() 
    
    # scale edge_attr with canvas size
    cond.edge_attr[:,:2] = 2 * (cond.edge_attr[:,:2] / chip_size)
    cond.edge_attr[:,2:4] = 2 * (cond.edge_attr[:,2:4] / chip_size)

    # normalize placement data TODO fix torch.tensor warnings
    x = (torch.tensor(x, dtype=torch.float32) - chip_offset)/scale
    x = 2 * (x / chip_size) - 1
    
    # use center of instance as coordinate point and reference for terminal
    x = x + cond.x/2
    u_shape = cond.x[cond.edge_index[0,:]]
    v_shape = cond.x[cond.edge_index[1,:]]
    cond.edge_attr[:,:2] = cond.edge_attr[:,:2] - u_shape/2
    cond.edge_attr[:,2:4] = cond.edge_attr[:,2:4] - v_shape/2
    return x, cond

def load_graph_data_with_config(dataset_name, train_data_limit = None, val_data_limit = None, override_placement_path = None, placement_format = "output*.pickle", noisy_placement_format = None, edge_dist_format = None):
    # loads data in a way that maintains link with original files
    # Algorithm:
    # load and parse config
    # sort all files (graphXX and outputXX) in increasing order of number XX
    # the first TRAIN_SIZE examples are in the training set, next VAL_SIZE are in test set
    # generate a list of filenames along with placement and netlist

    dataset_path = os.path.join(f"data/{dataset_name}")
    placement_path = dataset_path if override_placement_path is None else override_placement_path
    if os.path.exists(dataset_path):
        config = get_dataset_config(dataset_name)
        TRAIN_SIZE = config.train_samples
        VAL_SIZE = config.val_samples
        scale = config.scale

        # Get available files first to check actual data availability
        graph_files = {int(re.search('\d+', p.name).group()):str(p) for p in Path(dataset_path).rglob("graph*.pickle")}
        placement_files = {int(re.search('\d+', p.name).group()):str(p) for p in Path(placement_path).rglob(placement_format)}
        
        # Load noisy placement files if specified
        noisy_placement_files = {}
        if noisy_placement_format is not None:
            noisy_placement_files = {int(re.search('\d+', p.name).group()):str(p) for p in Path(placement_path).rglob(noisy_placement_format)}
            if len(noisy_placement_files) > 0:
                print(f"Found {len(noisy_placement_files)} noisy placement files")
            else:
                print(f"WARNING: No noisy placement files found with format {noisy_placement_format}")
        
        # Load pre-computed edge distance files if specified
        edge_dist_files = {}
        if edge_dist_format is not None:
            edge_dist_files = {int(re.search('\d+', p.name).group()):str(p) for p in Path(placement_path).rglob(edge_dist_format)}
            if len(edge_dist_files) > 0:
                print(f"Found {len(edge_dist_files)} pre-computed edge distance files")
            else:
                print(f"WARNING: No edge distance files found with format {edge_dist_format}")
        
        idx_list = list(graph_files.keys())
        idx_list.sort()
        intersect_list = list(graph_files.keys() & placement_files.keys())
        if len(intersect_list) != len(idx_list):
            print(f"WARNING: some graph files have no corresponding placements. {len(intersect_list)} of {len(idx_list)} placements found.")

        # Set defaults from config if not explicitly provided
        if train_data_limit is None or train_data_limit == "none":
            train_data_limit = TRAIN_SIZE
        if val_data_limit is None or val_data_limit == "none":
            val_data_limit = VAL_SIZE
        
        # Allow overriding config values, but ensure we don't exceed available files
        # Check that requested samples don't exceed available files
        max_available = len(intersect_list) if len(intersect_list) > 0 else len(idx_list)
        if train_data_limit + val_data_limit > max_available:
            raise ValueError(
                f"Requested train_data_limit={train_data_limit} + val_data_limit={val_data_limit} = {train_data_limit + val_data_limit} "
                f"exceeds available files ({max_available}). "
                f"Config specifies train_samples={TRAIN_SIZE}, val_samples={VAL_SIZE}."
            )
        
        # Warn if overriding config values
        if train_data_limit > TRAIN_SIZE or val_data_limit > VAL_SIZE:
            print(f"WARNING: Overriding config values. Using train_data_limit={train_data_limit} (config: {TRAIN_SIZE}), "
                  f"val_data_limit={val_data_limit} (config: {VAL_SIZE})")
        # Use actual train_data_limit for val_idx calculation (not TRAIN_SIZE from config)
        train_idx = idx_list[:train_data_limit]
        val_idx = idx_list[train_data_limit:train_data_limit + val_data_limit]

        train_set = []
        val_set = []
        for train_i in train_idx:
            cond_path = graph_files[train_i]
            x_path = placement_files.get(train_i, None)
            x_noisy_path = noisy_placement_files.get(train_i, None) if noisy_placement_format else None
            edge_dist_path = edge_dist_files.get(train_i, None) if edge_dist_format else None
            
            cond = load_and_parse_graph(cond_path)
            if x_path is not None:
                x = open_pickle(x_path)
            else:
                x = torch.zeros_like(cond.x)
            
            # Load noisy layout if available
            x_noisy = None
            if x_noisy_path is not None:
                x_noisy = open_pickle(x_noisy_path)
            
            # Load pre-computed edge distances if available
            if edge_dist_path is not None:
                edge_dist_gt = open_pickle(edge_dist_path)
                # Convert to tensor if numpy array
                if isinstance(edge_dist_gt, np.ndarray):
                    edge_dist_gt = torch.from_numpy(edge_dist_gt).float()
                elif not isinstance(edge_dist_gt, torch.Tensor):
                    edge_dist_gt = torch.tensor(edge_dist_gt, dtype=torch.float32)
                # Attach to cond object
                cond.edge_dist_gt = edge_dist_gt
            
            if "chip_size" in cond:
                if len(cond.chip_size) == 4: # chip_size is [x_start, y_start, x_end, y_end]
                    chip_size = (cond.chip_size[2] - cond.chip_size[0], cond.chip_size[3] - cond.chip_size[1])
                    chip_offset = (cond.chip_size[0], cond.chip_size[1])
                else:
                    chip_size = (cond.chip_size[0], cond.chip_size[1])
                    chip_offset = (0, 0)
            else:
                chip_size = (config.chip_width, config.chip_height)
                chip_offset = (0, 0)
            x, cond = preprocess_graph(x, cond, chip_size, scale, chip_offset=chip_offset)
            
            # Preprocess noisy layout if available
            if x_noisy is not None:
                x_noisy, _ = preprocess_graph(x_noisy, cond, chip_size, scale, chip_offset=chip_offset)
            
            cond.file_idx = train_i
            
            # Return tuple based on whether noisy layout is available
            if x_noisy is not None:
                train_set.append((x, x_noisy, cond))
            else:
                train_set.append((x, cond))
        for val_i in val_idx:
            cond_path = graph_files[val_i]
            x_path = placement_files.get(val_i, None)
            x_noisy_path = noisy_placement_files.get(val_i, None) if noisy_placement_format else None
            edge_dist_path = edge_dist_files.get(val_i, None) if edge_dist_format else None
            
            cond = load_and_parse_graph(cond_path)
            if x_path is not None:
                x = open_pickle(x_path)
            else:
                x = torch.zeros_like(cond.x)
            
            # Load noisy layout if available
            x_noisy = None
            if x_noisy_path is not None:
                x_noisy = open_pickle(x_noisy_path)
            
            # Load pre-computed edge distances if available
            if edge_dist_path is not None:
                edge_dist_gt = open_pickle(edge_dist_path)
                # Convert to tensor if numpy array
                if isinstance(edge_dist_gt, np.ndarray):
                    edge_dist_gt = torch.from_numpy(edge_dist_gt).float()
                elif not isinstance(edge_dist_gt, torch.Tensor):
                    edge_dist_gt = torch.tensor(edge_dist_gt, dtype=torch.float32)
                # Attach to cond object
                cond.edge_dist_gt = edge_dist_gt
            
            if "chip_size" in cond: 
                if len(cond.chip_size) == 4: # chip_size is [x_start, y_start, x_end, y_end]
                    chip_size = (cond.chip_size[2] - cond.chip_size[0], cond.chip_size[3] - cond.chip_size[1])
                    chip_offset = (cond.chip_size[0], cond.chip_size[1])
                else:
                    chip_size = (cond.chip_size[0], cond.chip_size[1])
                    chip_offset = (0, 0)
            else:
                chip_size = (config.chip_width, config.chip_height)
                chip_offset = (0, 0)
            x, cond = preprocess_graph(x, cond, chip_size, scale, chip_offset=chip_offset)
            
            # Preprocess noisy layout if available
            if x_noisy is not None:
                x_noisy, _ = preprocess_graph(x_noisy, cond, chip_size, scale, chip_offset=chip_offset)
            
            cond.file_idx = val_i
            if dataset_name == "ispd2005": # TODO fix special case
                cond.is_ports = torch.zeros_like(cond.is_ports)
            
            # Return tuple based on whether noisy layout is available
            if x_noisy is not None:
                val_set.append((x, x_noisy, cond))
            else:
                val_set.append((x, cond))
    else:
        try:
            return load_synthetic_graph_data(dataset_name, train_data_limit, val_data_limit)
        except NotImplementedError:
            raise
    return train_set, val_set

def get_dataset_config(dataset_name):
    # raises error if file is not found
    dataset_path = os.path.join(f"data/{dataset_name}")
    if os.path.exists(dataset_path):
        config_path = os.path.join(dataset_path, "config.yaml")
        config = OmegaConf.load(config_path)
        return config
    else:
        raise FileNotFoundError
    
def open_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_synthetic_graph_data(dataset_name, train_data_limit = None, val_data_limit = None, noisy_placement_format = None, edge_dist_format = None):
    dataset_path = os.path.join(os.path.dirname(__file__), '../data-gen/outputs', dataset_name)
    NEEDS_CENTERING = False
    # load dataset config
    config_path = list(Path(dataset_path).glob("config.yaml"))
    assert len(config_path) > 0, f"config path not found in {dataset_path}"

    dataset_config = OmegaConf.load(config_path[0])
    if ("num_train_samples" in dataset_config and "num_val_samples" in dataset_config):
        TRAIN_SIZE = dataset_config.num_train_samples
        VAL_SIZE = dataset_config.num_val_samples
        
        # Load noisy placement files if specified
        noisy_placement_files = {}
        if noisy_placement_format is not None:
            # Use rglob to find files matching the pattern
            noisy_files = list(Path(dataset_path).rglob(noisy_placement_format))
            for p in noisy_files:
                # Extract numeric index from filename (e.g., "noisy_output0.pickle" -> 0)
                numbers = re.findall(r'\d+', p.name)
                if len(numbers) > 0:
                    # Use the first number as the index
                    idx = int(numbers[0])
                    noisy_placement_files[idx] = str(p)
            
            if len(noisy_placement_files) > 0:
                print(f"Found {len(noisy_placement_files)} noisy placement files for synthetic dataset {dataset_name}")
            else:
                print(f"WARNING: No noisy placement files found with format {noisy_placement_format} in {dataset_path}")
        
        # Load pre-computed edge distance files if specified
        edge_dist_files = {}
        if edge_dist_format is not None:
            # Use rglob to find files matching the pattern
            edge_dist_file_list = list(Path(dataset_path).rglob(edge_dist_format))
            for p in edge_dist_file_list:
                # Extract numeric index from filename (e.g., "edge_dist0.pickle" -> 0)
                numbers = re.findall(r'\d+', p.name)
                if len(numbers) > 0:
                    # Use the first number as the index
                    idx = int(numbers[0])
                    edge_dist_files[idx] = str(p)
            
            if len(edge_dist_files) > 0:
                print(f"Found {len(edge_dist_files)} pre-computed edge distance files for synthetic dataset {dataset_name}")
            else:
                print(f"WARNING: No edge distance files found with format {edge_dist_format} in {dataset_path}")
        
        # Extract numeric index from filename - handle both formats:
        # - Standard: "00000010.pickle" -> 10
        # - Batch format: "graphs_8000_10000_batch_01.pickle" -> extract last number (01 -> 1)
        data_files = {}
        for p in Path(dataset_path).rglob("*.pickle"):
            name_lower = p.name.lower()
            if "noisy" in name_lower:
                continue  # Skip augmented/noisy placement files generated for regression
            if "edge_dist" in name_lower:
                continue  # Skip pre-computed edge distance files
            # Skip congestion maps and related artifacts
            if "congestion_grid" in name_lower or "congestion_scalar" in name_lower:
                continue
            # Try to find all numbers in filename
            numbers = re.findall(r'\d+', p.name)
            if len(numbers) > 0:
                # For batch format files, use the last number (batch number)
                # For standard format, use the first number
                if 'batch' in p.name.lower():
                    # Extract batch number (last number in filename)
                    idx = int(numbers[-1])
                else:
                    # Standard format - use first number
                    idx = int(numbers[0])
                # Handle collisions by appending a small offset based on filename hash
                while idx in data_files:
                    idx = idx * 1000 + hash(p.name) % 1000
                data_files[idx] = str(p)
        data_files = OrderedDict(sorted(data_files.items()))

        # Resolve effective train/val limits
        if train_data_limit is None or train_data_limit == "none":
            train_data_limit = TRAIN_SIZE
        if val_data_limit is None or val_data_limit == "none":
            val_data_limit = VAL_SIZE
        assert train_data_limit <= TRAIN_SIZE and val_data_limit <= VAL_SIZE, "data limits invalid"

        # We will never need more than this many total samples.
        max_total_samples = train_data_limit + val_data_limit

        train_set = []
        val_set = []
        
        # Preload noisy placement and edge distance files in parallel for faster access.
        # To avoid unnecessary work when limits are small, only preload files up to
        # max_total_samples (by sorted sample index).
        print(f"Preloading auxiliary files (noisy layouts, edge distances)...")
        noisy_cache = {}
        edge_cache = {}

        if noisy_placement_files:
            # Restrict to needed indices only
            limited_noisy_items = noisy_placement_files
            if max_total_samples is not None:
                sorted_noisy_keys = sorted(limited_noisy_items.keys())
                limited_noisy_keys = sorted_noisy_keys[:max_total_samples]
                limited_noisy_items = {k: noisy_placement_files[k] for k in limited_noisy_keys}

            with ThreadPoolExecutor(max_workers=min(8, len(limited_noisy_items))) as executor:
                futures = {executor.submit(open_pickle, path): idx for idx, path in limited_noisy_items.items()}
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        noisy_cache[idx] = future.result()
                    except Exception as e:
                        print(f"Warning: Failed to preload noisy file {idx}: {e}")
            print(f"  Preloaded {len(noisy_cache)}/{len(limited_noisy_items)} noisy placement files (limited by data limits)")
        
        if edge_dist_files:
            # Restrict to needed indices only
            limited_edge_items = edge_dist_files
            if max_total_samples is not None:
                sorted_edge_keys = sorted(limited_edge_items.keys())
                limited_edge_keys = sorted_edge_keys[:max_total_samples]
                limited_edge_items = {k: edge_dist_files[k] for k in limited_edge_keys}

            with ThreadPoolExecutor(max_workers=min(8, len(limited_edge_items))) as executor:
                futures = {executor.submit(open_pickle, path): idx for idx, path in limited_edge_items.items()}
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        edge_cache[idx] = future.result()
                    except Exception as e:
                        print(f"Warning: Failed to preload edge file {idx}: {e}")
            print(f"  Preloaded {len(edge_cache)}/{len(limited_edge_items)} edge distance files (limited by data limits)")
        
        printed_first_sample = False
        
        # Track global sample index across all files for proper noisy layout matching
        # NOTE: noisy layouts are indexed by global sample order (0, 1, 2, ...), NOT by file_idx
        # Training samples: 0, 1, 2, ..., train_data_limit-1
        # Validation samples: TRAIN_SIZE, TRAIN_SIZE+1, ..., TRAIN_SIZE+val_data_limit-1
        global_train_sample_idx = 0
        global_val_sample_idx = 0
        
        print(f"Sample indexing for noisy layout matching:")
        print(f"  Training: global indices 0 to {train_data_limit-1}")
        print(f"  Validation: global indices {TRAIN_SIZE} to {TRAIN_SIZE + val_data_limit - 1}")
        print(f"  (TRAIN_SIZE={TRAIN_SIZE} from dataset config)")

        for file_idx, data_file in data_files.items():
            x = open_pickle(data_file)
            
            # Handle different data structures
            # x could be:
            # 1. List of (x, cond) tuples - standard synthetic dataset format
            # 2. List of tensors - coordinates only (need to find cond separately)
            # 3. Single tensor - all coordinates in one tensor (unlikely for synthetic)
            
            if isinstance(x, torch.Tensor):
                # Single tensor - this shouldn't happen for synthetic datasets
                raise ValueError(
                    f"Pickle file {data_file} contains a single tensor, not a list of (x, cond) tuples. "
                    f"Expected format: list of tuples (x, cond) where x is (V, 2) and cond is Data object."
                )
            
            new_len = len(x)
            train_len = min(train_data_limit-len(train_set), new_len)
            val_len = min(val_data_limit-len(val_set), new_len-train_len)
            
            train_samples = x[:train_len]
            val_samples = x[train_len:train_len+val_len]
            # Check data structure - handle both (x, cond) and potential augmented formats
            # After noise augmentation, data might be (x, scale, cond) where scale is a float
            # Also handle case where x is a list of tensors (just coordinates, no cond)
            if len(train_samples) > 0:
                first_sample = train_samples[0]
                # Debug: print structure for troubleshooting
                if not printed_first_sample:  # Only print for first file to avoid spam
                    print(f"DEBUG: First sample from {Path(data_file).name}: type={type(first_sample)}")
                    if isinstance(first_sample, (tuple, list)):
                        print(f"DEBUG: First sample is tuple/list with {len(first_sample)} elements")
                        for i, elem in enumerate(first_sample):
                            print(f"DEBUG:   Element {i}: type={type(elem)}, shape={getattr(elem, 'shape', 'N/A')}, has_edge_index={hasattr(elem, 'edge_index')}")
                    elif isinstance(first_sample, (torch.Tensor, np.ndarray)):
                        print(f"DEBUG: First sample is tensor/array with shape={first_sample.shape if hasattr(first_sample, 'shape') else 'N/A'}")
                    printed_first_sample = True
                
                # Check if first_sample is a tensor/array (not a tuple) - this shouldn't happen for synthetic datasets
                # Synthetic datasets should contain (x, cond) tuples, but handle this case
                if isinstance(first_sample, (torch.Tensor, np.ndarray)):
                    # x is a list of tensors/arrays (coordinates only)
                    # This is unexpected - synthetic datasets should have (x, cond) tuples
                    # Check if maybe the data structure is different (e.g., stored as separate lists)
                    # Or maybe the pickle file format changed
                    print(f"WARNING: {data_file} contains list of tensors/arrays, not (x, cond) tuples.")
                    print(f"First element type: {type(first_sample)}, shape: {first_sample.shape if hasattr(first_sample, 'shape') else 'N/A'}")
                    print(f"This is unexpected for synthetic datasets. Expected format: list of (x, cond) tuples.")
                    raise ValueError(
                        f"Unexpected data format in {data_file}: found list of {type(first_sample).__name__} instead of (x, cond) tuples. "
                        f"Synthetic datasets should contain lists of (x, cond) tuples where:\n"
                        f"  - x is a (V, 2) tensor/array of coordinates\n"
                        f"  - cond is a PyTorch Geometric Data object with graph structure\n"
                        f"Please check:\n"
                        f"  1. The pickle file format matches the expected structure\n"
                        f"  2. The dataset was generated correctly\n"
                        f"  3. You're loading the correct files (not noisy outputs or edge distances)"
                    )
                
                if isinstance(first_sample, (tuple, list)):
                    if len(first_sample) == 3:
                        # Likely structure is (x, scale, cond) after noise augmentation
                        # where scale is a float (numpy.float32)
                        elem0, elem1, elem2 = first_sample
                        from torch_geometric.data import Data
                        
                        # Check if elem1 is a scalar (scale factor from augmentation)
                        is_scale = isinstance(elem1, (int, float, np.number, np.integer, np.floating))
                        
                        # Find which element is the Data object
                        has_edge_index_0 = hasattr(elem0, 'edge_index')
                        has_edge_index_2 = hasattr(elem2, 'edge_index')
                        
                        if is_scale and has_edge_index_2:
                            # Structure is (x, scale, cond) - extract (x, cond) and ignore scale
                            train_samples = [(elem0, elem2) for elem0, elem1, elem2 in train_samples]
                            val_samples = [(elem0, elem2) for elem0, elem1, elem2 in val_samples]
                        elif is_scale and has_edge_index_0:
                            # Structure is (cond, scale, x) - extract (x, cond)
                            train_samples = [(elem2, elem0) for elem0, elem1, elem2 in train_samples]
                            val_samples = [(elem2, elem0) for elem0, elem1, elem2 in val_samples]
                        else:
                            # Not the expected 3-element structure, try to find Data object
                            if has_edge_index_2:
                                train_samples = [(elem0, elem2) for elem0, elem1, elem2 in train_samples]
                                val_samples = [(elem0, elem2) for elem0, elem1, elem2 in val_samples]
                            elif has_edge_index_0:
                                train_samples = [(elem2, elem0) for elem0, elem1, elem2 in train_samples]
                                val_samples = [(elem2, elem0) for elem0, elem1, elem2 in val_samples]
                            else:
                                raise ValueError(
                                    f"Unexpected 3-element data structure. "
                                    f"Element types: {type(elem0)}, {type(elem1)}, {type(elem2)}. "
                                    f"None have 'edge_index' attribute."
                                )
                    elif len(first_sample) == 2:
                        elem0, elem1 = first_sample
                        # Check which element is the Data object (should have edge_index attribute)
                        has_edge_index_0 = hasattr(elem0, 'edge_index')
                        has_edge_index_1 = hasattr(elem1, 'edge_index')
                        
                        if has_edge_index_0 and not has_edge_index_1:
                            # Data structure is (cond, x) - reverse it
                            train_samples = [(elem1, elem0) for elem0, elem1 in train_samples]
                            val_samples = [(elem1, elem0) for elem0, elem1 in val_samples]
                        elif not has_edge_index_0 and not has_edge_index_1:
                            # Neither has edge_index - check if maybe it's a numpy array or something else
                            from torch_geometric.data import Data
                            
                            # Check if elem0 is coordinates (2D array) and elem1 might be Data but without edge_index yet
                            is_coords_0 = (isinstance(elem0, (np.ndarray, torch.Tensor)) and 
                                         hasattr(elem0, 'shape') and len(elem0.shape) == 2 and elem0.shape[1] == 2)
                            is_coords_1 = (isinstance(elem1, (np.ndarray, torch.Tensor)) and 
                                         hasattr(elem1, 'shape') and len(elem1.shape) == 2 and elem1.shape[1] == 2)
                            
                            # Check if one is a Data object (has x attribute)
                            is_data_0 = isinstance(elem0, Data) or (hasattr(elem0, 'x') and hasattr(elem0, 'edge_index'))
                            is_data_1 = isinstance(elem1, Data) or (hasattr(elem1, 'x') and hasattr(elem1, 'edge_index'))
                            
                            if is_coords_0 and is_data_1:
                                # Structure is (x, cond) - this is correct
                                pass
                            elif is_coords_1 and is_data_0:
                                # Structure is (cond, x) - reverse it
                                train_samples = [(elem1, elem0) for elem0, elem1 in train_samples]
                                val_samples = [(elem1, elem0) for elem0, elem1 in val_samples]
                            else:
                                # Neither has edge_index - this is unexpected, provide helpful error
                                raise ValueError(
                                    f"Unexpected data structure in pickle file. "
                                    f"Expected tuple of (positions, Data), but neither element has 'edge_index' attribute. "
                                    f"First element type: {type(elem0)}, Second element type: {type(elem1)}. "
                                    f"elem0 is_coords: {is_coords_0}, is_data: {is_data_0}. "
                                    f"elem1 is_coords: {is_coords_1}, is_data: {is_data_1}."
                                )
                        # If elem1 has edge_index, then structure is (x, cond) which is correct
                else:
                    # Single element - might be a Data object or something else
                    # This shouldn't happen after normalization, but handle it gracefully
                    print(f"WARNING: train_samples contains non-tuple elements. First element type: {type(first_sample)}")
                    # Try to convert single elements to tuples if possible
                    # This is a fallback for edge cases
                    pass
            
            # Safety check: ensure train_samples and val_samples are lists of tuples
            # If they're not properly normalized, provide helpful error
            if len(train_samples) > 0:
                first_train = train_samples[0]
                if not isinstance(first_train, (tuple, list)):
                    # This means the normalization didn't work - the data format is unexpected
                    raise ValueError(
                        f"Data format error in {data_file}: train_samples contains non-tuple elements after normalization. "
                        f"First element type: {type(first_train)}. "
                        f"Expected: list of (x, cond) tuples where x is (V, 2) tensor and cond is Data object. "
                        f"Got: list of {type(first_train)}. "
                        f"This suggests the pickle file structure is different than expected. "
                        f"Please check the data format or regenerate the dataset."
                    )
            
            # Process samples and match with noisy layouts if available
            processed_train_samples = []
            for sample_offset, sample in enumerate(train_samples):
                # Use global sample index for matching with noisy layouts
                # (noisy files are indexed sequentially: 0, 1, 2, ..., not by file_idx)
                sample_idx = global_train_sample_idx
                global_train_sample_idx += 1
                
                # Handle different sample formats
                x, cond = None, None
                if isinstance(sample, (tuple, list)):
                    if len(sample) == 2:
                        x, cond = sample
                    elif len(sample) == 3:
                        # Already has (x, x_noisy, cond) or (x, scale, cond) - extract (x, cond)
                        # Check which element is the Data object
                        from torch_geometric.data import Data
                        if isinstance(sample[2], Data) or (hasattr(sample[2], 'edge_index')):
                            x, cond = sample[0], sample[2]
                        elif isinstance(sample[1], Data) or (hasattr(sample[1], 'edge_index')):
                            x, cond = sample[0], sample[1]
                        else:
                            # Try to find Data object by checking for edge_index
                            for elem in sample:
                                if hasattr(elem, 'edge_index'):
                                    cond = elem
                                    # x should be the coordinate tensor (2D array with shape [N, 2])
                                    for other_elem in sample:
                                        if other_elem is not cond and (isinstance(other_elem, (np.ndarray, torch.Tensor)) and len(other_elem.shape) == 2 and other_elem.shape[1] == 2):
                                            x = other_elem
                                            break
                                    break
                            if x is None or cond is None:
                                raise ValueError(f"Could not extract (x, cond) from 3-element sample: {[type(e) for e in sample]}")
                    else:
                        raise ValueError(f"Unexpected sample format: expected 2 or 3 elements, got {len(sample)}")
                else:
                    # Single element - this shouldn't happen after normalization
                    raise ValueError(f"Unexpected sample format: expected tuple/list, got {type(sample)}. Sample: {sample}")
                
                if x is None or cond is None:
                    raise ValueError(f"Failed to extract x and cond from sample: {sample}")
                x_processed, cond_processed = preprocess_synthetic_graph(x, cond, NEEDS_CENTERING)
                
                # Set file_idx for tracking (matches noisy layout index)
                cond_processed.file_idx = sample_idx
                
                # Try to load matching noisy layout (from cache)
                if noisy_placement_format and sample_idx in noisy_cache:
                    try:
                        x_noisy_raw = noisy_cache[sample_idx]
                        # Convert to tensor if numpy array
                        if isinstance(x_noisy_raw, np.ndarray):
                            x_noisy_raw = torch.from_numpy(x_noisy_raw).float()
                        elif not isinstance(x_noisy_raw, torch.Tensor):
                            x_noisy_raw = torch.tensor(x_noisy_raw, dtype=torch.float32)
                        
                        # Validate node count matches
                        clean_nodes = x_processed.shape[0]
                        noisy_nodes = x_noisy_raw.shape[0]
                        if clean_nodes != noisy_nodes:
                            raise ValueError(
                                f"Node count mismatch for sample {sample_idx}: "
                                f"clean has {clean_nodes} nodes, noisy has {noisy_nodes} nodes. "
                                f"This indicates the noisy layout was generated for a different graph."
                            )
                        
                        # Preprocess noisy layout using the same preprocessing as clean data
                        # For synthetic data, we just need to ensure it's a tensor with correct shape
                        # No additional normalization needed as synthetic data is already normalized
                        x_noisy_processed, _ = preprocess_synthetic_graph(x_noisy_raw, cond_processed, NEEDS_CENTERING)
                        processed_train_samples.append((x_processed, x_noisy_processed, cond_processed))
                    except Exception as e:
                        print(f"Warning: Failed to process noisy layout for sample {sample_idx}: {e}. Using clean data only.")
                        processed_train_samples.append((x_processed, cond_processed))
                else:
                    processed_train_samples.append((x_processed, cond_processed))
                
                # Try to load pre-computed edge distances (from cache)
                if edge_dist_format and sample_idx in edge_cache:
                    try:
                        edge_dist_gt = edge_cache[sample_idx]
                        # Convert to tensor if numpy array
                        if isinstance(edge_dist_gt, np.ndarray):
                            edge_dist_gt = torch.from_numpy(edge_dist_gt).float()
                        elif not isinstance(edge_dist_gt, torch.Tensor):
                            edge_dist_gt = torch.tensor(edge_dist_gt, dtype=torch.float32)
                        # Attach to cond object
                        if isinstance(processed_train_samples[-1], tuple) and len(processed_train_samples[-1]) == 3:
                            # (x, x_noisy, cond) format
                            processed_train_samples[-1][2].edge_dist_gt = edge_dist_gt
                        elif isinstance(processed_train_samples[-1], tuple) and len(processed_train_samples[-1]) == 2:
                            # (x, cond) format
                            processed_train_samples[-1][1].edge_dist_gt = edge_dist_gt
                    except Exception as e:
                        print(f"Warning: Failed to process edge distances for sample {sample_idx}: {e}")

            # If we've already collected all requested samples, we can stop
            if len(train_set) >= train_data_limit and len(val_set) >= val_data_limit:
                break
            
            processed_val_samples = []
            for sample_offset, sample in enumerate(val_samples):
                # Use global sample index for matching with noisy layouts
                # Validation samples start after all training samples (TRAIN_SIZE, not train_data_limit)
                # because noisy layouts were generated using the full dataset order
                sample_idx = TRAIN_SIZE + global_val_sample_idx
                global_val_sample_idx += 1
                
                # Handle different sample formats
                x, cond = None, None
                if isinstance(sample, (tuple, list)):
                    if len(sample) == 2:
                        x, cond = sample
                    elif len(sample) == 3:
                        # Already has (x, x_noisy, cond) or (x, scale, cond) - extract (x, cond)
                        # Check which element is the Data object
                        from torch_geometric.data import Data
                        if isinstance(sample[2], Data) or (hasattr(sample[2], 'edge_index')):
                            x, cond = sample[0], sample[2]
                        elif isinstance(sample[1], Data) or (hasattr(sample[1], 'edge_index')):
                            x, cond = sample[0], sample[1]
                        else:
                            # Try to find Data object by checking for edge_index
                            for elem in sample:
                                if hasattr(elem, 'edge_index'):
                                    cond = elem
                                    # x should be the coordinate tensor (2D array with shape [N, 2])
                                    for other_elem in sample:
                                        if other_elem is not cond and (isinstance(other_elem, (np.ndarray, torch.Tensor)) and len(other_elem.shape) == 2 and other_elem.shape[1] == 2):
                                            x = other_elem
                                            break
                                    break
                            if x is None or cond is None:
                                raise ValueError(f"Could not extract (x, cond) from 3-element sample: {[type(e) for e in sample]}")
                    else:
                        raise ValueError(f"Unexpected sample format: expected 2 or 3 elements, got {len(sample)}")
                else:
                    # Single element - this shouldn't happen after normalization
                    raise ValueError(f"Unexpected sample format: expected tuple/list, got {type(sample)}. Sample: {sample}")
                
                if x is None or cond is None:
                    raise ValueError(f"Failed to extract x and cond from sample: {sample}")
                x_processed, cond_processed = preprocess_synthetic_graph(x, cond, NEEDS_CENTERING)
                
                # Set file_idx for tracking (matches noisy layout index)
                cond_processed.file_idx = sample_idx
                
                # Try to load matching noisy layout (from cache)
                if noisy_placement_format and sample_idx in noisy_cache:
                    try:
                        x_noisy_raw = noisy_cache[sample_idx]
                        # Convert to tensor if numpy array
                        if isinstance(x_noisy_raw, np.ndarray):
                            x_noisy_raw = torch.from_numpy(x_noisy_raw).float()
                        elif not isinstance(x_noisy_raw, torch.Tensor):
                            x_noisy_raw = torch.tensor(x_noisy_raw, dtype=torch.float32)
                        
                        # Validate node count matches
                        clean_nodes = x_processed.shape[0]
                        noisy_nodes = x_noisy_raw.shape[0]
                        if clean_nodes != noisy_nodes:
                            raise ValueError(
                                f"Node count mismatch for sample {sample_idx}: "
                                f"clean has {clean_nodes} nodes, noisy has {noisy_nodes} nodes. "
                                f"This indicates the noisy layout was generated for a different graph."
                            )
                        
                        # Preprocess noisy layout
                        x_noisy_processed, _ = preprocess_synthetic_graph(x_noisy_raw, cond_processed, NEEDS_CENTERING)
                        processed_val_samples.append((x_processed, x_noisy_processed, cond_processed))
                    except Exception as e:
                        print(f"Warning: Failed to process noisy layout for sample {sample_idx}: {e}. Using clean data only.")
                        processed_val_samples.append((x_processed, cond_processed))
                else:
                    processed_val_samples.append((x_processed, cond_processed))
                
                # Try to load pre-computed edge distances (from cache)
                if edge_dist_format and sample_idx in edge_cache:
                    try:
                        edge_dist_gt = edge_cache[sample_idx]
                        # Convert to tensor if numpy array
                        if isinstance(edge_dist_gt, np.ndarray):
                            edge_dist_gt = torch.from_numpy(edge_dist_gt).float()
                        elif not isinstance(edge_dist_gt, torch.Tensor):
                            edge_dist_gt = torch.tensor(edge_dist_gt, dtype=torch.float32)
                        # Attach to cond object
                        if isinstance(processed_val_samples[-1], tuple) and len(processed_val_samples[-1]) == 3:
                            # (x, x_noisy, cond) format
                            processed_val_samples[-1][2].edge_dist_gt = edge_dist_gt
                        elif isinstance(processed_val_samples[-1], tuple) and len(processed_val_samples[-1]) == 2:
                            # (x, cond) format
                            processed_val_samples[-1][1].edge_dist_gt = edge_dist_gt
                    except Exception as e:
                        print(f"Warning: Failed to process edge distances for sample {sample_idx}: {e}")
            
            train_set.extend(processed_train_samples)
            val_set.extend(processed_val_samples)
            
            if len(train_set) >= train_data_limit and len(val_set) >= val_data_limit:
                break
    else:
        # dataset is a mixture of other datasets
        data_mix = dataset_config.mixture
        train_set = []
        val_set = []
        if train_data_limit is None or train_data_limit == "none":
            train_data_limit = int(1e16)
        else:
            print("WARNING: mixture train set will truncate without shuffling, because train_data_limit is defined")
        if val_data_limit is None or val_data_limit == "none":
            val_data_limit = int(1e16)
        else:
            print("WARNING: mixture val set will truncate without shuffling, because val_data_limit is defined")
        for k, v in data_mix.items(): # be careful of recursion
            train_samples, val_samples = load_synthetic_graph_data(
                k, 
                train_data_limit = v.num_train_samples, 
                val_data_limit = v.num_val_samples,
                noisy_placement_format = noisy_placement_format
                )
            train_set.extend(train_samples)
            val_set.extend(val_samples)
            if len(train_set) >= train_data_limit and len(val_set) >= val_data_limit:
                break
        train_set = train_set[:train_data_limit]
        val_set = val_set[:val_data_limit]
    return train_set, val_set

def load_samples(samples_dir):
    """
    Loads placements for generated samples, as well as the graphs
    Then preprocesses them, and outputs the preprocessed placements and graphs
    """
    # load graphs used to generate samples
    samples_config_path = str(list(pathlib.Path(samples_dir).rglob("config.yaml"))[0])
    cfg = OmegaConf.load(samples_config_path)
    _, val_set = load_graph_data_with_config(
        cfg.task, 
        train_data_limit = cfg.train_data_limit, 
        val_data_limit = cfg.val_data_limit,
        override_placement_path = samples_dir,
        placement_format = "sample*.pkl",
        )
    return val_set

def preprocess_synthetic_graph(x, cond, needs_centering=False):
    """
    Preprocesses synthetic data.
    Terminal positions are measured relative to center of instance, and normalized to canvas size
    
    Note: Synthetic data is already normalized to [-1, 1] and doesn't have physical chip_size.
    We store a default reference chip_size (1000.0 μm) for chip_size conditioning compatibility.
    This allows the model to use chip_size conditioning, though the absolute scale is not meaningful.
    """
    # Validate that cond is a Data object
    if not hasattr(cond, 'edge_index'):
        raise TypeError(
            f"Expected cond to be a PyG Data object with 'edge_index' attribute, "
            f"but got {type(cond)}. This suggests the data structure is incorrect. "
            f"x type: {type(x)}, cond type: {type(cond)}. "
            f"cond value: {cond}"
        )
    
    if needs_centering:
        x = x + cond.x/2
        u_shape = cond.x[cond.edge_index[0,:]]
        v_shape = cond.x[cond.edge_index[1,:]]
        cond.edge_attr[:,:2] = cond.edge_attr[:,:2] - u_shape/2
        cond.edge_attr[:,2:4] = cond.edge_attr[:,2:4] - v_shape/2
    
    # Store default reference chip_size for synthetic data (unitless, but needed for chip_size conditioning)
    # Synthetic data is already normalized, so we use a reference value (1000.0 μm)
    # This allows chip_size conditioning to work, though absolute scale is not meaningful for synthetic data
    if not hasattr(cond, 'chip_size') or cond.chip_size is None:
        # Use default reference chip_size (1000.0 μm) for synthetic data
        # Since synthetic data is normalized, this is just a reference value
        cond.chip_size = [1000.0, 1000.0]  # [W, H] in micrometers (reference value)
    
    assert (cond.edge_index.shape[1] % 2 == 0) and (cond.edge_attr.shape[0] % 2 == 0), "graph edges must be undirected"
    return x, cond
