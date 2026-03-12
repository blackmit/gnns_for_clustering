# gnns_for_clustering/data/data_builder.py
import yaml
import torch
import numpy as np
import gnns_for_clustering.data.data_distributions as distributions

_FUNC_MAP = {
    "anisotropic_gaussians": distributions.generate_anisotropic_gaussians,
    "uniform_clusters": distributions.generate_uniform_clusters,
    "laplace_clusters": distributions.generate_laplace_clusters,
    "concentric_rings": distributions.generate_concentric_rings,
    "two_moons": distributions.generate_two_moons,
    "spiral_arms": distributions.generate_spiral_arms,
    "star_clusters": distributions.generate_star_clusters,
    "y_clusters": distributions.generate_y_clusters,
    "swiss_roll": distributions.generate_swiss_roll,
    "s_curve": distributions.generate_s_curve,
    "pinwheel_cluster": distributions.generate_pinwheel,
    "l_shaped_cluster": distributions.generate_l_shape,
}

def build_data(yaml_path, override_seed=None):
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    dist_name = cfg.pop("distribution")
    orig_seed = cfg.pop("seed", None)
    seed = override_seed if override_seed is not None else orig_seed
    # Remove probe configuration if present
    cfg.pop("probe", None)
    fn = _FUNC_MAP[dist_name]
    result = fn(seed=seed, **cfg)
    # Unpack points and labels if provided, else create dummy zero labels
    if isinstance(result, tuple) and len(result) == 2:
        np_pts, np_labels = result
    else:
        np_pts = result
        batch_size, num_points = np_pts.shape[0], np_pts.shape[1]
        np_labels = np.zeros((batch_size, num_points), dtype=int)
    pts = torch.from_numpy(np_pts).float()
    labels = torch.from_numpy(np_labels).long()
    return pts, labels