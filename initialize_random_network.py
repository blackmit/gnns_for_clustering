import os
import sys

import torch

from gnns_for_clustering.utils.configs import get_config_from_args
from gnns_for_clustering.models.graph_models.model_builder import build_model, get_transform

config = get_config_from_args()
network = build_model(config.network) 
os.makedirs("./models", exist_ok=True)
torch.save(network.state_dict(), f"./models/{config.network.name}")