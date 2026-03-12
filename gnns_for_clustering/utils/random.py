import random 

import torch

def set_all_seeds(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)