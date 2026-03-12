import hashlib
import numpy as np
from typing import Optional

def stable_seed(key: str, modulo: int = 2**32) -> int:
    """Deterministic 32-bit seed from a string."""
    h = hashlib.md5(key.encode()).hexdigest()
    return int(h, 16) % modulo

def make_rng(seed: Optional[int] = None, rng: Optional[np.random.Generator] = None) -> np.random.Generator:
    """Return a numpy Generator. Prefer passed rng, else build from seed, else random."""
    if rng is not None:
        return rng
    if seed is not None:
        return np.random.default_rng(seed)
    return np.random.default_rng()