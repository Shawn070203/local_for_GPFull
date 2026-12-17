"""Offline experiments for Gaussian process aggregation in root-parallel MCTS."""
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
OUT = BASE / "results"


def stratified_draws(seed):
    """Draw whole trajectories within the 40 standard and 32 random starts."""
    rng = np.random.default_rng(seed)
    return np.c_[rng.integers(0, 40, (10000, 40)), rng.integers(40, 72, (10000, 32))]
