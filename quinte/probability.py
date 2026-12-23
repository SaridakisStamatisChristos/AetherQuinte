"""Exact Plackett-Luce marginals via a subset dynamic program."""
from collections import defaultdict

import numpy as np


def podium(strength):
    weights = np.asarray(strength, dtype=float)
    if weights.ndim != 1 or not 5 <= len(weights) <= 24:
        raise ValueError("Expected 5–24 starters")
    if not np.isfinite(weights).all() or min(weights) <= 0:
        raise ValueError("Invalid strength")
    weights = weights / weights.sum()
    mass = {0: 1.0}
    out = np.zeros((len(weights), 5))
    for place in range(5):
        following = defaultdict(float)
        for mask, probability in mass.items():
            remaining = [i for i in range(len(weights)) if not mask & (1 << i)]
            scale = probability / weights[remaining].sum()
            for i in remaining:
                p = scale * weights[i]
                out[i, place] += p
                if place < 4:
                    following[mask | (1 << i)] += p
        mass = following
    return out.cumsum(axis=1)[:, [0, 2, 4]]
