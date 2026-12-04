"""Cluster bootstrap for paired benchmark results."""
from collections import defaultdict

import numpy as np


def interval(groups, draws=5000):
    """Within each type, draw whole source clusters. Each clip and each type get equal weight."""
    rng = np.random.default_rng(59)
    means = []
    simulated = []
    for rows in groups:
        clusters = defaultdict(list)
        for cluster, value in rows:
            if value is not None:
                clusters[cluster].append(float(value))
        sums = np.array([sum(v) for v in clusters.values()])
        sizes = np.array([len(v) for v in clusters.values()])
        if not len(sizes):
            return dict(mean=None, ci95=None)
        means.append(float(sums.sum()/sizes.sum()))
        if len(sizes) < 2 or not np.all(np.isfinite(sums)):
            continue
        draws_i = rng.integers(0, len(sizes), (draws, len(sizes)))
        simulated.append(sums[draws_i].sum(axis=1)/sizes[draws_i].sum(axis=1))
    return dict(mean=float(np.mean(means)),
                ci95=np.quantile(np.mean(simulated, axis=0), [0.025, 0.975]).tolist()
                if len(simulated) == len(groups) else None)
