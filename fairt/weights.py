import numpy as np


def capped_counts(counts, cap=2.0):
    c = np.asarray(counts, float)
    if c.ndim != 1 or len(c) == 0 or (c <= 0).any(): raise ValueError("counts must be a non-empty 1-D array of positive numbers")
    return np.minimum(c, cap * np.median(c))


def shares(counts, cap=None):
    c = np.asarray(counts, float) if cap is None else capped_counts(counts, cap)
    if (c <= 0).any(): raise ValueError("counts must be positive")
    return c / c.sum()


def tau_eff(p, steps):
    return float((np.asarray(p, float) * np.asarray(steps, float)).sum())


def coeffs(method, counts, steps, cap=2.0):
    """Per-client coefficients c_i so that new = global + sum_i c_i * (theta_i - global).
    fedavg: c_i = n_i / sum(n). fairtune: capped shares with FedNova step scaling."""
    steps = np.asarray(steps, float)
    if method == "fedavg":
        p = shares(counts); return p, p
    p = shares(counts, cap)
    return tau_eff(p, steps) * p / steps, p
