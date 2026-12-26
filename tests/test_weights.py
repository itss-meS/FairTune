import importlib.util, os, sys, types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fairt import weights as W

COUNTS = [811, 153, 912, 181, 659, 505, 2023, 136, 559, 1117]


def subsets(n=200, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n): yield rng.choice(COUNTS, int(rng.integers(1, len(COUNTS) + 1)), replace=False)


def test_shares_sum_to_one_for_any_subset():
    for sub in subsets():
        for cap in (None, 2.0, 1.0): assert abs(W.shares(sub, cap).sum() - 1) < 1e-12


def test_no_capped_client_exceeds_its_cap():
    for sub in subsets():
        for cap in (1.0, 1.5, 2.0): assert (W.capped_counts(sub, cap) <= cap * np.median(sub) + 1e-9).all()


def test_cap_never_increases_the_largest_share():
    for sub in subsets():
        assert W.shares(sub, 2.0).max() <= W.shares(sub).max() + 1e-12


def test_cap_reduces_the_dominant_client_on_the_real_split():
    assert W.shares(COUNTS, 2.0).max() < W.shares(COUNTS).max()


def test_fednova_equals_capped_fedavg_when_steps_are_equal():
    for sub in subsets():
        c, p = W.coeffs("fairtune", sub, [50] * len(sub))
        assert np.allclose(c, p) and np.allclose(p, W.shares(sub, 2.0))


def test_fednova_scales_a_common_direction_to_tau_eff():
    steps = np.array([20, 50, 100, 50, 20, 100, 50, 20, 100, 50], float)
    c, p = W.coeffs("fairtune", COUNTS, steps)
    d = np.array([0.3, -1.2, 0.7])
    update = sum(ci * (ti * d) for ci, ti in zip(c, steps))
    assert np.allclose(update, W.tau_eff(p, steps) * d)


def test_fedavg_coefficients_are_data_shares():
    c, p = W.coeffs("fedavg", COUNTS, [20] * len(COUNTS))
    assert np.allclose(c, np.array(COUNTS) / sum(COUNTS)) and abs(c.sum() - 1) < 1e-12


def test_invalid_counts_raise():
    for bad in ([], [0, 5], [-1, 3]):
        with pytest.raises(ValueError): W.shares(bad, 2.0)


def test_matches_federated_script_aggregation():
    torch = pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("federated", os.path.join(ROOT, "scripts", "federated.py"))
    fed = importlib.util.module_from_spec(spec); spec.loader.exec_module(fed)
    rng = np.random.default_rng(1)
    steps = [100, 50, 20, 50, 100, 20, 50, 20, 100, 50]
    g = {"w": torch.randn(4, 3), "b": torch.randn(5)}
    states = [{k: v + 0.1 * torch.randn_like(v) for k, v in g.items()} for _ in COUNTS]
    results = [(n, t, s) for n, t, s in zip(COUNTS, steps, states)]
    for method in ("fedavg", "fairtune"):
        new, _ = fed.aggregate(method, g, results, types.SimpleNamespace(cap=2.0))
        c, _ = W.coeffs(method, COUNTS, steps)
        for k in g:
            expect = g[k] + sum(float(ci) * (s[k] - g[k]) for ci, s in zip(c, states))
            assert torch.allclose(new[k], expect, atol=1e-5)
