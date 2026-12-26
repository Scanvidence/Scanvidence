"""Exhaustive QUBO-to-Ising energy equivalence regression test."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


def _load_qubo_module():
    pytest.importorskip("qiskit")
    path = Path(__file__).resolve().parents[2] / "scripts" / "feature_selection_qubo.py"
    spec = importlib.util.spec_from_file_location("feature_selection_qubo", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ising_energy_matches_qubo_objective_all_states():
    mod = _load_qubo_module()
    rng = np.random.default_rng(17)
    k = 5
    upper = np.triu(rng.uniform(0.0, 0.3, size=(k, k)), 1)
    Q = upper + np.diag(rng.uniform(-0.8, 0.4, size=k))

    h, J, offset = mod.qubo_to_ising(Q)
    idx = np.arange(1 << k)
    bits = ((idx[:, None] >> np.arange(k)) & 1).astype(float)
    s = 1.0 - 2.0 * bits

    qubo_e = np.einsum("bi,ij,bj->b", bits, Q, bits)
    ising_e = np.dot(s, h) + 0.5 * np.sum(np.dot(s, J) * s, axis=1) + offset
    np.testing.assert_allclose(ising_e, qubo_e, atol=1e-12)


def test_qaoa_sim_expectation_matches_qubo_objective_bounds():
    mod = _load_qubo_module()
    Q = np.array(
        [
            [-0.6, 0.15, 0.05],
            [0.0, -0.4, 0.2],
            [0.0, 0.0, 0.3],
        ]
    )
    h, J, offset = mod.qubo_to_ising(Q)
    top_bs, opt_e, _, _ = mod.qaoa_sim(h, J, p=1, seed=17, offset=offset)
    _, exact_min = mod.solve_exact(Q)
    # Exact optimal energy is a strict lower bound on any QAOA expectation value.
    assert opt_e >= exact_min - 1e-9
    best_bits = np.array([int(c) for c in top_bs["top0"]], dtype=float)
    assert mod.obj(best_bits, Q) >= exact_min - 1e-9
