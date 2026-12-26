"""Verify exact O(n) transfer-matrix dequantization against Qiskit ZZFeatureMap."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


def test_exact_linear_zz_kernel_matches_qiskit_statevector():
    qiskit_lib = pytest.importorskip("qiskit.circuit.library")
    qi = pytest.importorskip("qiskit.quantum_info")

    path = Path(__file__).resolve().parents[2] / "scripts" / "dequantize_qsvm_audit.py"
    spec = importlib.util.spec_from_file_location("dequantize_qsvm_audit", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(17)
    X = rng.uniform(0.0, 2.0 * np.pi, size=(6, 5))
    fmap = qiskit_lib.ZZFeatureMap(feature_dimension=5, reps=1, entanglement="linear")
    states = np.array([qi.Statevector(fmap.assign_parameters(row)).data for row in X])
    qiskit_k = np.abs(states @ states.conj().T) ** 2

    classical_k = mod.exact_linear_zz_kernel(X)
    np.testing.assert_allclose(classical_k, qiskit_k, atol=1e-10)
