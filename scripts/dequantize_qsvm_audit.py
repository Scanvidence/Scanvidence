"""Exact O(n) classical transfer-matrix dequantization for 1D ZZFeatureMap(reps=1, linear).

Reproduces the fidelity kernel ``K_ij = |<Phi(x_i) | Phi(x_j)>|^2`` of Qiskit's
``ZZFeatureMap(feature_dimension=n, reps=1, entanglement='linear')`` exactly in
pure NumPy without exponential 2^n statevector simulation.
"""

from __future__ import annotations

import numpy as np


def exact_linear_zz_overlap(x: np.ndarray, y: np.ndarray) -> complex:
    """Compute exact inner product ``<Phi(x) | Phi(y)>`` via 2x2 transfer matrices.

    Matches Qiskit's ``ZZFeatureMap(reps=1, entanglement='linear')`` phase convention:
    - Single-qubit phase: ``2 * x_i`` on ``|1>`` (i.e. ``exp(i * 2 * x_i)``)
    - Adjacent two-qubit phase: ``2 * (pi - x_i) * (pi - x_{i+1})`` on ``|10>`` or ``|01>``
      via ``RZZ(2 * (pi - x_i) * (pi - x_{i+1}))``.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n = len(xa)
    if n != len(ya) or n == 0:
        raise ValueError("x and y must be non-empty and equal length")

    # Differences in single-qubit phases and nearest-neighbor ZZ couplings:
    # Phi(x)|0> applies H -> diag(exp(i*phi_i(z))) where:
    #   P(2*x_i) gives phase 2*x_i*z_i on z_i in {0, 1}.
    #   RZZ(2*(pi - x_i)*(pi - x_{i+1})) = exp(-i * alpha_i * Z_i Z_{i+1}),
    #   where alpha_i = (pi - x_i)*(pi - x_{i+1}).
    d_single = 2.0 * (ya - xa)
    vec = np.array(
        [0.5, 0.5 * np.exp(1j * d_single[0])],
        dtype=np.complex128,
    )
    for i in range(n - 1):
        alpha_x = (np.pi - xa[i]) * (np.pi - xa[i + 1])
        alpha_y = (np.pi - ya[i]) * (np.pi - ya[i + 1])
        d_zz = alpha_y - alpha_x
        # Z_i Z_{i+1} = +1 if bits match (00, 11), -1 if bits differ (01, 10).
        # Factor for <Phi(x)|Phi(y)> is exp(-i * d_zz * Z_i Z_{i+1}).
        same = np.exp(-1j * d_zz)
        diff = np.exp(1j * d_zz)
        # Transition from bit z_i to z_{i+1} multiplied by 1/2 (from H on qubit i+1)
        # and exp(i * d_single[i+1] * z_{i+1}).
        next_0 = 0.5 * (vec[0] * same + vec[1] * diff)
        next_1 = 0.5 * np.exp(1j * d_single[i + 1]) * (vec[0] * diff + vec[1] * same)
        vec = np.array([next_0, next_1], dtype=np.complex128)
    return complex(vec[0] + vec[1])


def exact_linear_zz_kernel(X_a: np.ndarray, X_b: np.ndarray | None = None) -> np.ndarray:
    """Compute the full fidelity kernel matrix ``|<Phi(x_i) | Phi(y_j)>|^2`` in O(n) per pair."""
    A = np.asarray(X_a, dtype=np.float64)
    B = A if X_b is None else np.asarray(X_b, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[1]:
        raise ValueError("X_a and X_b must be 2D arrays with matching feature dimension")
    K = np.empty((A.shape[0], B.shape[0]), dtype=np.float64)
    for i in range(A.shape[0]):
        for j in range(B.shape[0]):
            ov = exact_linear_zz_overlap(A[i], B[j])
            K[i, j] = float(abs(ov) ** 2)
    return K
