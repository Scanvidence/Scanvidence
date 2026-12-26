"""Tests for N4 BiasFieldCorrection preprocessing."""

import numpy as np
import pytest

from scanvidence.preprocessing.BiasFieldCorrection import BiasFieldCorrection


def test_bias_field_correction_handles_all_zero_volume():
    pytest.importorskip("SimpleITK")
    arr = np.zeros((16, 16, 16), dtype=np.float32)
    out, meta = BiasFieldCorrection(shrink_factor=2)(arr)
    np.testing.assert_array_equal(out, arr)
    assert meta["n4_bias_corrected"] is False


def test_bias_field_correction_runs_on_positive_volume_with_spacing():
    pytest.importorskip("SimpleITK")
    z, y, x = np.mgrid[0:16, 0:16, 0:16]
    sphere = ((z - 8) ** 2 + (y - 8) ** 2 + (x - 8) ** 2) <= 25
    # Smooth multiplicative bias gradient across the synthetic brain sphere.
    bias = 1.0 + 0.04 * x.astype(np.float32)
    arr = np.where(sphere, 100.0 * bias, 0.0).astype(np.float32)

    out, meta = BiasFieldCorrection(shrink_factor=2, convergence={"iters": [10, 10], "tol": 0.0})(
        arr, {"spacing": (1.0, 1.0, 1.0)}
    )
    assert out.shape == arr.shape
    assert np.isfinite(out).all()
    assert meta["n4_bias_corrected"] is True
    assert meta["spacing"] == (1.0, 1.0, 1.0)
