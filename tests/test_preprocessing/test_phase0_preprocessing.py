"""Regression tests for Phase 0 preprocessing and NIfTI orientation fixes."""

import nibabel as nib
import numpy as np
import pytest

from scanvidence.data.NIfTILoader import NIfTILoader
from scanvidence.preprocessing import Normalizer
from scanvidence.preprocessing.LabelUnifier import validate_brats_labels


def test_normalizer_nyul_raises_not_implemented():
    arr = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    with pytest.raises(NotImplementedError, match="Nyul"):
        Normalizer(method="nyul")(arr)


def test_normalizer_unknown_method_raises_value_error():
    arr = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    with pytest.raises(ValueError, match="Unknown normalization method"):
        Normalizer(method="bogus")(arr)


def test_nifti_loader_reorients_lps_to_canonical_ras(tmp_path):
    # Diagonal (-1, -1, 1, 1) encodes LPS orientation; canonical RAS flips axes 0 and 1.
    data = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    affine = np.diag([-1.0, -1.0, 1.0, 1.0])
    nib.save(nib.Nifti1Image(data, affine), tmp_path / "lps.nii.gz")

    loaded, meta = NIfTILoader(str(tmp_path)).load("lps.nii.gz")
    np.testing.assert_allclose(np.diag(meta["affine"])[:3], [1.0, 1.0, 1.0])
    np.testing.assert_allclose(loaded, data[::-1, ::-1, :])


def test_label_unifier_resection_cavity_guard():
    mask_with_rc = np.array([[[0, 1, 2, 3, 4]]], dtype=np.uint8)
    assert validate_brats_labels(mask_with_rc) is False
    assert validate_brats_labels(mask_with_rc, allow_resection_cavity=True) is True
