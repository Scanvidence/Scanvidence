"""Tests for DICOMLoader, NIfTILoader validation, and BraTSDataset discovery/loading."""

import nibabel as nib
import numpy as np

from scanvidence.data.datasets import BraTSDataset
from scanvidence.data.DICOMLoader import DICOMLoader
from scanvidence.data.NIfTILoader import NIfTILoader


def test_nifti_loader_validate():
    loader = NIfTILoader(".")
    assert loader.validate("scan.nii") is True
    assert loader.validate("scan.nii.gz") is True
    assert loader.validate("scan.dcm") is False
    assert loader.validate("scan.png") is False


def test_dicom_loader_validate(tmp_path):
    loader = DICOMLoader(str(tmp_path))
    assert loader.validate("missing") is False

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert loader.validate("empty") is False

    dcm_dir = tmp_path / "series"
    dcm_dir.mkdir()
    (dcm_dir / "slice_001.dcm").write_bytes(b"")
    assert loader.validate("series") is True


def test_brats_dataset_track_filter_and_load_case(tmp_path):
    gli_dir = tmp_path / "BraTS-GLI-00001-000"
    men_dir = tmp_path / "BraTS-MEN-00002-000"
    gli_dir.mkdir()
    men_dir.mkdir()
    vol = np.zeros((4, 4, 4), dtype=np.float32)
    for mod in ("t1n", "t1c", "t2w", "t2f", "seg"):
        nib.save(nib.Nifti1Image(vol, np.eye(4)), gli_dir / f"BraTS-GLI-00001-000-{mod}.nii.gz")
    nib.save(nib.Nifti1Image(vol, np.eye(4)), men_dir / "BraTS-MEN-00002-000-t1n.nii.gz")

    gli_only = BraTSDataset(str(tmp_path), track="GLI").discover()
    assert len(gli_only) == 1
    assert gli_only[0]["tumor_type"] == "glioma"
    assert set(gli_only[0]["available_sequences"]) == {"t1n", "t1c", "t2w", "t2f"}

    modalities, meta = BraTSDataset(str(tmp_path), track="GLI").load_case(gli_only[0])
    assert set(modalities.keys()) == {"t1n", "t1c", "t2w", "t2f", "seg"}
    assert meta["patient_id"] == "BraTS-GLI-00001-000"

    all_cases = BraTSDataset(str(tmp_path)).discover()
    assert {r["tumor_type"] for r in all_cases} == {"glioma", "meningioma"}
