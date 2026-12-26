"""Regression tests preventing longitudinal BraTS patient leakage."""

import hashlib
import json
from pathlib import Path

import pytest

from scanvidence.data import assert_no_leakage, canonical_patient_id, patient_level_split


def test_canonical_patient_id_strips_brats_timepoints():
    assert canonical_patient_id("BraTS-GLI-00477-000") == "BraTS-GLI-00477"
    assert canonical_patient_id("BraTS-GLI-00477-001") == "BraTS-GLI-00477"
    assert canonical_patient_id("BraTS-MEN-00012-002") == "BraTS-MEN-00012"
    # Non-BraTS IDs must pass through unchanged.
    assert canonical_patient_id("patient_001") == "patient_001"
    assert canonical_patient_id("sub-001") == "sub-001"


def test_patient_level_split_groups_longitudinal_scans():
    records = [{"patient_id": f"BraTS-GLI-{i:05d}-{tp:03d}"} for i in range(40) for tp in (0, 1)]
    train, val, test = patient_level_split(records, ratios=(0.7, 0.15, 0.15), seed=17)
    assert_no_leakage(train, val, test)
    assert len(train) + len(val) + len(test) == 80


def test_assert_no_leakage_catches_longitudinal_pair():
    part_a = [{"patient_id": "BraTS-GLI-00477-000"}]
    part_b = [{"patient_id": "BraTS-GLI-00477-001"}]
    with pytest.raises(AssertionError, match="Patient-level leakage"):
        assert_no_leakage(part_a, part_b)


def test_split_v2_manifest_has_zero_base_patient_overlap():
    manifests = Path(__file__).resolve().parents[2] / "data" / "manifests"
    blob = (manifests / "split_v2.json").read_text()
    expected_sha = (manifests / "split_v2.sha256").read_text().strip()
    assert hashlib.sha256(blob.encode()).hexdigest() == expected_sha

    split = json.loads(blob)
    parts = [split[k] for k in ("train", "val", "calibration", "test")]
    assert sum(len(p) for p in parts) == 1251
    assert split["unique_patients"] == 1133

    base_sets = [{canonical_patient_id(cid) for cid in p} for p in parts]
    for i in range(len(base_sets)):
        for j in range(i + 1, len(base_sets)):
            assert not (base_sets[i] & base_sets[j])
