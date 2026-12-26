"""Tests for B0+ frozen split_v2 manifest loading and region-loss validation."""

import hashlib
import json

import pytest
from torch.utils.data import DataLoader

from scanvidence.data.datasets import BraTSDataset
from scanvidence.models.backbone import SegResNetB0
from scanvidence.training import BraTSPatchDataset, RegionSegmentationLoss, SegmentationTrainer
from scanvidence.training.cli import (
    _build_model_and_trainer,
    _build_parser,
    _load_frozen_manifest,
    _run_common,
)


def test_load_frozen_manifest_verifies_hash_and_rejects_leakage(synthetic_brats, tmp_path):
    root, ids = synthetic_brats
    records = BraTSDataset(root, track="GLI").discover()
    manifest = {
        "train": [ids[0]],
        "val": [ids[1]],
        "calibration": [ids[2]],
        "test": [],
    }
    p = tmp_path / "split.json"
    blob = json.dumps(manifest, sort_keys=True)
    p.write_text(blob)
    sha = hashlib.sha256(blob.encode()).hexdigest()
    p.with_suffix(".sha256").write_text(sha)

    train, val, got_sha = _load_frozen_manifest(p, records)
    assert len(train) == 1 and len(val) == 1 and got_sha == sha

    args = _build_parser().parse_args(
        ["train", "--split-manifest", str(p), "--loss", "region_bce_dice"]
    )
    meta, _, _ = _run_common(args, records)
    assert meta["split"]["split_sha256"] == sha

    # Tampered checksum must fail closed.
    p.with_suffix(".sha256").write_text("0" * 64)
    with pytest.raises(ValueError, match="checksum mismatch"):
        _load_frozen_manifest(p, records)

    # Longitudinal leak across manifest partitions must raise AssertionError.
    leaky = tmp_path / "leaky.json"
    leaky.write_text(
        json.dumps(
            {
                "train": ["BraTS-GLI-00001-000"],
                "val": ["BraTS-GLI-00001-001"],
                "calibration": [],
                "test": [],
            }
        )
    )
    recs_leaky = [
        {"patient_id": "BraTS-GLI-00001-000"},
        {"patient_id": "BraTS-GLI-00001-001"},
    ]
    with pytest.raises(AssertionError, match="Patient-level leakage"):
        _load_frozen_manifest(leaky, recs_leaky)


def test_trainer_supports_region_bce_dice_validation(synthetic_brats):
    root, _ = synthetic_brats
    records = BraTSDataset(root, track="GLI").discover()
    ds = BraTSPatchDataset(records, patch_size=16, seed=7, augment=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    model = SegResNetB0(in_channels=4, num_classes=3, widths=(2, 4, 8, 16), dropout=0.1)
    trainer = SegmentationTrainer(
        model, {"amp": False, "grad_accum_steps": 2, "lr": 1e-3, "loss": "region_bce_dice"}
    )
    history = trainer.fit(loader, loader, epochs=1, out_dir=None, log_every=0)
    assert len(history.val_dice) == 1
    assert set(history.val_dice[0].keys()) == {"ET", "TC", "WT"}


def test_overfit_respects_region_loss_and_rejects_mismatched_classes():
    overfit_args = _build_parser().parse_args(
        [
            "overfit",
            "--loss",
            "region_bce_dice",
            "--num-classes",
            "3",
            "--widths",
            "2,4,8,16",
            "--epochs",
            "12",
            "--lr",
            "5e-4",
            "--no-amp",
        ]
    )
    assert overfit_args.epochs == 12
    assert overfit_args.lr == 5e-4
    _, trainer = _build_model_and_trainer(overfit_args, {})
    assert isinstance(trainer.loss_fn, RegionSegmentationLoss)
    assert trainer.loss_fn.ignore_empty_regions is False

    bad_args = _build_parser().parse_args(
        ["train", "--loss", "region_bce_dice", "--num-classes", "4"]
    )
    with pytest.raises(ValueError, match="requires --num-classes 3"):
        _build_model_and_trainer(bad_args, {})


def test_fit_preserves_initial_best_dice_on_resume(synthetic_brats, tmp_path):
    root, _ = synthetic_brats
    records = BraTSDataset(root, track="GLI").discover()
    ds = BraTSPatchDataset(records, patch_size=16, seed=7, augment=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    model = SegResNetB0(in_channels=4, num_classes=3, widths=(2, 4, 8, 16), dropout=0.1)
    trainer = SegmentationTrainer(
        model, {"amp": False, "grad_accum_steps": 1, "lr": 1e-4, "loss": "region_bce_dice"}
    )
    out = tmp_path / "run"
    out.mkdir()
    sentinel = out / "best.pt"
    sentinel.write_bytes(b"keep-existing-best")

    history = trainer.fit(
        loader,
        loader,
        epochs=2,
        start_epoch=1,
        initial_best_dice=1.5,
        initial_best_epoch=1,
        out_dir=out,
        log_every=0,
    )
    assert history.best_val_dice == 1.5
    assert history.best_epoch == 1
    assert sentinel.read_bytes() == b"keep-existing-best"
