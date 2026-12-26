"""Regression tests for Phase 0 training-loop and patch-dataset fixes."""

import torch
from torch import nn
from torch.utils.data import DataLoader

from scanvidence.data.datasets import BraTSDataset
from scanvidence.training import BraTSPatchDataset, SegmentationTrainer


def test_gradient_accumulation_matches_full_batch():
    """Accumulating 4 batch-1 micro-steps must match one batch-4 backward."""
    torch.manual_seed(0)
    x = torch.randn(4, 2, 4, 4, 4)
    y = torch.randint(0, 4, (4, 4, 4, 4))

    model_full = nn.Conv3d(2, 4, kernel_size=1)
    model_accum = nn.Conv3d(2, 4, kernel_size=1)
    model_accum.load_state_dict(model_full.state_dict())

    # Use pure linear-additive CE (Soft Dice reduces jointly across batch).
    trainer_full = SegmentationTrainer(
        model_full, {"amp": False, "grad_accum_steps": 1, "lr": 0.0, "dice_weight": 0.0}
    )
    trainer_accum = SegmentationTrainer(
        model_accum, {"amp": False, "grad_accum_steps": 4, "lr": 0.0, "dice_weight": 0.0}
    )
    trainer_full.optimizer.zero_grad(set_to_none=True)
    trainer_accum.optimizer.zero_grad(set_to_none=True)

    # Full batch backward (before step)
    loss_full = trainer_full.loss_fn(model_full(x), y)
    loss_full.backward()
    expected_grad = model_full.weight.grad.clone()

    # Accumulated micro-steps 1..3 (must NOT flush or zero grads!)
    for step in range(1, 4):
        trainer_accum._train_step(x[step - 1 : step], y[step - 1 : step], step=step)
    assert model_accum.weight.grad is not None
    # Verify micro-steps 1..3 accumulated (differs from micro-step 3 alone)
    solo = nn.Conv3d(2, 4, kernel_size=1)
    solo.load_state_dict(model_full.state_dict())
    trainer_solo = SegmentationTrainer(
        solo, {"amp": False, "grad_accum_steps": 4, "lr": 0.0, "dice_weight": 0.0}
    )
    trainer_solo.optimizer.zero_grad(set_to_none=True)
    trainer_solo._train_step(x[2:3], y[2:3], step=1)
    assert not torch.allclose(model_accum.weight.grad, solo.weight.grad)

    # Micro-step 4 completes accumulation window
    loss4 = trainer_accum.loss_fn(model_accum(x[3:4]), y[3:4]) / 4
    loss4.backward()
    torch.testing.assert_close(model_accum.weight.grad, expected_grad, rtol=1e-5, atol=1e-5)


def test_patch_dataset_varies_across_epochs_and_is_deterministic(synthetic_brats):
    root, _ = synthetic_brats
    records = BraTSDataset(root, track="GLI").discover()
    ds = BraTSPatchDataset(records, patch_size=32, seed=42, augment=True)

    ds.set_epoch(1)
    p1_a, s1_a = ds[0]
    ds.set_epoch(2)
    p2, s2 = ds[0]
    ds.set_epoch(1)
    p1_b, s1_b = ds[0]

    assert torch.equal(p1_a, p1_b) and torch.equal(s1_a, s1_b)
    assert not (torch.equal(p1_a, p2) and torch.equal(s1_a, s2))


def test_fit_calls_set_epoch_and_steps_scheduler(synthetic_brats):
    root, _ = synthetic_brats
    records = BraTSDataset(root, track="GLI").discover()
    ds = BraTSPatchDataset(records, patch_size=16, seed=7, augment=False)
    seen_epochs: list[int] = []
    orig_set_epoch = ds.set_epoch

    def tracked(epoch: int) -> None:
        seen_epochs.append(epoch)
        orig_set_epoch(epoch)

    ds.set_epoch = tracked  # type: ignore[method-assign]
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    model = nn.Conv3d(4, 4, kernel_size=1)
    trainer = SegmentationTrainer(model, {"amp": False, "grad_accum_steps": 2, "lr": 1e-2})
    trainer.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(trainer.optimizer, T_max=4)
    start_lr = trainer.optimizer.param_groups[0]["lr"]

    trainer.fit(loader, loader, epochs=4, start_epoch=2, out_dir=None, log_every=0)
    assert seen_epochs == [3, 4]
    assert trainer.optimizer.param_groups[0]["lr"] < start_lr
