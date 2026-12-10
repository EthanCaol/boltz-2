"""Unit tests for differentiable weighted Kabsch alignment."""

from __future__ import annotations

import torch
from torch.autograd import gradcheck

from engine.alignment import differentiable_rigid_align


def _random_rotation(batch_size: int, dtype: torch.dtype, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    M = torch.randn((batch_size, 3, 3), generator=g, dtype=dtype)
    U, _, Vh = torch.linalg.svd(M)
    det = torch.linalg.det(U @ Vh)
    F = torch.ones((batch_size, 3), dtype=dtype)
    F[:, 2] = torch.where(det < 0, -1.0, 1.0)
    return torch.einsum("bik,bk,bkj->bij", U, F, Vh)


def test_exact_rigid_recovery():
    g = torch.Generator().manual_seed(42)
    target = torch.randn((3, 25, 3), generator=g, dtype=torch.float32) * 5.0
    R = _random_rotation(3, dtype=torch.float32, seed=7)
    tr = torch.randn((3, 1, 3), generator=g, dtype=torch.float32) * 10.0
    mobile = torch.einsum("bmi,bij->bmj", target, R) + tr

    mask = torch.ones((3, 25), dtype=torch.bool)
    mask[:, -5:] = False  # padded atoms

    aligned = differentiable_rigid_align(mobile, target, align_mask=mask)
    err = (aligned[:, :-5] - target[:, :-5]).abs().max().item()
    assert err < 1e-4, f"Expected exact rigid recovery, got max error {err}"


def test_gradcheck_float64():
    g = torch.Generator().manual_seed(123)
    target = torch.randn((2, 12, 3), generator=g, dtype=torch.float64) * 3.0
    mobile = target + 0.5 * torch.randn((2, 12, 3), generator=g, dtype=torch.float64)
    mobile.requires_grad_(True)
    weights = torch.rand((2, 12), generator=g, dtype=torch.float64) + 0.2
    mask = torch.ones((2, 12), dtype=torch.float64)
    mask[:, -2:] = 0.0

    def fn(x: torch.Tensor) -> torch.Tensor:
        aligned = differentiable_rigid_align(x, target, align_weights=weights, align_mask=mask)
        return (aligned - target).pow(2).sum(dim=(-1, -2))

    assert gradcheck(fn, (mobile,), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_gradcheck_near_identity_no_nan():
    g = torch.Generator().manual_seed(99)
    target = torch.randn((2, 10, 3), generator=g, dtype=torch.float32) * 4.0
    mobile = target.clone().detach().requires_grad_(True)
    aligned = differentiable_rigid_align(mobile, target)
    loss = (aligned - target).pow(2).sum()
    grad = torch.autograd.grad(loss, mobile)[0]
    assert torch.isfinite(grad).all(), "Gradient at mobile == target must remain finite"


def test_core_shell_decoupling():
    g = torch.Generator().manual_seed(55)
    M = 20
    ref = torch.randn((1, M, 3), generator=g, dtype=torch.float32) * 5.0
    R = _random_rotation(1, dtype=torch.float32, seed=11)
    tr = torch.tensor([[[12.0, -4.0, 7.5]]], dtype=torch.float32)

    # Displace shell atoms [12:20] by +3.0 A along +x in reference frame, then apply rigid transform
    mobile_ref_frame = ref.clone()
    shift = torch.tensor([3.0, 0.0, 0.0], dtype=torch.float32)
    mobile_ref_frame[:, 12:, :] += shift
    mobile = torch.einsum("bmi,bij->bmj", mobile_ref_frame, R) + tr

    align_mask = torch.zeros(M, dtype=torch.bool)
    align_mask[:12] = True  # align only on core
    measure_mask = torch.zeros(M, dtype=torch.bool)
    measure_mask[12:] = True  # measure only on shell

    aligned = differentiable_rigid_align(mobile, ref, align_mask=align_mask)
    core_rmsd = torch.sqrt((aligned[:, align_mask] - ref[:, align_mask]).pow(2).sum(-1).mean())
    shell_rmsd = torch.sqrt((aligned[:, measure_mask] - ref[:, measure_mask]).pow(2).sum(-1).mean())

    assert core_rmsd.item() < 1e-4
    assert abs(shell_rmsd.item() - 3.0) < 1e-3
