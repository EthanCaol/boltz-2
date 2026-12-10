"""Unit tests for Feynman-Kac SMC utilities and ESS-adaptive resampling."""

from __future__ import annotations

import math

import torch

from engine.smc import (
    FeynmanKacResampler,
    compute_ess,
    compute_log_weights_normalized,
    resample_indices,
)


def test_compute_ess_extremes():
    # Uniform weights -> ESS == P
    P = 8
    ess_uniform = compute_ess(torch.zeros(P))
    assert abs(ess_uniform.item() - P) < 1e-5

    # Degenerate weights -> ESS == 1
    log_w = torch.full((P,), -1e4)
    log_w[3] = 0.0
    ess_deg = compute_ess(log_w)
    assert abs(ess_deg.item() - 1.0) < 1e-4

    # Batched computation
    ess_batch = compute_ess(torch.stack([torch.zeros(P), log_w], dim=0))
    assert ess_batch.shape == (2,)
    assert abs(ess_batch[0].item() - P) < 1e-5
    assert abs(ess_batch[1].item() - 1.0) < 1e-4


def test_resampling_unbiasedness():
    probs = torch.tensor([0.05, 0.15, 0.30, 0.50], dtype=torch.float32)
    P = len(probs)
    n_trials = 4000

    for strategy in ("systematic", "stratified", "multinomial"):
        g = torch.Generator().manual_seed(1234)
        counts = torch.zeros(P, dtype=torch.float64)
        batched_probs = probs.unsqueeze(0).expand(n_trials, P)
        idx = resample_indices(batched_probs, strategy=strategy, generator=g)
        assert idx.shape == (n_trials, P)
        for k in range(P):
            counts[k] = (idx == k).sum().item()
        empirical = counts / (n_trials * P)
        max_diff = (empirical - probs.double()).abs().max().item()
        assert max_diff < 0.015, f"{strategy} resampling biased: max_diff={max_diff}"


def test_fk_resampler_ess_trigger_and_carry():
    resampler = FeynmanKacResampler(
        num_particles=5,
        fk_lambda=1.0,
        ess_threshold=1.0 / 3.0,
        strategy="systematic",
    )
    g = torch.Generator().manual_seed(7)

    # Step 0: nearly equal energies -> ESS ~ 5 > 5/3 -> no resample, carry weights
    out0 = resampler.step(
        step_idx=0,
        energy=torch.tensor([1.0, 1.05, 0.95, 1.02, 0.98]),
        generator=g,
    )
    assert not out0.resampled
    assert out0.ess > 4.5
    assert torch.equal(out0.ancestor_indices, torch.arange(5))
    assert not torch.allclose(resampler.log_w_carry, torch.zeros(5))

    # Step 1: severe weight degeneracy -> ESS ~ 1 < 5/3 -> triggers resample & resets carry
    out1 = resampler.step(
        step_idx=1,
        energy=torch.tensor([0.0, 20.0, 25.0, 30.0, 35.0]),
        generator=g,
    )
    assert out1.resampled
    assert out1.ess < 1.5
    assert torch.all(out1.ancestor_indices == 0)
    assert torch.allclose(resampler.log_w_carry, torch.zeros(5))
    traces = resampler.get_traces()
    assert traces["resample_steps"].tolist() == [1]


def test_fk_resampler_disabled_with_zero_threshold():
    resampler = FeynmanKacResampler(
        num_particles=4,
        fk_lambda=2.0,
        ess_threshold=0.0,
        strategy="systematic",
    )
    out = resampler.step(
        step_idx=0,
        energy=torch.tensor([0.0, 100.0, 100.0, 100.0]),
    )
    assert not out.resampled
    assert torch.equal(out.ancestor_indices, torch.arange(4))
    assert len(resampler.resample_steps) == 0


def test_nonfinite_log_w_guard():
    log_w = torch.tensor([0.0, float("-inf"), float("nan"), -1.0])
    log_W, W = compute_log_weights_normalized(log_w)
    assert torch.isfinite(log_W).all()
    assert torch.isfinite(W).all()
    assert abs(W.sum().item() - 1.0) < 1e-5
    assert math.isfinite(compute_ess(log_w).item())


def test_fk_log_g_clip_prevents_single_step_collapse():
    energies = torch.tensor([0.0, 2.0, 4.0, 50.0, 100.0])
    r_unclipped = FeynmanKacResampler(num_particles=5, fk_lambda=1.0, fk_log_g_clip=None)
    r_clipped = FeynmanKacResampler(num_particles=5, fk_lambda=1.0, fk_log_g_clip=2.0)

    out_u = r_unclipped.step(0, energies)
    out_c = r_clipped.step(0, energies)
    # Clipping preserves particle preference (particle 0 highest) while avoiding instant ESS=1.0 collapse
    assert int(torch.argmax(out_c.normalized_weights).item()) == 0
    assert out_c.ess > out_u.ess
    assert out_c.ess > 1.5
