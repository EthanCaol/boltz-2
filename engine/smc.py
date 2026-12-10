"""Feynman-Kac Sequential Monte Carlo (SMC) utilities and ESS-adaptive resampling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
import torch
from torch import Tensor


def compute_log_weights_normalized(log_w: Tensor) -> tuple[Tensor, Tensor]:
    """Compute log-normalized weights and normalized probabilities along the last dim.

    Parameters
    ----------
    log_w : Tensor
        Unnormalized log weights of shape ``[P]`` or ``[B, P]``.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``(log_W, W)`` where ``W = softmax(log_w, dim=-1)`` and ``log_W = log_softmax(log_w, dim=-1)``.
    """
    log_w_f = log_w.float()
    # Replace non-finite entries defensively if all entries are not non-finite
    finite_mask = torch.isfinite(log_w_f)
    if not finite_mask.all():
        if finite_mask.any():
            min_finite = log_w_f[finite_mask].min()
            log_w_f = torch.where(finite_mask, log_w_f, min_finite - 50.0)
        else:
            log_w_f = torch.zeros_like(log_w_f)

    log_W = torch.log_softmax(log_w_f, dim=-1)
    W = torch.exp(log_W)
    return log_W, W


def compute_ess(log_w: Tensor) -> Tensor:
    """Compute Effective Sample Size ``ESS = 1 / sum(W^2)`` along the last dimension."""
    _, W = compute_log_weights_normalized(log_w)
    ess = 1.0 / (W.pow(2).sum(dim=-1).clamp(min=1e-12))
    return ess


def resample_indices(
    weights: Tensor,
    strategy: Literal["systematic", "stratified", "multinomial"] = "systematic",
    num_samples: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Draw ancestor indices from normalized weights using low-variance resampling.

    Parameters
    ----------
    weights : Tensor
        Normalized probability weights of shape ``[P]`` or ``[B, P]``.
    strategy : {"systematic", "stratified", "multinomial"}
        Resampling scheme. ``systematic`` has the lowest Monte Carlo variance.
    num_samples : int, optional
        Number of offspring to sample per group (defaults to ``P``).
    generator : torch.Generator, optional
        Optional RNG for reproducibility.

    Returns
    -------
    Tensor
        Long tensor of ancestor indices with shape ``[num_samples]`` or ``[B, num_samples]``.
    """
    squeeze_batch = False
    if weights.ndim == 1:
        weights = weights.unsqueeze(0)
        squeeze_batch = True
    if weights.ndim != 2:
        msg = f"weights must be 1D or 2D, got shape {tuple(weights.shape)}"
        raise ValueError(msg)

    B, P = weights.shape
    N = P if num_samples is None else int(num_samples)
    device = weights.device

    w = weights.float().clamp(min=0.0)
    w_sum = w.sum(dim=-1, keepdim=True)
    w = torch.where(w_sum > 0, w / w_sum.clamp(min=1e-12), torch.full_like(w, 1.0 / P))

    if strategy == "multinomial":
        indices = torch.multinomial(w, num_samples=N, replacement=True, generator=generator)
    elif strategy in ("systematic", "stratified"):
        cdf = torch.cumsum(w, dim=-1)
        cdf[:, -1] = 1.0  # guard against floating-point drift below 1.0
        base = torch.arange(N, device=device, dtype=torch.float32).unsqueeze(0)  # [1, N]
        if strategy == "systematic":
            u = torch.rand((B, 1), device=device, generator=generator)
        else:
            u = torch.rand((B, N), device=device, generator=generator)
        positions = (base + u) / float(N)  # [B, N] in [0, 1)
        indices = torch.searchsorted(cdf.contiguous(), positions.contiguous(), right=False)
        indices = indices.clamp(0, P - 1)
    else:
        msg = f"Unknown resampling strategy: {strategy}"
        raise ValueError(msg)

    if squeeze_batch:
        indices = indices.squeeze(0)
    return indices.long()


@dataclass
class FKStepOutput:
    """Result of a single Feynman-Kac weighting and optional resampling step."""

    resampled: bool
    ancestor_indices: Tensor  # Long[P]
    ess: float
    log_weights: Tensor  # Float[P], unnormalized log_w before resampling
    normalized_weights: Tensor  # Float[P]


@dataclass
class FeynmanKacResampler:
    """Stateful ESS-adaptive Feynman-Kac SMC tracker with weight carry-over.

    Maintains carried log-weights across non-resampling steps, eliminating
    unnecessary resampling variance while preventing particle degeneracy.
    """

    num_particles: int
    fk_lambda: float = 1.0
    fk_log_g_clip: Optional[float] = None
    ess_threshold: float = 1.0 / 3.0
    strategy: Literal["systematic", "stratified", "multinomial"] = "systematic"
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    record_traces: bool = True

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        P = self.num_particles
        self.log_w_carry = torch.zeros(P, device=self.device, dtype=torch.float32)
        self.prev_energy: Optional[Tensor] = None
        self.ess_trace: list[float] = []
        self.log_w_trace: list[np.ndarray] = []
        self.energy_trace: list[np.ndarray] = []
        self.resample_steps: list[int] = []

    def step(
        self,
        step_idx: int,
        energy: Tensor,
        ll_difference: Optional[Tensor] = None,
        allow_resample: bool = True,
        force_resample: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> FKStepOutput:
        """Update Feynman-Kac log-weights and resample if ESS falls below threshold.

        Parameters
        ----------
        step_idx : int
            Zero-based diffusion step index.
        energy : Tensor
            Current potential energy per particle, shape ``[P]``.
        ll_difference : Tensor, optional
            Radon-Nikodym log likelihood ratio ``log(p / p_tilde)``, shape ``[P]``.
        allow_resample : bool
            Whether resampling is allowed at this step (e.g., ``noise_var > 0``).
        force_resample : bool
            If True, resample unconditionally regardless of ESS (e.g., final selection).
        generator : torch.Generator, optional
            Optional RNG for reproducibility.
        """
        energy_f = energy.detach().float().to(self.device)
        if energy_f.shape != (self.num_particles,):
            msg = f"Expected energy shape ({self.num_particles},), got {tuple(energy_f.shape)}"
            raise ValueError(msg)

        if self.prev_energy is None:
            log_G = -self.fk_lambda * energy_f
        else:
            log_G = self.fk_lambda * (self.prev_energy - energy_f)

        if self.fk_log_g_clip is not None and self.fk_log_g_clip > 0.0:
            # Temper centered log_G increments to prevent noisy early-step spikes
            # from collapsing ESS -> 1.0 while strictly preserving particle ranking.
            log_G = torch.clamp(
                log_G - log_G.mean(),
                min=-float(self.fk_log_g_clip),
                max=float(self.fk_log_g_clip),
            )

        if ll_difference is None:
            ll_diff_f = torch.zeros_like(energy_f)
        else:
            ll_diff_f = ll_difference.detach().float().to(self.device)

        log_w = self.log_w_carry + ll_diff_f + log_G
        log_W, W = compute_log_weights_normalized(log_w)
        ess = float(compute_ess(log_w).item())

        if self.record_traces:
            self.ess_trace.append(ess)
            self.log_w_trace.append(log_w.cpu().numpy())
            self.energy_trace.append(energy_f.cpu().numpy())

        should_resample = False
        if self.num_particles > 1 and (allow_resample or force_resample):
            if force_resample:
                should_resample = True
            elif (
                self.ess_threshold > 0.0
                and ess <= self.ess_threshold * self.num_particles + 1e-4
            ):
                should_resample = True

        if should_resample:
            ancestors = resample_indices(
                W, strategy=self.strategy, generator=generator
            )
            self.prev_energy = energy_f[ancestors]
            self.log_w_carry = torch.zeros_like(self.log_w_carry)
            if self.record_traces:
                self.resample_steps.append(int(step_idx))
        else:
            ancestors = torch.arange(self.num_particles, device=self.device, dtype=torch.long)
            self.prev_energy = energy_f
            # Carry normalized log weights shifted by log(P) so uniform weights stay at 0
            self.log_w_carry = log_W + float(np.log(self.num_particles))

        return FKStepOutput(
            resampled=should_resample,
            ancestor_indices=ancestors,
            ess=ess,
            log_weights=log_w,
            normalized_weights=W,
        )

    def get_traces(self) -> dict[str, np.ndarray]:
        return {
            "ess_trace": np.asarray(self.ess_trace, dtype=np.float32),
            "log_w_trace": (
                np.stack(self.log_w_trace, axis=0)
                if self.log_w_trace
                else np.empty((0, self.num_particles), dtype=np.float32)
            ),
            "energy_trace": (
                np.stack(self.energy_trace, axis=0)
                if self.energy_trace
                else np.empty((0, self.num_particles), dtype=np.float32)
            ),
            "resample_steps": np.asarray(self.resample_steps, dtype=np.int64),
        }
