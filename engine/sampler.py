"""GuidedAtomDiffusionSampler: unified TDS / Direct-x0 / Hybrid + FK-SMC sampler."""

from __future__ import annotations

import contextlib
import math
from typing import Any, Iterator, Optional

import numpy as np
import torch
from torch import Tensor

from boltz.model.modules.utils import compute_random_augmentation
from boltz.model.potentials.potentials import get_potentials
from engine.alignment import differentiable_rigid_align
from engine.config import SamplingResult, SteeringConfig
from engine.context import ProteinContext
from engine.cv import CompositePotential
from engine.schedules import build_schedule
from engine.smc import FeynmanKacResampler


def _get_checkpoint_targets(atom_diffusion: Any) -> list[Any]:
    """Locate DiffusionTransformer modules inside Boltz-2 AtomDiffusion.score_model."""
    targets: list[Any] = []
    score_model = getattr(atom_diffusion, "score_model", None)
    if score_model is None:
        return targets

    token_tf = getattr(score_model, "token_transformer", None)
    if token_tf is not None and hasattr(token_tf, "activation_checkpointing"):
        targets.append(token_tf)

    enc = getattr(score_model, "atom_attention_encoder", None)
    enc_tf = getattr(getattr(enc, "atom_encoder", None), "diffusion_transformer", None)
    if enc_tf is not None and hasattr(enc_tf, "activation_checkpointing"):
        targets.append(enc_tf)

    dec = getattr(score_model, "atom_attention_decoder", None)
    dec_tf = getattr(getattr(dec, "atom_decoder", None), "diffusion_transformer", None)
    if dec_tf is not None and hasattr(dec_tf, "activation_checkpointing"):
        targets.append(dec_tf)

    return targets


@contextlib.contextmanager
def _diffusion_inference_guard(
    atom_diffusion: Any,
    enable_checkpointing: bool,
) -> Iterator[None]:
    """Freeze denoiser weights and optionally enable inference activation checkpointing."""
    saved_param_grads: list[tuple[torch.nn.Parameter, bool]] = []
    if hasattr(atom_diffusion, "parameters"):
        for param in atom_diffusion.parameters():
            saved_param_grads.append((param, param.requires_grad))
            if param.requires_grad:
                param.requires_grad_(False)

    targets = _get_checkpoint_targets(atom_diffusion)
    saved_ckpt_flags = [(mod, bool(mod.activation_checkpointing)) for mod in targets]
    for mod in targets:
        mod.activation_checkpointing = bool(enable_checkpointing)

    try:
        yield
    finally:
        for mod, orig_flag in saved_ckpt_flags:
            mod.activation_checkpointing = orig_flag
        for param, orig_req in saved_param_grads:
            if param.requires_grad != orig_req:
                param.requires_grad_(orig_req)


def _clip_per_particle_rms(
    grad: Tensor,
    atom_mask_1d: Tensor,
    max_rms: Optional[float],
) -> tuple[Tensor, Tensor]:
    """Mask padded atoms and clip per-particle per-atom RMS norm to ``max_rms``.

    Returns ``(clipped_grad, pre_clip_rms)`` where ``pre_clip_rms`` has shape ``[P]``.
    """
    mask_3d = atom_mask_1d[None, :, None].to(dtype=grad.dtype)
    grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0) * mask_3d

    n_valid = atom_mask_1d.to(dtype=grad.dtype).sum().clamp(min=1.0)
    # Per-atom L2 RMS per particle: sqrt(mean_over_valid_atoms(||g_m||_2^2))
    rms = torch.sqrt(
        (grad.pow(2).sum(dim=-1) * atom_mask_1d[None, :].to(dtype=grad.dtype)).sum(dim=-1)
        / n_valid
        + 1e-12
    )
    if max_rms is not None and max_rms > 0.0:
        scale = (float(max_rms) / rms.clamp(min=1e-8)).clamp(max=1.0)
        grad = grad * scale[:, None, None]
    return grad, rms


class GuidedAtomDiffusionSampler:
    """ConforMix-style TDS + Feynman-Kac SMC sampler wrapping Boltz-2 ``AtomDiffusion``.

    Supports three steering modes:
    - ``tds_backprop``: backprop CV gradient through the denoiser Jacobian ``d x0_hat / d x_t``.
    - ``direct_x0``: autograd CV gradient descent directly on ``x0_hat`` (no denoiser backprop).
    - ``hybrid``: CV via ``tds_backprop`` + Boltz-2 native steric/stereochem potentials on ``x0_hat``.
    """

    def __init__(self, atom_diffusion: Any) -> None:
        self.atom_diffusion = atom_diffusion

    def _build_native_potentials(self, config: SteeringConfig) -> list[Any]:
        """Instantiate Boltz-2 native physical/contact potentials when enabled in hybrid mode."""
        if config.mode != "hybrid":
            return []
        if not (config.use_native_physical_potentials or config.use_native_contact_potentials):
            return []
        steering_args = {
            "fk_steering": False,
            "physical_guidance_update": bool(config.use_native_physical_potentials),
            "contact_guidance_update": bool(config.use_native_contact_potentials),
        }
        return get_potentials(steering_args, boltz2=True)

    def _apply_native_physical_gd(
        self,
        x0_hat: Tensor,
        feats: dict[str, Any],
        native_potentials: list[Any],
        steering_t: float,
        num_gd_steps: int,
    ) -> Tensor:
        """Compute native Boltz-2 analytic physical potential displacement ``delta_x0``."""
        guidance_update = torch.zeros_like(x0_hat)
        for gd_step in range(num_gd_steps):
            energy_grad = torch.zeros_like(x0_hat)
            for pot in native_potentials:
                params = pot.compute_parameters(steering_t)
                if (
                    params["guidance_weight"] > 0
                    and (gd_step % params["guidance_interval"] == 0)
                ):
                    energy_grad = energy_grad + params["guidance_weight"] * pot.compute_gradient(
                        x0_hat + guidance_update,
                        feats,
                        params,
                    )
            guidance_update = guidance_update - energy_grad
        return guidance_update

    def _apply_direct_x0_gd(
        self,
        x0_hat: Tensor,
        potential: CompositePotential,
        ctx: ProteinContext,
        steering_t: float,
        alpha_t: float,
        atom_mask_1d: Tensor,
        config: SteeringConfig,
    ) -> tuple[Tensor, Tensor]:
        """Optimize ``x0_hat`` directly using PyTorch autograd w.r.t. ``x0_hat`` (no denoiser backprop)."""
        x0_work = x0_hat.detach().clone()
        last_rms = torch.zeros(x0_hat.shape[0], device=x0_hat.device, dtype=x0_hat.dtype)
        step_size = float(config.direct_x0_step_size) * float(alpha_t)

        for _ in range(max(int(config.direct_x0_gd_steps), 1)):
            with torch.enable_grad():
                x_var = x0_work.detach().clone().requires_grad_(True)
                energy, _ = potential.evaluate(x_var, ctx, steering_t=steering_t)
                grad_e = torch.autograd.grad(energy.sum(), x_var, create_graph=False)[0]
            # Descent direction is -grad_e
            descent, last_rms = _clip_per_particle_rms(
                -grad_e.detach(), atom_mask_1d, config.grad_clip_norm
            )
            x0_work = x0_work + step_size * descent

        return x0_work - x0_hat, last_rms

    def sample(
        self,
        atom_mask: Tensor,
        network_condition_kwargs: dict[str, Any],
        ctx: Optional[ProteinContext] = None,
        potential: Optional[CompositePotential] = None,
        config: Optional[SteeringConfig] = None,
    ) -> SamplingResult:
        """Run guided or unguided reverse diffusion sampling.

        Parameters
        ----------
        atom_mask : Tensor
            Atom padding mask of shape ``[1, M]`` or ``[M]``.
        network_condition_kwargs : dict[str, Any]
            Keyword arguments passed to ``atom_diffusion.preconditioned_network_forward``
            (typically ``s_trunk``, ``s_inputs``, ``feats``, ``diffusion_conditioning``).
        ctx : ProteinContext, optional
            Structural context required whenever ``potential`` is provided.
        potential : CompositePotential, optional
            Differentiable CV potential. Pass ``None`` for unguided baseline sampling.
        config : SteeringConfig, optional
            Steering, SMC, and VRAM configuration.
        """
        cfg = config if config is not None else SteeringConfig()
        if potential is not None and ctx is None:
            msg = "ProteinContext `ctx` is required when `potential` is provided."
            raise ValueError(msg)

        ad = self.atom_diffusion
        device = ad.device
        device_type = device.type

        if atom_mask.ndim == 2:
            atom_mask_1d = atom_mask[0].to(device=device, dtype=torch.float32)
        elif atom_mask.ndim == 1:
            atom_mask_1d = atom_mask.to(device=device, dtype=torch.float32)
        else:
            msg = f"atom_mask must be 1D or 2D, got shape {tuple(atom_mask.shape)}"
            raise ValueError(msg)

        P = int(cfg.num_particles)
        M = int(atom_mask_1d.shape[0])
        T = int(cfg.num_sampling_steps)
        shape = (P, M, 3)

        # Validate any Agent-provided CustomCVWrapper before seeding & launching diffusion
        if potential is not None and ctx is not None:
            probe_coords = torch.randn((min(P, 2), M, 3), device=device, dtype=torch.float32)
            potential.validate_custom_cvs(probe_coords, ctx)

        # Deterministic seeding if requested (after validation so RNG stream is identical)
        if cfg.seed is not None:
            torch.manual_seed(cfg.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(cfg.seed)

        # Noise and churn schedule
        sigmas = ad.sample_schedule(T).to(device=device, dtype=torch.float32)
        if cfg.gamma_mode == "always_nonzero":
            gammas = torch.full_like(sigmas, float(ad.gamma_0))
        elif cfg.gamma_mode == "boltz2_default":
            gammas = torch.where(sigmas > float(ad.gamma_min), float(ad.gamma_0), 0.0)
        else:
            msg = f"Unsupported gamma_mode: {cfg.gamma_mode}"
            raise ValueError(msg)

        sigmas_and_gammas = list(zip(sigmas[:-1], sigmas[1:], gammas[1:]))
        step_scale = float(cfg.step_scale)
        alpha_sched = build_schedule(cfg.alpha_schedule, scale=float(cfg.alpha))
        native_potentials = self._build_native_potentials(cfg)
        use_aug = bool(getattr(ad, "coordinate_augmentation_inference", True))
        use_align_rev = bool(getattr(ad, "alignment_reverse_diff", False))

        resampler = FeynmanKacResampler(
            num_particles=P,
            fk_lambda=float(cfg.fk_lambda),
            fk_log_g_clip=cfg.fk_log_g_clip,
            ess_threshold=float(cfg.ess_threshold),
            strategy=cfg.resample_strategy,
            device=device,
            record_traces=cfg.record_traces,
        )

        # Traces
        cv_trace: dict[str, list[np.ndarray]] = {}
        grad_norm_trace: list[np.ndarray] = []

        # Initial Gaussian noise state
        init_sigma = float(sigmas[0].item())
        atom_coords = init_sigma * torch.randn(shape, device=device, dtype=torch.float32)
        prev_drift = torch.zeros(shape, device=device, dtype=torch.float32)
        prev_had_guidance = False

        # Ensure FP32 precision for diffusion & autograd stability
        enable_ckpt = bool(cfg.inference_checkpointing) and cfg.mode in ("tds_backprop", "hybrid")

        with (
            _diffusion_inference_guard(ad, enable_checkpointing=enable_ckpt),
            torch.autocast(device_type=device_type, enabled=False),
        ):
            for step_idx, (sigma_tm_t, sigma_t_t, gamma_t) in enumerate(sigmas_and_gammas):
                sigma_tm = float(sigma_tm_t.item())
                sigma_t = float(sigma_t_t.item())
                gamma = float(gamma_t.item())
                rev_t = T - step_idx  # T .. 1
                steering_t = 1.0 - (step_idx / float(T))

                # 1. Synchronous SE(3) augmentation on both x_k and previous drift Delta_{k-1}
                if use_aug:
                    random_R, random_tr = compute_random_augmentation(
                        P, device=device, dtype=atom_coords.dtype
                    )
                    atom_coords = atom_coords - atom_coords.mean(dim=-2, keepdim=True)
                    atom_coords = (
                        torch.einsum("bmd,bds->bms", atom_coords, random_R) + random_tr
                    )
                    if prev_had_guidance:
                        prev_drift = torch.einsum("bmd,bds->bms", prev_drift, random_R)

                # 2. Churn noise injection
                t_hat = sigma_tm * (1.0 + gamma)
                noise_var = (float(ad.noise_scale) ** 2) * max(t_hat**2 - sigma_tm**2, 0.0)
                eps = (
                    math.sqrt(noise_var) * torch.randn(shape, device=device, dtype=torch.float32)
                    if noise_var > 0.0
                    else torch.zeros(shape, device=device, dtype=torch.float32)
                )
                x_noisy = atom_coords + eps

                # 3. Determine guidance window and whether denoiser backprop is active
                alpha_t = float(alpha_sched.compute(steering_t))
                in_window = (
                    potential is not None
                    and (cfg.tstop <= rev_t <= cfg.tstart)
                    and (alpha_t > 0.0)
                    and (step_idx < T - 1)
                )
                need_tds_grad = in_window and cfg.mode in ("tds_backprop", "hybrid")

                # 4. Micro-batched denoising (+ exact TDS backprop when active)
                x0_hat = torch.zeros_like(x_noisy)
                tds_grad = torch.zeros_like(x_noisy)
                cv_energy = torch.zeros(P, device=device, dtype=torch.float32)
                step_cv_vals: dict[str, Tensor] = {}

                sample_ids = torch.arange(P, device=device, dtype=torch.long)
                chunks = torch.split(sample_ids, int(cfg.micro_batch_size))

                if need_tds_grad:
                    assert potential is not None and ctx is not None
                    for chunk_ids in chunks:
                        chunk_m = int(chunk_ids.numel())
                        with torch.enable_grad():
                            xt_chunk = x_noisy[chunk_ids].detach().clone().requires_grad_(True)
                            x0_chunk = ad.preconditioned_network_forward(
                                xt_chunk,
                                t_hat,
                                network_condition_kwargs={
                                    **network_condition_kwargs,
                                    "multiplicity": chunk_m,
                                },
                            )
                            e_chunk, cv_chunk = potential.evaluate(
                                x0_chunk, ctx, steering_t=steering_t
                            )
                            log_p_chunk = -e_chunk
                            g_chunk = torch.autograd.grad(
                                log_p_chunk.sum(),
                                xt_chunk,
                                retain_graph=False,
                                create_graph=False,
                            )[0]

                        x0_hat[chunk_ids] = x0_chunk.detach()
                        tds_grad[chunk_ids] = g_chunk.detach()
                        cv_energy[chunk_ids] = e_chunk.detach().float()
                        for k, v in cv_chunk.items():
                            if k not in step_cv_vals:
                                step_cv_vals[k] = torch.zeros(P, device=device, dtype=torch.float32)
                            step_cv_vals[k][chunk_ids] = v.detach().float()

                        del xt_chunk, x0_chunk, e_chunk, log_p_chunk, g_chunk
                else:
                    with torch.no_grad():
                        for chunk_ids in chunks:
                            chunk_m = int(chunk_ids.numel())
                            x0_chunk = ad.preconditioned_network_forward(
                                x_noisy[chunk_ids],
                                t_hat,
                                network_condition_kwargs={
                                    **network_condition_kwargs,
                                    "multiplicity": chunk_m,
                                },
                            )
                            x0_hat[chunk_ids] = x0_chunk

                        if potential is not None and ctx is not None and (
                            cfg.use_fk_resampling or cfg.record_traces or in_window
                        ):
                            e_all, cv_all = potential.evaluate(
                                x0_hat, ctx, steering_t=steering_t
                            )
                            cv_energy = e_all.detach().float()
                            step_cv_vals = {k: v.detach().float() for k, v in cv_all.items()}

                # Clip TDS gradient per particle
                step_grad_rms = torch.zeros(P, device=device, dtype=torch.float32)
                if need_tds_grad:
                    tds_grad, step_grad_rms = _clip_per_particle_rms(
                        tds_grad, atom_mask_1d, cfg.grad_clip_norm
                    )

                # 5. Add native physical potential energy to FK total energy if applicable
                total_energy = cv_energy.clone()
                if native_potentials and cfg.use_fk_resampling:
                    with torch.no_grad():
                        for pot in native_potentials:
                            params = pot.compute_parameters(steering_t)
                            if params["resampling_weight"] > 0:
                                total_energy = total_energy + params[
                                    "resampling_weight"
                                ] * pot.compute(
                                    x0_hat,
                                    network_condition_kwargs["feats"],
                                    params,
                                )

                # 6. Feynman-Kac SMC weight update & ESS-adaptive systematic resampling
                if cfg.use_fk_resampling and (potential is not None or len(native_potentials) > 0):
                    fk_active_noise = noise_var >= float(cfg.min_noise_var_for_fk)
                    if fk_active_noise and prev_had_guidance and float(cfg.fk_ll_weight) > 0.0:
                        mask_3d = atom_mask_1d[None, :, None]
                        ll_diff = (
                            float(cfg.fk_ll_weight)
                            * (((eps**2) - ((eps + prev_drift) ** 2)) * mask_3d).sum(
                                dim=(-1, -2)
                            )
                            / (2.0 * noise_var)
                        )
                    else:
                        ll_diff = torch.zeros(P, device=device, dtype=torch.float32)

                    fk_out = resampler.step(
                        step_idx=step_idx,
                        energy=total_energy,
                        ll_difference=ll_diff,
                        allow_resample=(fk_active_noise and step_idx < T - 1),
                        force_resample=False,
                    )
                    if fk_out.resampled:
                        anc = fk_out.ancestor_indices
                        atom_coords = atom_coords[anc]
                        x_noisy = x_noisy[anc]
                        x0_hat = x0_hat[anc]
                        tds_grad = tds_grad[anc]
                        prev_drift = prev_drift[anc]
                        cv_energy = cv_energy[anc]
                        total_energy = total_energy[anc]
                        step_grad_rms = step_grad_rms[anc]
                        step_cv_vals = {k: v[anc] for k, v in step_cv_vals.items()}

                # 7. Compute guidance drifts (direct_x0 and/or native physical potentials)
                dt_pos = max(t_hat - sigma_t, 0.0)
                drift_direct = torch.zeros_like(x_noisy)
                if in_window and cfg.mode == "direct_x0":
                    assert potential is not None and ctx is not None
                    delta_x0_cv, step_grad_rms = self._apply_direct_x0_gd(
                        x0_hat=x0_hat,
                        potential=potential,
                        ctx=ctx,
                        steering_t=steering_t,
                        alpha_t=alpha_t,
                        atom_mask_1d=atom_mask_1d,
                        config=cfg,
                    )
                    drift_direct = (
                        step_scale * (dt_pos / max(t_hat, 1e-8)) * delta_x0_cv
                    )

                drift_phys = torch.zeros_like(x_noisy)
                if native_potentials and step_idx < T - 1:
                    with torch.no_grad():
                        delta_x0_phys = self._apply_native_physical_gd(
                            x0_hat=x0_hat,
                            feats=network_condition_kwargs["feats"],
                            native_potentials=native_potentials,
                            steering_t=steering_t,
                            num_gd_steps=int(cfg.num_gd_steps),
                        )
                    drift_phys = (
                        step_scale * (dt_pos / max(t_hat, 1e-8)) * delta_x0_phys
                    )

                # Optional reverse-diffusion rigid alignment of x_noisy onto x0_hat
                if use_align_rev:
                    with torch.no_grad():
                        x_noisy_aligned, R_align, _, _ = differentiable_rigid_align(
                            mobile_coords=x_noisy.float(),
                            target_coords=x0_hat.float(),
                            align_weights=atom_mask_1d,
                            align_mask=atom_mask_1d,
                            return_transform=True,
                        )
                        x_noisy = x_noisy_aligned.to(x0_hat.dtype)
                        if need_tds_grad:
                            # Keep TDS gradient in the same frame as aligned x_noisy
                            tds_grad = torch.einsum("bmi,bij->bmj", tds_grad, R_align)

                # Untwisted reverse step
                denoised_over_sigma = (x_noisy - x0_hat) / max(t_hat, 1e-8)
                x_next_untwisted = (
                    x_noisy + step_scale * (sigma_t - t_hat) * denoised_over_sigma
                )

                # Assemble total guidance drift Delta_k
                drift = torch.zeros_like(x_noisy)
                if need_tds_grad:
                    tds_drift = step_scale * dt_pos * alpha_t * tds_grad
                    if cfg.max_step_drift_rms is not None and cfg.max_step_drift_rms > 0.0:
                        step_cap = min(0.5 * t_hat + 2.0, float(cfg.max_step_drift_rms))
                        tds_drift, _ = _clip_per_particle_rms(
                            tds_drift, atom_mask_1d, step_cap
                        )
                    drift = drift + tds_drift
                if in_window and cfg.mode == "direct_x0":
                    drift = drift + drift_direct
                if native_potentials and step_idx < T - 1:
                    drift = drift + drift_phys

                mask_3d = atom_mask_1d[None, :, None]
                drift = torch.nan_to_num(drift, nan=0.0, posinf=0.0, neginf=0.0) * mask_3d

                atom_coords = x_next_untwisted + drift
                prev_drift = drift
                prev_had_guidance = bool(drift.abs().max().item() > 0.0)

                if cfg.record_traces:
                    grad_norm_trace.append(step_grad_rms.detach().cpu().numpy())
                    for k, v in step_cv_vals.items():
                        cv_trace.setdefault(k, []).append(v.detach().cpu().numpy())

        # Final CV evaluation on clean sampled coordinates
        final_cv_values: dict[str, np.ndarray] = {}
        if potential is not None and ctx is not None:
            with torch.no_grad():
                cv_out = potential.compute_cv_values(atom_coords, ctx)
                final_cv_values = {
                    k: v.detach().cpu().numpy().astype(np.float32)
                    for k, v in cv_out.items()
                }

        traces: dict[str, np.ndarray] = {}
        if cfg.record_traces:
            traces.update(resampler.get_traces())
            traces["grad_norm_trace"] = (
                np.stack(grad_norm_trace, axis=0)
                if grad_norm_trace
                else np.empty((0, P), dtype=np.float32)
            )
            for k, arr_list in cv_trace.items():
                traces[f"cv_trace/{k}"] = np.stack(arr_list, axis=0)

        return SamplingResult(
            coords=atom_coords.detach(),
            cv_values=final_cv_values,
            traces=traces,
            metadata={"steering_config": cfg.to_dict()},
        )
