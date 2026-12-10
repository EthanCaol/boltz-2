"""End-to-end CPU tests for GuidedAtomDiffusionSampler with a differentiable mock denoiser."""

from __future__ import annotations

import torch
from torch import nn

from engine.config import PotentialFormSpec, SteeringConfig
from engine.context import build_protein_context
from engine.cv import (
    CompositePotential,
    CustomCVWrapper,
    RMSDCollectiveVariable,
    WeightedCVTerm,
)
from engine.sampler import GuidedAtomDiffusionSampler
from engine.schedules import ConstantSchedule
from tests.engine.test_cv_and_context import _make_synthetic_protein_ligand_feats


class _MockTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.activation_checkpointing = False
        self.weight = nn.Parameter(torch.ones(1))


class _MockScoreModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token_transformer = _MockTransformer()
        self.linear = nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(3))


class MockAtomDiffusion(nn.Module):
    """Smooth differentiable denoiser approximating a Gaussian prior around ``ref_coords``."""

    def __init__(
        self,
        ref_coords: torch.Tensor,
        sigma_prior: float = 4.0,
        coordinate_augmentation_inference: bool = False,
        alignment_reverse_diff: bool = False,
    ) -> None:
        super().__init__()
        self.score_model = _MockScoreModel()
        self.register_buffer("ref_coords", ref_coords.float().clone())
        self.sigma_prior = float(sigma_prior)
        self.sigma_min = 0.01
        self.sigma_max = 10.0
        self.sigma_data = 4.0
        self.rho = 3.0
        self.gamma_0 = 0.5
        self.gamma_min = 0.2
        self.noise_scale = 1.0
        self.step_scale = 1.0
        self.coordinate_augmentation_inference = coordinate_augmentation_inference
        self.alignment_reverse_diff = alignment_reverse_diff
        self.grad_enabled_calls: list[bool] = []
        self.call_batch_sizes: list[int] = []

    @property
    def device(self) -> torch.device:
        return self.ref_coords.device

    def sample_schedule(self, num_sampling_steps: int) -> torch.Tensor:
        inv_rho = 1.0 / self.rho
        steps = torch.arange(num_sampling_steps, device=self.device, dtype=torch.float32)
        sigmas = (
            self.sigma_max**inv_rho
            + steps / (num_sampling_steps - 1) * (self.sigma_min**inv_rho - self.sigma_max**inv_rho)
        ) ** self.rho
        return torch.nn.functional.pad(sigmas, (0, 1), value=0.0)

    def preconditioned_network_forward(
        self,
        noised_atom_coords: torch.Tensor,
        sigma: float,
        network_condition_kwargs: dict,
    ) -> torch.Tensor:
        self.grad_enabled_calls.append(torch.is_grad_enabled())
        self.call_batch_sizes.append(int(noised_atom_coords.shape[0]))
        assert network_condition_kwargs["multiplicity"] == noised_atom_coords.shape[0]
        # Exact MMSE denoiser for x0 ~ N(ref_coords, sigma_prior^2 I), x_t = x0 + sigma * eps:
        # E[x0 | x_t] = w * x_t + (1 - w) * ref_coords, where w = sigma_prior^2 / (sigma_prior^2 + sigma^2)
        w = (self.sigma_prior**2) / (self.sigma_prior**2 + float(sigma) ** 2)
        x_proj = self.score_model.linear(noised_atom_coords)
        return w * x_proj + (1.0 - w) * self.ref_coords.unsqueeze(0)


class _DummyNativePotential:
    """Minimal Boltz-2 Potential duck-type for testing hybrid mode drift composition."""

    def __init__(self) -> None:
        self.grad_calls = 0

    def compute_parameters(self, steering_t: float) -> dict:
        return {
            "guidance_weight": 0.01,
            "guidance_interval": 1,
            "resampling_weight": 0.05,
        }

    def compute(self, coords: torch.Tensor, feats: dict, parameters: dict) -> torch.Tensor:
        return 0.001 * coords.pow(2).mean(dim=(-1, -2))

    def compute_gradient(self, coords: torch.Tensor, feats: dict, parameters: dict) -> torch.Tensor:
        self.grad_calls += 1
        return 0.002 * coords / max(coords.shape[-2], 1)


def test_alpha_zero_matches_unguided_numerically():
    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=10, n_lig_atoms=2, pad_atoms=4)
    ctx = build_protein_context(feats, ref_coords=ref_coords)
    mock_ad = MockAtomDiffusion(ref_coords, coordinate_augmentation_inference=True, alignment_reverse_diff=True)
    sampler = GuidedAtomDiffusionSampler(mock_ad)

    cv = RMSDCollectiveVariable(name="rmsd_ss", structured_only=True)
    pot = CompositePotential(
        [WeightedCVTerm(cv=cv, potential_form=PotentialFormSpec(kind="harmonic", beta=4.0))]
    )

    cfg_base = SteeringConfig(
        mode="tds_backprop",
        num_sampling_steps=15,
        num_particles=3,
        alpha=0.0,
        use_fk_resampling=False,
        use_native_physical_potentials=False,
        micro_batch_size=2,
        seed=2026,
    )
    res_unguided = sampler.sample(
        atom_mask=feats["atom_pad_mask"],
        network_condition_kwargs={"feats": feats},
        ctx=None,
        potential=None,
        config=cfg_base,
    )
    res_alpha0 = sampler.sample(
        atom_mask=feats["atom_pad_mask"],
        network_condition_kwargs={"feats": feats},
        ctx=ctx,
        potential=pot,
        config=cfg_base,
    )
    max_diff = (res_unguided.coords - res_alpha0.coords).abs().max().item()
    assert max_diff < 1e-6, f"alpha=0 must match unguided path, got max_diff={max_diff}"


def test_tds_backprop_direct_x0_and_hybrid_converge_to_target():
    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=12, n_lig_atoms=2, pad_atoms=4)
    ctx = build_protein_context(feats, ref_coords=ref_coords)

    def _two_group_dist(coords: torch.Tensor, _ref: torch.Tensor, c) -> torch.Tensor:
        idx_a = c.residue_ca_indices([1, 2, 3, 4]).to(coords.device)
        idx_b = c.residue_ca_indices([9, 10, 11, 12]).to(coords.device)
        com_a = coords[:, idx_a, :].mean(dim=-2)
        com_b = coords[:, idx_b, :].mean(dim=-2)
        return torch.sqrt(((com_a - com_b) ** 2).sum(dim=-1) + 1e-8)

    dom_cv = CustomCVWrapper(name="dom_dist", fn=_two_group_dist)
    base_dist = float(dom_cv.compute(ref_coords.unsqueeze(0), ref_coords, ctx).item())
    target_beta = base_dist + 4.0

    pot = CompositePotential(
        [
            WeightedCVTerm(
                cv=dom_cv,
                potential_form=PotentialFormSpec(kind="harmonic", beta=target_beta),
                weight_schedule=ConstantSchedule(1.0),
            )
        ]
    )

    # Unguided baseline
    mock_base = MockAtomDiffusion(ref_coords, sigma_prior=3.0)
    res_base = GuidedAtomDiffusionSampler(mock_base).sample(
        atom_mask=feats["atom_pad_mask"],
        network_condition_kwargs={"feats": feats},
        ctx=ctx,
        potential=None,
        config=SteeringConfig(
            mode="tds_backprop",
            num_sampling_steps=25,
            num_particles=4,
            alpha=0.0,
            use_fk_resampling=False,
            micro_batch_size=2,
            seed=7,
        ),
    )
    base_sampled_dist = float(dom_cv.compute(res_base.coords, ref_coords, ctx).mean().item())

    # 1. tds_backprop mode
    mock_tds = MockAtomDiffusion(ref_coords, sigma_prior=3.0)
    res_tds = GuidedAtomDiffusionSampler(mock_tds).sample(
        atom_mask=feats["atom_pad_mask"],
        network_condition_kwargs={"feats": feats},
        ctx=ctx,
        potential=pot,
        config=SteeringConfig(
            mode="tds_backprop",
            num_sampling_steps=25,
            num_particles=5,
            alpha=3.0,
            tstart=25,
            tstop=5,
            use_fk_resampling=True,
            fk_lambda=0.5,
            ess_threshold=1.0 / 3.0,
            micro_batch_size=2,  # non-divisible chunking test: 5 -> [2, 2, 1]
            inference_checkpointing=True,
            seed=7,
        ),
    )
    tds_dist = float(res_tds.cv_values["dom_dist"].mean())
    assert abs(tds_dist - target_beta) < abs(base_sampled_dist - target_beta)
    assert abs(tds_dist - target_beta) < 1.2, f"TDS did not converge: {tds_dist} vs {target_beta}"
    # Verify micro-batching respected max chunk size 2 and guard restored flags
    assert max(mock_tds.call_batch_sizes) <= 2
    assert not mock_tds.score_model.token_transformer.activation_checkpointing
    assert mock_tds.score_model.linear.weight.requires_grad
    # Outside guidance window (last 4 steps rev_t=4,3,2,1 => 4*3=12 calls) must be no_grad
    assert all(not g for g in mock_tds.grad_enabled_calls[-12:])

    # 2. direct_x0 mode (never enables grad inside denoiser)
    mock_dx0 = MockAtomDiffusion(ref_coords, sigma_prior=3.0)
    res_dx0 = GuidedAtomDiffusionSampler(mock_dx0).sample(
        atom_mask=feats["atom_pad_mask"],
        network_condition_kwargs={"feats": feats},
        ctx=ctx,
        potential=pot,
        config=SteeringConfig(
            mode="direct_x0",
            num_sampling_steps=25,
            num_particles=4,
            alpha=2.0,
            direct_x0_step_size=0.3,
            direct_x0_gd_steps=5,
            tstart=25,
            tstop=3,
            use_fk_resampling=True,
            fk_lambda=0.5,
            micro_batch_size=2,
            seed=7,
        ),
    )
    dx0_dist = float(res_dx0.cv_values["dom_dist"].mean())
    assert not any(mock_dx0.grad_enabled_calls), "direct_x0 must not enable grad in denoiser"
    assert abs(dx0_dist - target_beta) < abs(base_sampled_dist - target_beta)
    assert abs(dx0_dist - target_beta) < 1.5, f"direct_x0 did not converge: {dx0_dist} vs {target_beta}"

    # 3. hybrid mode with dummy native physical potential
    mock_hyb = MockAtomDiffusion(ref_coords, sigma_prior=3.0)
    sampler_hyb = GuidedAtomDiffusionSampler(mock_hyb)
    dummy_pot = _DummyNativePotential()
    sampler_hyb._build_native_potentials = lambda _cfg: [dummy_pot]  # type: ignore[method-assign]
    res_hyb = sampler_hyb.sample(
        atom_mask=feats["atom_pad_mask"],
        network_condition_kwargs={"feats": feats},
        ctx=ctx,
        potential=pot,
        config=SteeringConfig(
            mode="hybrid",
            num_sampling_steps=25,
            num_particles=4,
            alpha=3.0,
            tstart=25,
            tstop=5,
            num_gd_steps=2,
            use_fk_resampling=True,
            fk_lambda=0.5,
            micro_batch_size=2,
            seed=7,
        ),
    )
    hyb_dist = float(res_hyb.cv_values["dom_dist"].mean())
    assert dummy_pot.grad_calls > 0
    assert abs(hyb_dist - target_beta) < 1.5, f"hybrid did not converge: {hyb_dist} vs {target_beta}"
    assert "ess_trace" in res_hyb.traces
    assert "cv_trace/dom_dist" in res_hyb.traces


def test_fk_ll_weight_and_min_noise_var_guard():
    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=10, n_lig_atoms=2, pad_atoms=4)
    ctx = build_protein_context(feats, ref_coords=ref_coords)
    cv = RMSDCollectiveVariable(name="rmsd_ss", structured_only=True)
    pot = CompositePotential(
        [WeightedCVTerm(cv=cv, potential_form=PotentialFormSpec(kind="harmonic", beta=3.0))]
    )

    # Very high min_noise_var_for_fk disables resampling at low-noise steps
    mock_ad = MockAtomDiffusion(ref_coords, sigma_prior=3.0)
    res_high_thresh = GuidedAtomDiffusionSampler(mock_ad).sample(
        atom_mask=feats["atom_pad_mask"],
        network_condition_kwargs={"feats": feats},
        ctx=ctx,
        potential=pot,
        config=SteeringConfig(
            mode="tds_backprop",
            num_sampling_steps=15,
            num_particles=4,
            alpha=5.0,
            gamma_mode="always_nonzero",
            tstart=15,
            tstop=0,
            use_fk_resampling=True,
            fk_lambda=2.0,
            fk_ll_weight=0.0,
            min_noise_var_for_fk=1e6,  # higher than every step's noise_var
            ess_threshold=0.99,
            micro_batch_size=2,
            seed=42,
        ),
    )
    assert len(res_high_thresh.traces["resample_steps"]) == 0
    assert torch.isfinite(res_high_thresh.coords).all()

    # With fk_ll_weight=1.0 and low min_noise_var_for_fk, Radon-Nikodym term stays finite
    mock_ad2 = MockAtomDiffusion(ref_coords, sigma_prior=3.0)
    res_rn = GuidedAtomDiffusionSampler(mock_ad2).sample(
        atom_mask=feats["atom_pad_mask"],
        network_condition_kwargs={"feats": feats},
        ctx=ctx,
        potential=pot,
        config=SteeringConfig(
            mode="tds_backprop",
            num_sampling_steps=15,
            num_particles=4,
            alpha=5.0,
            gamma_mode="always_nonzero",
            tstart=15,
            tstop=0,
            use_fk_resampling=True,
            fk_lambda=1.0,
            fk_ll_weight=1.0,
            min_noise_var_for_fk=0.1,
            ess_threshold=1.0 / 3.0,
            micro_batch_size=2,
            seed=42,
        ),
    )
    assert torch.isfinite(res_rn.coords).all()


def test_tds_max_step_drift_rms_prevents_explosion():
    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=12, n_lig_atoms=0, pad_atoms=4)
    ctx = build_protein_context(feats, ref_coords=ref_coords)

    # Deliberately huge-scale Frobenius projection CV (mirrors fs_4zrb R1 explosion mode)
    def _huge_grad_cv(coords: torch.Tensor, ref: torch.Tensor, c) -> torch.Tensor:
        ca = c.ca_idx.to(coords.device)
        return 50.0 * (coords[:, ca[-1], :] - coords[:, ca[0], :]).pow(2).sum(dim=-1).sqrt()

    pot = CompositePotential(
        [
            WeightedCVTerm(
                cv=CustomCVWrapper(name="huge_cv", fn=_huge_grad_cv),
                potential_form=PotentialFormSpec(kind="harmonic", beta=10.0),
            )
        ]
    )
    mock_ad = MockAtomDiffusion(ref_coords, sigma_prior=3.0)
    res_capped = GuidedAtomDiffusionSampler(mock_ad).sample(
        atom_mask=feats["atom_pad_mask"],
        network_condition_kwargs={"feats": feats},
        ctx=ctx,
        potential=pot,
        config=SteeringConfig(
            mode="tds_backprop",
            num_sampling_steps=15,
            num_particles=3,
            alpha=200.0,
            tstart=15,
            tstop=1,
            grad_clip_norm=None,
            max_step_drift_rms=15.0,
            use_fk_resampling=False,
            micro_batch_size=3,
            seed=42,
        ),
    )
    assert torch.isfinite(res_capped.coords).all()
    max_rad = float(res_capped.coords[:, ctx.ca_idx, :].abs().max().item())
    assert max_rad < 200.0, f"max_step_drift_rms failed to bound explosion: max_rad={max_rad}"

