"""Differentiable Collective Variables (CVs), potential forms, and CompositePotential."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import torch
from torch import Tensor

from engine.alignment import differentiable_rigid_align
from engine.config import CVSpec, PotentialFormSpec
from engine.context import ProteinContext
from engine.schedules import ConstantSchedule, Schedule, build_schedule

# Standardized custom CV function signature aligned with AGENT_DESIGN.md:
# (coords: Float[B, M, 3], ref_coords: Float[M, 3], ctx: ProteinContext) -> Float[B]
CustomCVFn = Callable[[Tensor, Tensor, ProteinContext], Tensor]


def evaluate_potential_form(cv_val: Tensor, form: PotentialFormSpec) -> Tensor:
    """Map scalar CV values ``[B]`` to scalar potential energies ``[B]``."""
    scale = float(form.scale)
    if form.kind == "harmonic":
        return scale * (cv_val - float(form.beta)).pow(2)
    if form.kind == "flat_bottom":
        low_pen = torch.relu(float(form.low) - cv_val)
        high_pen = torch.relu(cv_val - float(form.high))
        return scale * (low_pen.pow(2) + high_pen.pow(2))
    if form.kind == "linear_push":
        # Negative sign: positive `sign` pushes CV higher (energy decreases as CV increases)
        return -scale * float(form.sign) * cv_val
    msg = f"Unknown PotentialFormSpec.kind: {form.kind}"
    raise ValueError(msg)


class CollectiveVariable(ABC):
    """Base class for differentiable collective variables returning ``Float[B]``."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def compute(
        self,
        coords: Tensor,
        ref_coords: Optional[Tensor],
        ctx: ProteinContext,
    ) -> Tensor:
        """Compute per-particle scalar CV values of shape ``[B]``."""

    def __call__(
        self,
        coords: Tensor,
        ref_coords: Optional[Tensor],
        ctx: ProteinContext,
    ) -> Tensor:
        return self.compute(coords, ref_coords, ctx)


class RMSDCollectiveVariable(CollectiveVariable):
    """Differentiable Kabsch-aligned RMSD CV with decoupled align/measure domain support.

    Supports:
    - ``structured_only=True``: restrict to DSSP H/E atoms (fallback to all protein atoms if empty)
    - ``subset_residues``: measure RMSD only on specified 1-based residues
    - ``align_residues``: align on an independent core residue subset (core-shell decoupling)
    - ``use_ca_only``: compute CA-only RMSD instead of all heavy atoms
    - ``include_ligand``: include ligand atoms in measurement (and optional ``ligand_weight``)
    - ``atom_weights``: custom per-atom weights ``Float[M]``
    """

    def __init__(
        self,
        name: str = "rmsd",
        structured_only: bool = True,
        subset_residues: Optional[Sequence[int]] = None,
        align_residues: Optional[Sequence[int]] = None,
        chain_id: Optional[int] = None,
        align_chain_id: Optional[int] = None,
        use_ca_only: bool = False,
        include_ligand: bool = False,
        ligand_weight: float = 1.0,
        atom_weights: Optional[Tensor] = None,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(name=name)
        self.structured_only = structured_only
        self.subset_residues = list(subset_residues) if subset_residues is not None else None
        self.align_residues = list(align_residues) if align_residues is not None else None
        self.chain_id = chain_id
        self.align_chain_id = align_chain_id if align_chain_id is not None else chain_id
        self.use_ca_only = use_ca_only
        self.include_ligand = include_ligand
        self.ligand_weight = float(ligand_weight)
        self.atom_weights = atom_weights
        self.eps = float(eps)

    def _build_masks(
        self,
        ctx: ProteinContext,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor]:
        M = ctx.num_atoms
        base_valid = ctx.atom_pad_mask.to(device)
        if ctx.ref_matched_mask is not None:
            base_valid = base_valid & ctx.ref_matched_mask.to(device)

        ca_mask = torch.zeros(M, dtype=torch.bool, device=device)
        if ctx.ca_idx.numel() > 0:
            ca_mask[ctx.ca_idx.to(device)] = True

        # Measurement mask
        if self.subset_residues is not None:
            measure_mask = ctx.residue_atom_mask(
                self.subset_residues, chain_id=self.chain_id
            ).to(device)
        elif self.structured_only and ctx.ss_atom_mask.any():
            measure_mask = ctx.ss_atom_mask.to(device)
        else:
            measure_mask = ctx.protein_atom_mask.to(device)

        if self.use_ca_only:
            measure_mask = measure_mask & ca_mask
        if self.include_ligand:
            measure_mask = measure_mask | ctx.lig_atom_mask.to(device)
        measure_mask = measure_mask & base_valid

        if not measure_mask.any():
            # Fallback to all valid protein atoms or all valid atoms
            measure_mask = ctx.protein_atom_mask.to(device) & base_valid
            if not measure_mask.any():
                measure_mask = base_valid

        # Alignment mask (can differ from measurement mask for core-shell decoupling)
        if self.align_residues is not None:
            align_mask = ctx.residue_atom_mask(
                self.align_residues, chain_id=self.align_chain_id
            ).to(device)
            if self.use_ca_only:
                align_mask = align_mask & ca_mask
            align_mask = align_mask & base_valid
            if not align_mask.any():
                align_mask = measure_mask
        else:
            align_mask = measure_mask

        # Weights
        if self.atom_weights is not None:
            weights = self.atom_weights.to(device=device, dtype=dtype)
        else:
            weights = torch.ones(M, device=device, dtype=dtype)
            if self.include_ligand and self.ligand_weight != 1.0:
                weights = torch.where(
                    ctx.lig_atom_mask.to(device),
                    torch.full_like(weights, self.ligand_weight),
                    weights,
                )

        return align_mask, measure_mask, weights

    def compute(
        self,
        coords: Tensor,
        ref_coords: Optional[Tensor],
        ctx: ProteinContext,
    ) -> Tensor:
        target = ref_coords if ref_coords is not None else ctx.ref_coords
        if target is None:
            msg = "RMSDCollectiveVariable requires ref_coords (either argument or ctx.ref_coords)."
            raise ValueError(msg)

        device = coords.device
        dtype = coords.dtype
        align_mask, measure_mask, weights = self._build_masks(ctx, device, dtype)

        aligned = differentiable_rigid_align(
            mobile_coords=coords,
            target_coords=target.to(device=device, dtype=dtype),
            align_weights=weights,
            align_mask=align_mask,
        )

        tgt = target.to(device=device, dtype=dtype)
        if tgt.ndim == 2:
            tgt = tgt.unsqueeze(0)

        diff_sq = (aligned - tgt).pow(2).sum(dim=-1)  # [B, M]
        m_weights = weights * measure_mask.to(dtype=dtype)
        denom = m_weights.sum().clamp(min=self.eps)
        msd = (diff_sq * m_weights.unsqueeze(0)).sum(dim=-1) / denom
        return torch.sqrt(msd + self.eps)


class CustomCVWrapper(CollectiveVariable):
    """Wraps an Agent-generated ``custom_cv(coords, ref_coords, ctx)`` with sandbox checks."""

    def __init__(
        self,
        name: str,
        fn: CustomCVFn,
        max_step_ms: float = 500.0,
    ) -> None:
        super().__init__(name=name)
        self.fn = fn
        self.max_step_ms = float(max_step_ms)
        self._validated = False

    def validate(
        self,
        sample_coords: Tensor,
        ref_coords: Optional[Tensor],
        ctx: ProteinContext,
        check_se3_invariance: bool = True,
        se3_tol: float = 2e-2,
    ) -> dict[str, Any]:
        """Run sandbox verification on shape, finiteness, autograd, SE(3) invariance, and speed."""
        test_coords = sample_coords.detach().clone().float().requires_grad_(True)
        B = int(test_coords.shape[0])
        tgt = ref_coords if ref_coords is not None else ctx.ref_coords
        if tgt is None:
            tgt = torch.zeros_like(test_coords[0])

        t0 = time.perf_counter()
        with torch.enable_grad():
            out = self.fn(test_coords, tgt, ctx)
        if not isinstance(out, Tensor):
            msg = f"Custom CV '{self.name}' must return a torch.Tensor, got {type(out)}."
            raise TypeError(msg)
        if out.shape != (B,):
            msg = f"Custom CV '{self.name}' returned shape {tuple(out.shape)}, expected ({B},)."
            raise ValueError(msg)
        if not torch.isfinite(out).all():
            msg = f"Custom CV '{self.name}' returned non-finite values: {out.detach().cpu().tolist()}"
            raise ValueError(msg)
        if not out.requires_grad:
            msg = f"Custom CV '{self.name}' output is detached from coords (requires_grad=False)."
            raise ValueError(msg)

        grad = torch.autograd.grad(out.sum(), test_coords, allow_unused=False)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if grad is None or not torch.isfinite(grad).all():
            msg = f"Custom CV '{self.name}' produced None or non-finite gradients."
            raise ValueError(msg)
        if elapsed_ms > self.max_step_ms:
            msg = (
                f"Custom CV '{self.name}' exceeded latency limit: "
                f"{elapsed_ms:.1f} ms > {self.max_step_ms:.1f} ms."
            )
            raise TimeoutError(msg)

        # Verify SE(3) invariance (Boltz-2 applies random rigid rotations/translations every step)
        se3_max_diff = 0.0
        if check_se3_invariance:
            with torch.no_grad():
                dev = test_coords.device
                # Fixed deterministic proper rotation matrix (det=+1) + translation
                ang1, ang2 = 1.13, -0.77
                c1, s1 = float(torch.cos(torch.tensor(ang1))), float(torch.sin(torch.tensor(ang1)))
                c2, s2 = float(torch.cos(torch.tensor(ang2))), float(torch.sin(torch.tensor(ang2)))
                Rz = torch.tensor([[c1, -s1, 0.0], [s1, c1, 0.0], [0.0, 0.0, 1.0]], device=dev)
                Rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, c2, -s2], [0.0, s2, c2]], device=dev)
                R = Rz @ Rx
                trans = torch.tensor([13.7, -8.4, 5.2], device=dev).view(1, 1, 3)
                rot_coords = test_coords.detach() @ R.T + trans
                out_rot = self.fn(rot_coords, tgt, ctx)
                scale_ref = out.detach().abs().max().clamp(min=1.0)
                se3_max_diff = float((out_rot - out.detach()).abs().max().item())
                if se3_max_diff > se3_tol * float(scale_ref.item()):
                    msg = (
                        f"Custom CV '{self.name}' is NOT SE(3) rotation/translation invariant "
                        f"(max delta={se3_max_diff:.4f} under rigid transform). "
                        "Boltz-2 applies random SE(3) augmentation every diffusion step; "
                        "use internal distances/angles or call `differentiable_rigid_align(coords, ref_coords, ...)` first."
                    )
                    raise ValueError(msg)

        with torch.no_grad():
            ref_val = self.fn(tgt.detach().float().unsqueeze(0).to(test_coords.device), tgt.to(test_coords.device), ctx)
            ref_cv_val = float(ref_val[0].item()) if torch.isfinite(ref_val).all() else float("nan")

        self._validated = True
        return {
            "name": self.name,
            "shape": tuple(out.shape),
            "elapsed_ms": elapsed_ms,
            "grad_norm": float(grad.norm().item()),
            "ref_cv_value": ref_cv_val,
            "se3_max_diff": se3_max_diff,
        }

    def compute(
        self,
        coords: Tensor,
        ref_coords: Optional[Tensor],
        ctx: ProteinContext,
    ) -> Tensor:
        tgt = ref_coords if ref_coords is not None else ctx.ref_coords
        if tgt is None:
            tgt = torch.zeros_like(coords[0])
        out = self.fn(coords, tgt, ctx)
        if out.shape != (coords.shape[0],):
            msg = (
                f"Custom CV '{self.name}' returned shape {tuple(out.shape)}, "
                f"expected ({coords.shape[0]},)."
            )
            raise ValueError(msg)
        return out


@dataclass
class WeightedCVTerm:
    """One CV term inside a ``CompositePotential``."""

    cv: CollectiveVariable
    potential_form: PotentialFormSpec
    weight_schedule: Schedule = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.weight_schedule is None:
            self.weight_schedule = ConstantSchedule(1.0)


class CompositePotential:
    """Weighted sum of differentiable CV potentials evaluated at ``steering_t``."""

    def __init__(self, terms: Sequence[WeightedCVTerm]) -> None:
        self.terms = list(terms)

    def evaluate(
        self,
        coords: Tensor,
        ctx: ProteinContext,
        steering_t: float = 1.0,
        ref_coords: Optional[Tensor] = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute total scalar energy ``[B]`` and raw per-CV value dict ``{name: [B]}``."""
        B = coords.shape[0]
        total_energy = coords.new_zeros((B,))
        cv_values: dict[str, Tensor] = {}

        for term in self.terms:
            val = term.cv.compute(coords, ref_coords, ctx)
            cv_values[term.cv.name] = val
            w = term.weight_schedule.compute(steering_t)
            if w != 0.0:
                term_energy = evaluate_potential_form(val, term.potential_form)
                total_energy = total_energy + float(w) * term_energy

        return total_energy, cv_values

    def compute_cv_values(
        self,
        coords: Tensor,
        ctx: ProteinContext,
        ref_coords: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        """Evaluate raw CV values without energy aggregation."""
        return {
            term.cv.name: term.cv.compute(coords, ref_coords, ctx)
            for term in self.terms
        }

    def validate_custom_cvs(
        self,
        sample_coords: Tensor,
        ctx: ProteinContext,
        ref_coords: Optional[Tensor] = None,
    ) -> list[dict[str, Any]]:
        """Run sandbox self-check on all ``CustomCVWrapper`` terms."""
        reports = []
        for term in self.terms:
            if isinstance(term.cv, CustomCVWrapper):
                reports.append(term.cv.validate(sample_coords, ref_coords, ctx))
        return reports


def build_cv_from_spec(spec: CVSpec) -> CollectiveVariable:
    """Instantiate the built-in RMSD ``CollectiveVariable`` from a serializable ``CVSpec``."""
    params = dict(spec.params)
    if spec.cv_type == "rmsd":
        return RMSDCollectiveVariable(name=spec.name, **params)
    msg = (
        f"Unsupported built-in CVSpec.cv_type: '{spec.cv_type}'. "
        "Only default 'rmsd' is built in; define protein-specific CVs via `custom_cv`."
    )
    raise ValueError(msg)


def build_potential_from_specs(specs: Sequence[CVSpec]) -> CompositePotential:
    """Build a ``CompositePotential`` from a sequence of ``CVSpec`` objects."""
    terms: list[WeightedCVTerm] = []
    for spec in specs:
        cv = build_cv_from_spec(spec)
        if spec.weight_schedule is not None:
            sched = build_schedule(spec.weight_schedule, scale=spec.weight)
        else:
            sched = ConstantSchedule(spec.weight)
        terms.append(
            WeightedCVTerm(
                cv=cv,
                potential_form=spec.potential,
                weight_schedule=sched,
            )
        )
    return CompositePotential(terms)
