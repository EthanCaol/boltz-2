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


class DomainDistanceCV(CollectiveVariable):
    """Euclidean distance between centers of mass of two residue/atom groups."""

    def __init__(
        self,
        name: str = "domain_distance",
        group_a_residues: Optional[Sequence[int]] = None,
        group_b_residues: Optional[Sequence[int]] = None,
        group_a_chain_id: Optional[int] = None,
        group_b_chain_id: Optional[int] = None,
        group_a_atom_indices: Optional[Sequence[int]] = None,
        group_b_atom_indices: Optional[Sequence[int]] = None,
        use_ca_only: bool = True,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(name=name)
        self.group_a_residues = list(group_a_residues) if group_a_residues is not None else None
        self.group_b_residues = list(group_b_residues) if group_b_residues is not None else None
        self.group_a_chain_id = group_a_chain_id
        self.group_b_chain_id = group_b_chain_id
        self.group_a_atom_indices = (
            list(group_a_atom_indices) if group_a_atom_indices is not None else None
        )
        self.group_b_atom_indices = (
            list(group_b_atom_indices) if group_b_atom_indices is not None else None
        )
        self.use_ca_only = use_ca_only
        self.eps = float(eps)

    def _select_indices(
        self,
        ctx: ProteinContext,
        residues: Optional[Sequence[int]],
        chain_id: Optional[int],
        atom_indices: Optional[Sequence[int]],
        device: torch.device,
    ) -> Tensor:
        if atom_indices is not None:
            idx = torch.tensor(atom_indices, dtype=torch.long, device=device)
        elif residues is not None:
            if self.use_ca_only:
                idx = ctx.residue_ca_indices(residues, chain_id=chain_id).to(device)
            else:
                mask = ctx.residue_atom_mask(residues, chain_id=chain_id).to(device)
                idx = torch.where(mask)[0]
        else:
            msg = "DomainDistanceCV requires either residue lists or atom index lists for both groups."
            raise ValueError(msg)
        if idx.numel() == 0:
            msg = f"Empty atom selection in DomainDistanceCV({self.name})."
            raise ValueError(msg)
        return idx

    def compute(
        self,
        coords: Tensor,
        ref_coords: Optional[Tensor],  # noqa: ARG002
        ctx: ProteinContext,
    ) -> Tensor:
        device = coords.device
        idx_a = self._select_indices(
            ctx, self.group_a_residues, self.group_a_chain_id, self.group_a_atom_indices, device
        )
        idx_b = self._select_indices(
            ctx, self.group_b_residues, self.group_b_chain_id, self.group_b_atom_indices, device
        )
        com_a = coords[:, idx_a, :].mean(dim=-2)  # [B, 3]
        com_b = coords[:, idx_b, :].mean(dim=-2)  # [B, 3]
        diff = com_a - com_b
        return torch.sqrt((diff * diff).sum(dim=-1) + self.eps)


class PocketVolumeProxyCV(CollectiveVariable):
    """Differentiable pocket volume proxy via radius of gyration / radial expansion.

    Measures the radius of gyration (or mean radial distance) of pocket lining
    atoms (``lining_idx`` or custom residue selection) relative to either the
    ligand COM (if present and ``center_mode='ligand'``) or the lining COM.
    """

    def __init__(
        self,
        name: str = "pocket_volume_proxy",
        lining_residues: Optional[Sequence[int]] = None,
        chain_id: Optional[int] = None,
        metric: str = "rg",
        center_mode: str = "auto",
        eps: float = 1e-8,
    ) -> None:
        super().__init__(name=name)
        if metric not in ("rg", "mean_radius"):
            msg = f"Unsupported PocketVolumeProxyCV metric: {metric}"
            raise ValueError(msg)
        if center_mode not in ("auto", "lining", "ligand"):
            msg = f"Unsupported center_mode: {center_mode}"
            raise ValueError(msg)
        self.lining_residues = list(lining_residues) if lining_residues is not None else None
        self.chain_id = chain_id
        self.metric = metric
        self.center_mode = center_mode
        self.eps = float(eps)

    def compute(
        self,
        coords: Tensor,
        ref_coords: Optional[Tensor],  # noqa: ARG002
        ctx: ProteinContext,
    ) -> Tensor:
        device = coords.device
        if self.lining_residues is not None:
            # Prefer CB indices for lining residues
            prot_res = (
                ctx.prot_res_id if ctx.prot_res_id is not None else ctx.atom_res_id[ctx.ca_idx]
            ).to(device)
            res_set = torch.tensor(self.lining_residues, dtype=torch.long, device=device)
            sel = torch.isin(prot_res, res_set)
            if self.chain_id is not None:
                prot_ch = (
                    ctx.prot_res_chain_id
                    if ctx.prot_res_chain_id is not None
                    else ctx.atom_chain_id[ctx.ca_idx]
                ).to(device)
                sel = sel & (prot_ch == int(self.chain_id))
            idx = ctx.cb_idx.to(device)[sel]
        elif ctx.lining_idx is not None and ctx.lining_idx.numel() > 0:
            idx = ctx.lining_idx.to(device)
        else:
            msg = "PocketVolumeProxyCV requires ctx.lining_idx or explicit lining_residues."
            raise ValueError(msg)

        if idx.numel() == 0:
            msg = f"Empty lining selection in PocketVolumeProxyCV({self.name})."
            raise ValueError(msg)

        lining_xyz = coords[:, idx, :]  # [B, N_l, 3]
        use_lig_center = (
            self.center_mode == "ligand"
            or (self.center_mode == "auto" and ctx.lig_idx.numel() > 0)
        )
        if use_lig_center and ctx.lig_idx.numel() > 0:
            center = coords[:, ctx.lig_idx.to(device), :].mean(dim=-2, keepdim=True)  # [B, 1, 3]
        else:
            center = lining_xyz.mean(dim=-2, keepdim=True)  # [B, 1, 3]

        r_sq = (lining_xyz - center).pow(2).sum(dim=-1)  # [B, N_l]
        if self.metric == "rg":
            return torch.sqrt(r_sq.mean(dim=-1) + self.eps)
        return torch.sqrt(r_sq + self.eps).mean(dim=-1)


class LiningSoftContactCV(CollectiveVariable):
    """Smooth alignment-free contact count over critical CB-CB pocket lining pairs.

    Computes ``sum_{(i, j)} 1 / (1 + exp((d_ij - r0) / sigma))`` which avoids
    Kabsch alignment coupling and smoothly decreases as a cryptic pocket opens.
    """

    def __init__(
        self,
        name: str = "lining_soft_contact",
        pair_atom_indices: Optional[Sequence[tuple[int, int]]] = None,
        lining_residues: Optional[Sequence[int]] = None,
        chain_id: Optional[int] = None,
        r0: float = 8.0,
        sigma: float = 1.0,
        min_seq_sep: int = 3,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(name=name)
        self.pair_atom_indices = (
            [(int(i), int(j)) for i, j in pair_atom_indices]
            if pair_atom_indices is not None
            else None
        )
        self.lining_residues = list(lining_residues) if lining_residues is not None else None
        self.chain_id = chain_id
        self.r0 = float(r0)
        self.sigma = float(sigma)
        self.min_seq_sep = int(min_seq_sep)
        self.eps = float(eps)

    def _resolve_pairs(self, ctx: ProteinContext, device: torch.device) -> tuple[Tensor, Tensor]:
        if self.pair_atom_indices is not None:
            pairs = torch.tensor(self.pair_atom_indices, dtype=torch.long, device=device)
            return pairs[:, 0], pairs[:, 1]

        if self.lining_residues is not None:
            prot_res = (
                ctx.prot_res_id if ctx.prot_res_id is not None else ctx.atom_res_id[ctx.ca_idx]
            ).to(device)
            res_set = torch.tensor(self.lining_residues, dtype=torch.long, device=device)
            sel = torch.isin(prot_res, res_set)
            if self.chain_id is not None:
                prot_ch = (
                    ctx.prot_res_chain_id
                    if ctx.prot_res_chain_id is not None
                    else ctx.atom_chain_id[ctx.ca_idx]
                ).to(device)
                sel = sel & (prot_ch == int(self.chain_id))
            idx = ctx.cb_idx.to(device)[sel]
        elif ctx.lining_idx is not None and ctx.lining_idx.numel() >= 2:
            idx = ctx.lining_idx.to(device)
        else:
            msg = "LiningSoftContactCV requires pair_atom_indices, lining_residues, or ctx.lining_idx."
            raise ValueError(msg)

        N = int(idx.numel())
        if N < 2:
            msg = f"LiningSoftContactCV({self.name}) needs at least 2 atoms, got {N}."
            raise ValueError(msg)

        ii, jj = torch.triu_indices(N, N, offset=1, device=device)
        a_i = idx[ii]
        a_j = idx[jj]

        if self.min_seq_sep > 0:
            ch = ctx.atom_chain_id.to(device)
            rid = ctx.atom_res_id.to(device)
            keep = (ch[a_i] != ch[a_j]) | (torch.abs(rid[a_i] - rid[a_j]) >= self.min_seq_sep)
            if keep.any():
                a_i = a_i[keep]
                a_j = a_j[keep]
        return a_i, a_j

    def compute(
        self,
        coords: Tensor,
        ref_coords: Optional[Tensor],  # noqa: ARG002
        ctx: ProteinContext,
    ) -> Tensor:
        a_i, a_j = self._resolve_pairs(ctx, coords.device)
        diff = coords[:, a_i, :] - coords[:, a_j, :]  # [B, P_pairs, 3]
        dist = torch.sqrt((diff * diff).sum(dim=-1) + self.eps)  # [B, P_pairs]
        # 1 / (1 + exp((d - r0)/sigma)) = sigmoid(-(d - r0)/sigma)
        contacts = torch.sigmoid(-(dist - self.r0) / max(self.sigma, 1e-6))
        return contacts.sum(dim=-1)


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
    ) -> dict[str, Any]:
        """Run sandbox verification on shape, finiteness, autograd differentiability, and speed."""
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

        self._validated = True
        return {
            "name": self.name,
            "shape": tuple(out.shape),
            "elapsed_ms": elapsed_ms,
            "grad_norm": float(grad.norm().item()),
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
    """Instantiate a built-in ``CollectiveVariable`` from a serializable ``CVSpec``."""
    params = dict(spec.params)
    if spec.cv_type == "rmsd":
        return RMSDCollectiveVariable(name=spec.name, **params)
    if spec.cv_type == "domain_distance":
        return DomainDistanceCV(name=spec.name, **params)
    if spec.cv_type == "pocket_volume_proxy":
        return PocketVolumeProxyCV(name=spec.name, **params)
    if spec.cv_type == "lining_soft_contact":
        return LiningSoftContactCV(name=spec.name, **params)
    msg = f"Unsupported CVSpec.cv_type: {spec.cv_type}"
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
