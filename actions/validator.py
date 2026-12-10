"""Strict semantic and physical parameter validator for Agent ``SamplingAction`` objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from boltz.data import const
from engine.context import ProteinContext
from actions.schema import SamplingAction


@dataclass
class ValidationResult:
    """Outcome of validating a ``SamplingAction`` against schema and protein bounds."""

    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def raise_if_invalid(self) -> None:
        if not self.valid:
            msg = "SamplingAction validation failed:\n- " + "\n- ".join(self.errors)
            raise ValueError(msg)


def _check_residue_ids(
    residues: list[int],
    valid_res_set: set[int],
    label: str,
    errors: list[str],
) -> None:
    if not residues:
        errors.append(f"{label} must not be empty when specified.")
        return
    missing = [r for r in residues if int(r) not in valid_res_set]
    if missing:
        sample = missing[:5]
        errors.append(f"{label} contains out-of-range residue IDs: {sample} (total {len(missing)}).")


def validate_action(
    action: SamplingAction,
    ctx: Optional[ProteinContext] = None,
    max_total_samples: int = 256,
) -> ValidationResult:
    """Validate mandatory rationale, parameter bounds, residue masks, and relay paths."""
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Mandatory Rationale check
    r = action.rationale
    if len(r.diagnosis.strip()) < 5:
        errors.append("rationale.diagnosis must be a non-empty explanation (>= 5 chars).")
    if len(r.hypothesis.strip()) < 5:
        errors.append("rationale.hypothesis must be a non-empty explanation (>= 5 chars).")
    if len(r.expected_effect.strip()) < 5:
        errors.append("rationale.expected_effect must be a non-empty explanation (>= 5 chars).")

    if action.stop:
        if not action.stop_reason.strip():
            warnings.append("stop=True without explicit stop_reason; using rationale.diagnosis.")
        return ValidationResult(valid=(len(errors) == 0), errors=errors, warnings=warnings)

    # 2. Must specify at least one CV (built-in or custom) unless doing unguided alpha=0 baseline
    if not action.cvs and action.custom_cv is None and action.steering.alpha > 0.0:
        errors.append("At least one CV (`cvs` or `custom_cv`) is required when steering.alpha > 0.")

    # 3. Steering parameter bounds
    sc = action.steering
    if not (0.0 <= sc.alpha <= 500.0):
        errors.append(f"steering.alpha={sc.alpha} out of safe range [0, 500].")
    if not (0.5 <= sc.step_scale <= 2.5):
        errors.append(f"steering.step_scale={sc.step_scale} out of safe range [0.5, 2.5].")
    if sc.tstart > sc.num_sampling_steps:
        errors.append(
            f"steering.tstart={sc.tstart} exceeds num_sampling_steps={sc.num_sampling_steps}."
        )
    if sc.grad_clip_norm is not None and sc.grad_clip_norm <= 0.0:
        errors.append(f"steering.grad_clip_norm must be positive or None, got {sc.grad_clip_norm}.")
    if sc.num_particles > 64:
        errors.append(f"steering.num_particles={sc.num_particles} exceeds max 64.")

    # Compute total sample budget
    n_targets = len(action.beta_values) if action.beta_values else 1
    total_samples = n_targets * sc.num_particles
    if total_samples > max_total_samples:
        errors.append(
            f"Total sample budget ({n_targets} targets x {sc.num_particles} particles = {total_samples}) "
            f"exceeds max_total_samples={max_total_samples}."
        )

    # 4. Native Boltz-2 knobs
    knobs = action.native_knobs
    if knobs.method is not None and knobs.method.lower() not in const.method_types_ids:
        errors.append(
            f"Unsupported native_knobs.method='{knobs.method}'. "
            f"Supported: {sorted(const.method_types_ids.keys())}"
        )
    if not (1 <= knobs.num_gd_steps <= 50):
        errors.append(f"native_knobs.num_gd_steps={knobs.num_gd_steps} out of range [1, 50].")

    # 5. Relay reference CIF check
    if action.relay_ref_cif is not None:
        if not Path(action.relay_ref_cif).expanduser().exists():
            errors.append(f"relay_ref_cif does not exist: {action.relay_ref_cif}")

    # 6. CV specs & context-aware residue validation
    valid_res_set: Optional[set[int]] = None
    if ctx is not None:
        prot_res = (
            ctx.prot_res_id if ctx.prot_res_id is not None else ctx.atom_res_id[ctx.ca_idx]
        )
        valid_res_set = {int(x) for x in prot_res.detach().cpu().tolist()}

    seen_names: set[str] = set()
    for cv in action.cvs:
        if cv.name in seen_names:
            errors.append(f"Duplicate CV name: '{cv.name}'.")
        seen_names.add(cv.name)

        if cv.potential.kind == "flat_bottom" and cv.potential.low > cv.potential.high:
            errors.append(
                f"CV '{cv.name}' flat_bottom potential has low={cv.potential.low} > high={cv.potential.high}."
            )

        if valid_res_set is not None:
            for key in ("subset_residues", "align_residues", "group_a_residues", "group_b_residues", "lining_residues"):
                if key in cv.params and cv.params[key] is not None:
                    _check_residue_ids(cv.params[key], valid_res_set, f"CV '{cv.name}'.{key}", errors)

        if ctx is not None and cv.cv_type == "pocket_volume_proxy":
            has_lining = (ctx.lining_idx is not None and ctx.lining_idx.numel() > 0) or (
                "lining_residues" in cv.params and cv.params["lining_residues"]
            )
            if not has_lining:
                errors.append(
                    f"CV '{cv.name}' (pocket_volume_proxy) requires ligand lining atoms or explicit `lining_residues`."
                )

    if action.custom_cv is not None:
        if action.custom_cv.name in seen_names:
            errors.append(f"Duplicate CV name with custom_cv: '{action.custom_cv.name}'.")
        if not action.custom_cv.source_code.strip():
            errors.append("custom_cv.source_code must not be empty.")

    # Helpful soft warnings for 16 GB VRAM & global RMSD stability
    if ctx is not None and ctx.num_protein_residues >= 350 and sc.micro_batch_size > 2 and sc.mode != "direct_x0":
        warnings.append(
            f"micro_batch_size={sc.micro_batch_size} on {ctx.num_protein_residues} aa protein may spike VRAM; consider <= 2."
        )
    if (
        ctx is not None
        and ctx.num_protein_residues >= 300
        and any(c.cv_type == "rmsd" for c in action.cvs)
        and sc.fk_ll_weight > 0.0
    ):
        warnings.append(
            "fk_ll_weight > 0 with global RMSD on large proteins can cause high-dim ll_diff to dominate scalar log_G."
        )

    return ValidationResult(valid=(len(errors) == 0), errors=errors, warnings=warnings)
