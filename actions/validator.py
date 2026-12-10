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
    if sc.alpha > 0.0 and sc.num_sampling_steps >= 20 and (sc.tstart - sc.tstop) < 5:
        errors.append(
            f"Guidance window [tstart={sc.tstart}, tstop={sc.tstop}] covers only {sc.tstart - sc.tstop + 1} "
            f"step(s) out of {sc.num_sampling_steps}. Reverse step rev_t counts DOWN from num_sampling_steps "
            f"(high noise, global motion) to 1 (low noise, local refinement); typically set tstart={sc.num_sampling_steps} "
            f"and tstop=2..8."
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
        if cv.cv_type != "rmsd":
            errors.append(
                f"CV '{cv.name}' uses unsupported built-in cv_type='{cv.cv_type}'. "
                "Only 'rmsd' is built in; implement protein-specific CVs via `custom_cv`."
            )
        if cv.name in seen_names:
            errors.append(f"Duplicate CV name: '{cv.name}'.")
        seen_names.add(cv.name)

        if cv.potential.kind == "flat_bottom" and cv.potential.low > cv.potential.high:
            errors.append(
                f"CV '{cv.name}' flat_bottom potential has low={cv.potential.low} > high={cv.potential.high}."
            )

        if valid_res_set is not None:
            for key in ("subset_residues", "align_residues"):
                if key in cv.params and cv.params[key] is not None:
                    _check_residue_ids(cv.params[key], valid_res_set, f"CV '{cv.name}'.{key}", errors)

    if action.custom_cv is not None:
        if action.custom_cv.name in seen_names:
            errors.append(f"Duplicate CV name with custom_cv: '{action.custom_cv.name}'.")
        if not action.custom_cv.source_code.strip():
            errors.append("custom_cv.source_code must not be empty.")
        if (
            action.custom_cv.potential.kind == "flat_bottom"
            and action.custom_cv.potential.low > action.custom_cv.potential.high
        ):
            errors.append(
                f"custom_cv '{action.custom_cv.name}' flat_bottom potential has "
                f"low={action.custom_cv.potential.low} > high={action.custom_cv.potential.high}."
            )

    # Check beta_values compatibility with primary CV potential form
    if action.beta_values:
        if action.custom_cv is not None and action.custom_cv.potential.kind == "harmonic":
            primary_pot = action.custom_cv.potential
        elif action.cvs:
            primary_pot = action.cvs[0].potential
        elif action.custom_cv is not None:
            primary_pot = action.custom_cv.potential
        else:
            primary_pot = None
        if primary_pot is not None and primary_pot.kind != "harmonic":
            errors.append(
                f"`beta_values` sweeps harmonic target `beta`, but primary CV uses "
                f"potential.kind='{primary_pot.kind}'. Either set primary potential.kind='harmonic' "
                f"or set `beta_values=None`."
            )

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
