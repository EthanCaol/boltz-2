"""ActionExecutor: compiles validated SamplingAction objects and executes them on Boltz2GuidedRunner."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional

import numpy as np

from actions.sandbox import compile_and_validate_custom_cv
from actions.schema import SamplingAction
from actions.validator import ValidationResult, validate_action
from engine.config import PotentialFormSpec, SamplingResult, SteeringConfig
from engine.context import ProteinContext, build_protein_context
from engine.cv import (
    CompositePotential,
    WeightedCVTerm,
    build_potential_from_specs,
)
from engine.filtering import FilterConfig, evaluate_physical_filters
from engine.runner import Boltz2GuidedRunner, TrunkCache
from engine.schedules import ConstantSchedule, build_schedule


@dataclass
class CompiledActionPlan:
    """Validated, ready-to-execute artifacts compiled from a ``SamplingAction``."""

    steering_config: SteeringConfig
    potential: Optional[CompositePotential]
    primary_cv_name: Optional[str]
    beta_values: Optional[list[float]]
    ctx_for_run: ProteinContext
    validation: ValidationResult
    custom_cv_report: Optional[dict[str, Any]] = None


@dataclass
class ActionExecutionRecord:
    """Output bundle from executing a ``SamplingAction`` (with persisted artifact paths)."""

    round_idx: int
    action: SamplingAction
    validation: ValidationResult
    stopped: bool = False
    results_by_beta: dict[float, SamplingResult] = field(default_factory=dict)
    artifact_dir: Optional[Path] = None
    coords_npz_path: Optional[Path] = None
    custom_cv_report: Optional[dict[str, Any]] = None


def compile_action(
    action: SamplingAction,
    ctx: ProteinContext,
) -> CompiledActionPlan:
    """Validate and compile a ``SamplingAction`` into engine-native config, potential, and context."""
    val = validate_action(action, ctx=ctx)
    val.raise_if_invalid()

    # Merge native Boltz-2 physical knobs into SteeringConfig
    sc = replace(
        action.steering,
        use_native_physical_potentials=action.native_knobs.use_native_physical_potentials,
        use_native_contact_potentials=action.native_knobs.use_native_contact_potentials,
        num_gd_steps=action.native_knobs.num_gd_steps,
    )

    # Relay sampling: reload ProteinContext anchored on an intermediate high-quality .cif
    run_ctx = ctx
    if action.relay_ref_cif is not None:
        run_ctx = build_protein_context(
            feats=ctx.feats,
            ref_cif_path=action.relay_ref_cif,
        )
        run_ctx.pae_blocks = ctx.pae_blocks
        run_ctx.anm_modes = ctx.anm_modes
        run_ctx.geometric_lobes = ctx.geometric_lobes

    # Build CompositePotential: place custom_cv FIRST when it is harmonic or sole CV,
    # so `beta_values` naturally sweeps the primary harmonic CV.
    terms: list[WeightedCVTerm] = []
    builtin_terms = build_potential_from_specs(action.cvs).terms if action.cvs else []
    custom_term: Optional[WeightedCVTerm] = None
    custom_report: Optional[dict[str, Any]] = None
    if action.custom_cv is not None:
        wrapper, custom_report = compile_and_validate_custom_cv(
            source_code=action.custom_cv.source_code,
            ctx=run_ctx,
            name=action.custom_cv.name,
            max_step_ms=action.custom_cv.max_step_ms,
        )
        sched = (
            build_schedule(action.custom_cv.weight_schedule, scale=action.custom_cv.weight)
            if action.custom_cv.weight_schedule is not None
            else ConstantSchedule(action.custom_cv.weight)
        )
        custom_term = WeightedCVTerm(
            cv=wrapper,
            potential_form=action.custom_cv.potential,
            weight_schedule=sched,
        )

    if custom_term is not None and (
        not builtin_terms or action.custom_cv.potential.kind == "harmonic"  # type: ignore[union-attr]
    ):
        terms.append(custom_term)
        terms.extend(builtin_terms)
    else:
        terms.extend(builtin_terms)
        if custom_term is not None:
            terms.append(custom_term)

    potential = CompositePotential(terms) if terms else None
    primary_cv_name = terms[0].cv.name if terms else None

    return CompiledActionPlan(
        steering_config=sc,
        potential=potential,
        primary_cv_name=primary_cv_name,
        beta_values=list(action.beta_values) if action.beta_values else None,
        ctx_for_run=run_ctx,
        validation=val,
        custom_cv_report=custom_report,
    )


class ActionExecutor:
    """Executes validated ``SamplingAction`` objects on ``Boltz2GuidedRunner`` with full disk persistence."""

    def __init__(
        self,
        runner: Boltz2GuidedRunner,
        out_root: str | Path,
        compute_confidence: bool = True,
        save_cifs: bool = True,
        filter_config: Optional[FilterConfig] = None,
    ) -> None:
        self.runner = runner
        self.out_root = Path(out_root).expanduser()
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.compute_confidence = bool(compute_confidence)
        self.save_cifs = bool(save_cifs)
        self.filter_config = filter_config
        self._trunk_cache_by_method: dict[tuple[str, str], TrunkCache] = {}

    def _resolve_cache_for_method(
        self,
        cache: TrunkCache,
        method: Optional[str],
        offload_trunk_to_cpu: bool,
        ref_coords: Optional[Any] = None,
    ) -> TrunkCache:
        base_method = getattr(cache, "method", "x-ray diffraction").strip().lower()
        self._trunk_cache_by_method.setdefault((cache.target_id, base_method), cache)
        if not method:
            return cache
        req_method = method.strip().lower()
        key = (cache.target_id, req_method)
        if key in self._trunk_cache_by_method:
            return self._trunk_cache_by_method[key]
        if hasattr(self.runner, "rebuild_trunk_for_method"):
            print(
                f"[executor] Switching Boltz-2 method conditioning: '{base_method}' -> '{req_method}'",
                flush=True,
            )
            rebuilt = self.runner.rebuild_trunk_for_method(
                cache=cache,
                method=req_method,
                offload_trunk_to_cpu=offload_trunk_to_cpu,
                ref_coords=ref_coords,
            )
            self._trunk_cache_by_method[key] = rebuilt
            return rebuilt
        return cache

    def execute(
        self,
        round_idx: int,
        action: SamplingAction,
        cache: TrunkCache,
        ctx: ProteinContext,
    ) -> ActionExecutionRecord:
        """Validate, compile, run sampling, and persist full 3D coordinates + metadata to disk."""
        val = validate_action(action, ctx=ctx)
        val.raise_if_invalid()

        round_dir = self.out_root / f"round_{round_idx:02d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        (round_dir / "action.json").write_text(action.to_json(indent=2), encoding="utf-8")

        if action.stop:
            return ActionExecutionRecord(
                round_idx=round_idx,
                action=action,
                validation=val,
                stopped=True,
                artifact_dir=round_dir,
            )

        plan = compile_action(action, ctx=ctx)
        active_cache = self._resolve_cache_for_method(
            cache=cache,
            method=action.native_knobs.method,
            offload_trunk_to_cpu=plan.steering_config.offload_trunk_to_cpu,
            ref_coords=plan.ctx_for_run.ref_coords,
        )
        results_by_beta: dict[float, SamplingResult] = {}

        if plan.beta_values and plan.potential is not None and len(plan.potential.terms) >= 1:
            # Sweep the primary term's harmonic beta while preserving any auxiliary composite terms
            for idx, beta_val in enumerate(plan.beta_values):
                beta_f = float(beta_val)
                terms_for_beta = list(plan.potential.terms)
                primary = terms_for_beta[0]
                terms_for_beta[0] = WeightedCVTerm(
                    cv=primary.cv,
                    potential_form=PotentialFormSpec(
                        kind=primary.potential_form.kind,
                        beta=beta_f,
                        low=primary.potential_form.low,
                        high=primary.potential_form.high,
                        sign=primary.potential_form.sign,
                        scale=primary.potential_form.scale,
                    ),
                    weight_schedule=primary.weight_schedule,
                )
                pot_b = CompositePotential(terms_for_beta)
                p_override = (
                    int(action.particles_per_beta[str(beta_val)])
                    if action.particles_per_beta and str(beta_val) in action.particles_per_beta
                    else plan.steering_config.num_particles
                )
                step_cfg = replace(
                    plan.steering_config,
                    num_particles=p_override,
                    seed=(plan.steering_config.seed + idx if plan.steering_config.seed is not None else None),
                )
                res = self.runner.sample_with_cv(
                    cache=active_cache,
                    ctx=plan.ctx_for_run,
                    potential=pot_b,
                    config=step_cfg,
                    compute_confidence=False,
                    filter_config=self.filter_config,
                )
                res.metadata["beta"] = beta_f
                results_by_beta[beta_f] = res

            if self.compute_confidence:
                for beta_f, res in results_by_beta.items():
                    res.confidence = self.runner.score_confidence(
                        active_cache, res.coords, offload_after=False
                    )
                    res.filter_report = evaluate_physical_filters(
                        coords=res.coords,
                        ctx=plan.ctx_for_run,
                        plddt=res.confidence.get("plddt"),
                        ref_plddt=active_cache.ref_plddt,
                        config=self.filter_config,
                    )
                if plan.steering_config.offload_trunk_to_cpu:
                    self.runner._set_stage_residency("diffusion")  # noqa: SLF001
        else:
            res = self.runner.sample_with_cv(
                cache=active_cache,
                ctx=plan.ctx_for_run,
                potential=plan.potential,
                config=plan.steering_config,
                compute_confidence=self.compute_confidence,
                filter_config=self.filter_config,
            )
            beta_key = (
                float(plan.potential.terms[0].potential_form.beta)
                if plan.potential is not None and plan.potential.terms
                else 0.0
            )
            res.metadata["beta"] = beta_key
            results_by_beta[beta_key] = res

        # Persist ALL 3D coordinates (.npz) + reference + metadata (AGENTS.md rule 5)
        coords_list = []
        betas_list = []
        ca_idx_np = plan.ctx_for_run.ca_idx.detach().cpu().numpy()
        for beta_f, res in results_by_beta.items():
            c_np = res.coords.detach().cpu().numpy().astype(np.float32)
            coords_list.append(c_np)
            betas_list.extend([beta_f] * c_np.shape[0])
            if self.save_cifs:
                tag = f"beta_{beta_f:.2f}".replace(".", "p")
                self.runner.save_results(res, active_cache, out_dir=round_dir, tag=tag)

        all_coords = np.concatenate(coords_list, axis=0)
        npz_path = round_dir / "ensemble_coords.npz"
        save_kwargs: dict[str, Any] = {
            "sample_coords": all_coords,
            "sample_ca": all_coords[:, ca_idx_np, :],
            "sample_betas": np.asarray(betas_list, dtype=np.float32),
            "ca_idx": ca_idx_np,
            "atom_pad_mask": plan.ctx_for_run.atom_pad_mask.detach().cpu().numpy(),
        }
        if plan.ctx_for_run.ref_coords is not None:
            ref_np = plan.ctx_for_run.ref_coords.detach().cpu().numpy().astype(np.float32)
            save_kwargs["ref_coords"] = ref_np
            save_kwargs["ref_ca"] = ref_np[ca_idx_np]
        np.savez_compressed(npz_path, **save_kwargs)

        summary_payload = {
            "round_idx": round_idx,
            "native_method": getattr(active_cache, "method", "x-ray diffraction"),
            "coords_npz": str(npz_path),
            "custom_cv_report": plan.custom_cv_report,
            "per_beta": {str(b): r.summary_dict() for b, r in results_by_beta.items()},
        }
        (round_dir / "execution_summary.json").write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        return ActionExecutionRecord(
            round_idx=round_idx,
            action=action,
            validation=val,
            stopped=False,
            results_by_beta=results_by_beta,
            artifact_dir=round_dir,
            coords_npz_path=npz_path,
            custom_cv_report=plan.custom_cv_report,
        )
