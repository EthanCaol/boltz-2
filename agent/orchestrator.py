"""AdaptiveSamplingAgent: closed-loop LLM orchestrator over perception, knowledge, actions, and engine."""

from __future__ import annotations

import json
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from actions.executor import ActionExecutor, compile_action
from actions.sandbox import SandboxSecurityError
from actions.schema import SamplingAction, get_action_json_schema
from actions.validator import validate_action
from agent.config import AgentLoopConfig, LLMConfig
from agent.llm_client import LLMResponse, OpenAICompatibleLLMClient
from agent.prompts import (
    build_retry_feedback_prompt,
    build_round_user_prompt,
    build_system_prompt,
)
from custom_cvs.store import CustomCVStore, DesignedCVRecord
from engine.config import SamplingResult
from engine.context import ProteinContext
from engine.runner import Boltz2GuidedRunner, TrunkCache
from knowledge.assembler import ContextAssembler
from knowledge.case_base import CaseBase, distill_case_from_round
from knowledge.memory import WorkingMemory
from perception.anatomy import analyze_static_anatomy
from perception.anm import ANMAnalysisResult
from perception.ensemble import diagnose_ensemble
from perception.report import EnsembleDiagnosticReport, StaticAnatomyReport


@dataclass
class AgentRoundSummary:
    """Compact summary of one completed Agent round."""

    round_idx: int
    stopped: bool
    stop_reason: str = ""
    retries_used: int = 0
    cv_names: list[str] = field(default_factory=list)
    custom_cv_file: Optional[str] = None
    ref_cv_value: Optional[float] = None
    artifact_dir: Optional[str] = None
    coords_npz_path: Optional[str] = None
    pass_rate: Optional[float] = None
    rmsf_global_mean: Optional[float] = None
    rmsf_pocket_fraction: Optional[float] = None
    pc1_beta_spearman: Optional[float] = None
    diagnostic_flags: list[str] = field(default_factory=list)
    affinity_by_beta: Optional[dict[str, dict[str, float]]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _select_representative_per_beta(
    results_by_beta: dict[float, SamplingResult],
) -> tuple[list[float], list[Any]]:
    """Pick one highest-quality conformation tensor `[M, 3]` per sorted beta for affinity scoring."""
    betas_sorted: list[float] = []
    coords_list: list[Any] = []
    for beta_f, res in sorted(results_by_beta.items(), key=lambda kv: float(kv[0])):
        P = int(res.coords.shape[0])
        if P == 0:
            continue
        per_s = (res.filter_report or {}).get("per_sample", [])
        passing_idxs = [i for i, item in enumerate(per_s) if item.get("passed", False)]
        cand_idxs = passing_idxs if passing_idxs else list(range(P))

        best_idx = cand_idxs[0]
        if res.confidence:
            score_tensor = res.confidence.get("complex_plddt")
            if score_tensor is None:
                score_tensor = res.confidence.get("confidence_score")
            if score_tensor is not None:
                scores = score_tensor.detach().cpu().float().reshape(-1).tolist()
                if len(scores) >= P:
                    best_idx = max(cand_idxs, key=lambda idx: float(scores[idx]))

        betas_sorted.append(float(beta_f))
        coords_list.append(res.coords[best_idx].detach().cpu())
    return betas_sorted, coords_list


@dataclass
class AgentRunResult:
    """Complete output bundle from an end-to-end AdaptiveSamplingAgent run."""

    target_id: str
    out_dir: str
    rounds: list[AgentRoundSummary]
    designed_cvs: list[DesignedCVRecord]
    static_anatomy: StaticAnatomyReport
    working_memory_path: str
    summary_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "out_dir": self.out_dir,
            "rounds": [r.to_dict() for r in self.rounds],
            "designed_cvs": [c.to_dict() for c in self.designed_cvs],
            "working_memory_path": self.working_memory_path,
            "summary_path": self.summary_path,
        }


class AdaptiveSamplingAgent:
    """Multi-round LLM Agent that diagnoses a protein, designs custom CVs, and steers Boltz-2."""

    def __init__(
        self,
        runner: Boltz2GuidedRunner,
        llm_client: Optional[OpenAICompatibleLLMClient] = None,
        llm_config: Optional[LLMConfig] = None,
        loop_config: Optional[AgentLoopConfig] = None,
        assembler: Optional[ContextAssembler] = None,
        cv_store: Optional[CustomCVStore] = None,
    ) -> None:
        self.runner = runner
        self.loop_config = loop_config if loop_config is not None else AgentLoopConfig()
        self.llm_client = (
            llm_client
            if llm_client is not None
            else OpenAICompatibleLLMClient(llm_config or LLMConfig())
        )
        if assembler is not None:
            self.assembler = assembler
        elif self.loop_config.case_base_path:
            cb = CaseBase.load_or_create(self.loop_config.case_base_path, include_seeds=True)
            self.assembler = ContextAssembler(case_base=cb)
        else:
            self.assembler = ContextAssembler()
        self.cv_store = (
            cv_store
            if cv_store is not None
            else CustomCVStore(root_dir=self.loop_config.custom_cv_root)
        )
        self.tool_schema = get_action_json_schema()

    def _propose_valid_action(
        self,
        round_idx: int,
        messages: list[dict[str, Any]],
        ctx: ProteinContext,
        memory: WorkingMemory,
        trace_path: Optional[Path] = None,
    ) -> tuple[SamplingAction, LLMResponse, Optional[dict[str, Any]], list[dict[str, Any]], int]:
        """Call LLM with self-healing retry loop over schema, validator, and AST/autograd sandbox."""
        conv = list(messages)
        attempts_log: list[dict[str, Any]] = []
        max_attempts = 1 + int(self.loop_config.max_retries_per_round)

        # Hide `stop` / `stop_reason` from the tool schema on Round 1 when stopping is disallowed
        schema_for_round = json.loads(json.dumps(self.tool_schema))
        if round_idx == 1 and not self.loop_config.allow_stop_on_round_1:
            props = schema_for_round.get("properties", {})
            props.pop("stop", None)
            props.pop("stop_reason", None)

        last_errors: list[str] = []
        for attempt in range(1, max_attempts + 1):
            try:
                llm_resp = self.llm_client.propose_action(
                    messages=conv,
                    action_schema=schema_for_round,
                )
            except Exception as exc:
                err_msg = f"LLM call / JSON parsing error: {exc}"
                attempts_log.append(
                    {"attempt": attempt, "status": "rejected", "errors": [err_msg]}
                )
                last_errors = [err_msg]
                conv.append(
                    {
                        "role": "user",
                        "content": build_retry_feedback_prompt([err_msg]),
                    }
                )
                continue
            attempt_entry: dict[str, Any] = {
                "attempt": attempt,
                "llm_response": llm_resp.to_dict(),
                "errors": [],
            }

            errors: list[str] = []
            action: Optional[SamplingAction] = None
            custom_cv_report: Optional[dict[str, Any]] = None

            try:
                action = SamplingAction.from_dict(llm_resp.parsed_action)
            except Exception as exc:
                errors.append(f"SamplingAction deserialization error: {exc}")

            if action is not None:
                if round_idx == 1 and action.stop and not self.loop_config.allow_stop_on_round_1:
                    if action.custom_cv is not None or action.cvs:
                        action.stop = False
                        action.stop_reason = ""
                    else:
                        errors.append("Cannot set stop=true on Round 1; propose a concrete sampling action first.")

                val = validate_action(
                    action,
                    ctx=ctx,
                    max_total_samples=self.loop_config.max_total_samples_per_round,
                )
                if not val.valid:
                    errors.extend(val.errors)

                if not errors and not action.stop and memory.has_seen_action(action):
                    errors.append(
                        "Duplicate action signature detected: you already ran this exact configuration "
                        "in an earlier round. Modify your CV, target beta_values, or steering parameters."
                    )

                # Dry-run compile_action (AST audit + autograd check + ref_cv_value) before GPU run
                if not errors and not action.stop:
                    try:
                        plan = compile_action(action, ctx=ctx)
                        custom_cv_report = plan.custom_cv_report
                    except SandboxSecurityError as exc:
                        errors.append(f"SandboxSecurityError: {exc}")
                    except Exception as exc:
                        tb_tail = traceback.format_exc().splitlines()[-3:]
                        errors.append(
                            f"CV compilation / autograd validation failed: {exc} | {' '.join(tb_tail)}"
                        )

            if not errors and action is not None:
                attempt_entry["status"] = "accepted"
                attempt_entry["custom_cv_report"] = custom_cv_report
                attempts_log.append(attempt_entry)
                return action, llm_resp, custom_cv_report, attempts_log, attempt - 1

            attempt_entry["status"] = "rejected"
            attempt_entry["errors"] = list(errors)
            attempts_log.append(attempt_entry)
            last_errors = list(errors)

            # Append assistant call + error feedback for self-correction
            conv.append(
                {
                    "role": "assistant",
                    "content": json.dumps(llm_resp.parsed_action, ensure_ascii=False),
                }
            )
            conv.append(
                {
                    "role": "user",
                    "content": build_retry_feedback_prompt(errors),
                }
            )
            if trace_path is not None:
                trace_path.parent.mkdir(parents=True, exist_ok=True)
                trace_path.write_text(
                    json.dumps(
                        {"round_idx": round_idx, "attempts": attempts_log, "last_errors": last_errors},
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

        msg = (
            f"LLM failed to produce a valid SamplingAction in Round {round_idx} "
            f"after {max_attempts} attempts. Last errors: {last_errors}"
        )
        raise RuntimeError(msg)

    def run_on_prepared_target(
        self,
        cache: TrunkCache,
        ctx: ProteinContext,
        anatomy: StaticAnatomyReport,
        anm_result: Optional[ANMAnalysisResult],
        out_dir: str | Path,
        target_id: Optional[str] = None,
    ) -> AgentRunResult:
        """Execute the multi-round LLM adaptive sampling loop on a precomputed target."""
        out_root = Path(out_dir).expanduser()
        out_root.mkdir(parents=True, exist_ok=True)
        tid = target_id or anatomy.target_id or cache.target_id

        (out_root / "static_anatomy.json").write_text(
            anatomy.to_json(indent=2), encoding="utf-8"
        )
        (out_root / "static_anatomy.md").write_text(
            anatomy.to_markdown(), encoding="utf-8"
        )

        # Optional baseline affinity scoring on the default reference prediction (protein-ligand only)
        can_score_affinity = (
            self.loop_config.enable_affinity_scoring
            and ctx.lig_idx.numel() > 0
            and hasattr(self.runner, "score_affinity_for_cache")
            and (
                (cache.processed is not None and cache.record is not None)
                or type(self.runner).__name__ != "Boltz2GuidedRunner"
            )
        )
        if can_score_affinity and anatomy.affinity_baseline is None and ctx.ref_coords is not None:
            print("[agent] Scoring baseline binding affinity on default reference...", flush=True)
            try:
                base_aff = self.runner.score_affinity_for_cache(
                    cache=cache,
                    coords_list=[ctx.ref_coords.detach().cpu()],
                    work_dir=out_root / "affinity_baseline",
                    sampling_steps_affinity=self.loop_config.affinity_sampling_steps,
                    diffusion_samples_affinity=self.loop_config.affinity_diffusion_samples,
                )[0]
                anatomy.affinity_baseline = {
                    k: v
                    for k, v in base_aff.items()
                    if k in ("affinity_pred_value", "affinity_probability_binary")
                }
                (out_root / "static_anatomy.json").write_text(
                    anatomy.to_json(indent=2), encoding="utf-8"
                )
                (out_root / "static_anatomy.md").write_text(
                    anatomy.to_markdown(), encoding="utf-8"
                )
                print(f"[agent] Baseline affinity: {anatomy.affinity_baseline}", flush=True)
            except Exception as exc:
                print(f"[agent] Warning: baseline affinity scoring failed ({exc}); continuing without it.", flush=True)

        memory = WorkingMemory(target_id=tid)
        executor = ActionExecutor(
            runner=self.runner,
            out_root=out_root,
            compute_confidence=self.loop_config.compute_confidence,
            save_cifs=self.loop_config.save_cifs,
        )

        system_prompt = build_system_prompt(self.loop_config)
        latest_ens: Optional[EnsembleDiagnosticReport] = None
        round_summaries: list[AgentRoundSummary] = []
        designed_cvs: list[DesignedCVRecord] = []

        for round_idx in range(1, self.loop_config.max_rounds + 1):
            print(f"\n[agent] ===== Target {tid} | Round {round_idx}/{self.loop_config.max_rounds} =====", flush=True)
            bundle = self.assembler.build_context(
                anatomy=anatomy,
                ensemble=latest_ens,
                working_memory=memory,
                top_k_cases=2,
            )
            user_prompt = build_round_user_prompt(
                round_idx=round_idx,
                max_rounds=self.loop_config.max_rounds,
                bundle=bundle,
                existing_cvs=designed_cvs,
                allow_stop=(round_idx > 1 or self.loop_config.allow_stop_on_round_1),
            )

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

            round_dir = out_root / f"round_{round_idx:02d}"
            round_dir.mkdir(parents=True, exist_ok=True)
            (round_dir / "context_prompt.md").write_text(user_prompt, encoding="utf-8")

            try:
                action, llm_resp, custom_cv_report, attempts_log, retries_used = (
                    self._propose_valid_action(
                        round_idx=round_idx,
                        messages=messages,
                        ctx=ctx,
                        memory=memory,
                        trace_path=round_dir / "llm_trace.json",
                    )
                )
            except RuntimeError as exc:
                if round_idx > 1 and round_summaries:
                    print(
                        f"[agent] Warning: Round {round_idx} failed ({exc}); preserving "
                        f"{len(round_summaries)} completed round(s) and exiting cleanly.",
                        flush=True,
                    )
                    break
                raise

            (round_dir / "llm_trace.json").write_text(
                json.dumps(
                    {
                        "round_idx": round_idx,
                        "model": llm_resp.model,
                        "retries_used": retries_used,
                        "attempts": attempts_log,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            if action.stop:
                stop_reason = action.stop_reason or action.rationale.diagnosis
                print(f"[agent] Round {round_idx}: LLM requested STOP — {stop_reason}", flush=True)
                executor.execute(round_idx=round_idx, action=action, cache=cache, ctx=ctx)
                round_summaries.append(
                    AgentRoundSummary(
                        round_idx=round_idx,
                        stopped=True,
                        stop_reason=stop_reason,
                        retries_used=retries_used,
                        artifact_dir=str(round_dir),
                    )
                )
                break

            # Apply sensible default seed if LLM omitted seed
            if action.steering.seed is None:
                action.steering.seed = int(self.loop_config.seed) + round_idx * 100

            # Persist any LLM-designed protein-specific custom_cv into custom_cvs/<target_id>/
            cv_rec: Optional[DesignedCVRecord] = None
            if action.custom_cv is not None:
                cv_rec = self.cv_store.save_cv(
                    target_id=tid,
                    round_idx=round_idx,
                    spec=action.custom_cv,
                    rationale=action.rationale,
                    model=llm_resp.model,
                    beta_values=action.beta_values,
                    steering_summary={
                        "mode": action.steering.mode,
                        "alpha": action.steering.alpha,
                        "num_sampling_steps": action.steering.num_sampling_steps,
                        "num_particles": action.steering.num_particles,
                        "gamma_mode": action.steering.gamma_mode,
                        "tstart": action.steering.tstart,
                        "tstop": action.steering.tstop,
                    },
                    validation_report=custom_cv_report,
                )
                designed_cvs.append(cv_rec)
                ref_v = (custom_cv_report or {}).get("ref_cv_value")
                print(
                    f"[agent] Saved custom CV '{action.custom_cv.name}' -> {cv_rec.file_path} "
                    f"(ref_cv={ref_v}, grad_norm={(custom_cv_report or {}).get('grad_norm', 0.0):.4f})",
                    flush=True,
                )

            cv_names = ([action.custom_cv.name] if action.custom_cv else []) + [
                c.name for c in action.cvs
            ]
            print(
                f"[agent] Executing Round {round_idx}: CVs={cv_names}, mode={action.steering.mode}, "
                f"alpha={action.steering.alpha}, T={action.steering.num_sampling_steps}, "
                f"P={action.steering.num_particles}, betas={action.beta_values}",
                flush=True,
            )

            exec_rec = executor.execute(
                round_idx=round_idx,
                action=action,
                cache=cache,
                ctx=ctx,
            )

            latest_ens = diagnose_ensemble(
                ctx=ctx,
                results_by_beta=exec_rec.results_by_beta,
                target_id=tid,
                anm_result=anm_result,
            )

            affinity_by_beta: Optional[dict[str, dict[str, float]]] = None
            if can_score_affinity and exec_rec.results_by_beta:
                betas_for_aff, coords_for_aff = _select_representative_per_beta(
                    exec_rec.results_by_beta
                )
                if coords_for_aff:
                    print(
                        f"[agent] Round {round_idx}: scoring binding affinity for "
                        f"{len(coords_for_aff)} representative beta conformation(s)...",
                        flush=True,
                    )
                    try:
                        aff_list = self.runner.score_affinity_for_cache(
                            cache=cache,
                            coords_list=coords_for_aff,
                            work_dir=round_dir / "affinity_eval",
                            sampling_steps_affinity=self.loop_config.affinity_sampling_steps,
                            diffusion_samples_affinity=self.loop_config.affinity_diffusion_samples,
                        )
                        affinity_by_beta = {}
                        for b_f, aff_dict in zip(betas_for_aff, aff_list):
                            b_key = f"{b_f:g}"
                            affinity_by_beta[b_key] = aff_dict
                            entry = latest_ens.confidence_evolution.setdefault(b_key, {})
                            for ak in ("affinity_pred_value", "affinity_probability_binary"):
                                if ak in aff_dict:
                                    entry[ak] = aff_dict[ak]
                        (round_dir / "affinity_by_beta.json").write_text(
                            json.dumps(affinity_by_beta, indent=2, ensure_ascii=False),
                            encoding="utf-8",
                        )
                    except Exception as exc:
                        print(
                            f"[agent] Warning: Round {round_idx} affinity scoring failed ({exc}); continuing.",
                            flush=True,
                        )

            (round_dir / "ensemble_report.json").write_text(
                latest_ens.to_json(indent=2), encoding="utf-8"
            )
            (round_dir / "ensemble_report.md").write_text(
                latest_ens.to_markdown(), encoding="utf-8"
            )

            # Locate best passing CIF per beta for relay sampling (`relay_ref_cif`)
            best_cifs_by_beta: dict[str, str] = {}
            best_cif: Optional[str] = None
            for b_f, res in sorted(exec_rec.results_by_beta.items(), key=lambda kv: float(kv[0])):
                tag = f"beta_{b_f:.2f}".replace(".", "p")
                tag_dir = round_dir / tag
                if not tag_dir.exists():
                    continue
                cifs_in_beta = sorted(tag_dir.rglob("*.cif"))
                if not cifs_in_beta:
                    continue
                # Pick highest-pLDDT passing sample index matching model_{idx}.cif when available
                per_s = (res.filter_report or {}).get("per_sample", [])
                passing_idxs = [i for i, item in enumerate(per_s) if item.get("passed", False)]
                P = int(res.coords.shape[0])
                cand_idxs = passing_idxs if passing_idxs else list(range(P))
                best_idx = cand_idxs[0] if cand_idxs else 0
                if res.confidence and cand_idxs:
                    sc_t = res.confidence.get("complex_plddt")
                    if sc_t is None:
                        sc_t = res.confidence.get("confidence_score")
                    if sc_t is not None:
                        sc_vals = sc_t.detach().cpu().float().reshape(-1).tolist()
                        if len(sc_vals) >= P:
                            best_idx = max(cand_idxs, key=lambda idx: float(sc_vals[idx]))
                matched = [p for p in cifs_in_beta if p.stem.endswith(f"_model_{best_idx}")]
                chosen = str(matched[0] if matched else cifs_in_beta[0])
                best_cifs_by_beta[f"{b_f:g}"] = chosen
                best_cif = chosen
            if best_cif is None:
                cif_candidates = sorted(round_dir.rglob("*.cif"))
                if cif_candidates:
                    best_cif = str(cif_candidates[-1])

            memory.record_round(
                round_idx=round_idx,
                action=action,
                ensemble_report=latest_ens,
                artifact_dir=str(round_dir),
                best_sample_cif=best_cif,
                best_cifs_by_beta=best_cifs_by_beta,
            )

            # Optional automatic CaseBase distillation (strictly zero-leakage, inference-time gate)
            if self.loop_config.auto_distill_cases:
                distilled = distill_case_from_round(
                    anatomy=anatomy,
                    action=action,
                    ensemble=latest_ens,
                )
                if distilled is not None:
                    self.assembler.case_base.add_case(distilled)
                    if self.loop_config.case_base_path:
                        self.assembler.case_base.save(self.loop_config.case_base_path)
                        print(
                            f"[agent] Distilled high-quality round into CaseBase: '{distilled.case_id}'",
                            flush=True,
                        )

            pass_rate = latest_ens.physical_health.get("pass_rate")
            pc1_mono = latest_ens.pca_summary.get("pc1_beta_spearman")
            if cv_rec is not None:
                outcome_payload: dict[str, Any] = {
                    "pass_rate": pass_rate,
                    "rmsf_global_mean": latest_ens.rmsf_global_mean,
                    "rmsf_pocket_fraction": latest_ens.rmsf_pocket_fraction,
                    "pc1_beta_spearman": pc1_mono,
                    "diagnostic_flags": list(latest_ens.diagnostic_flags),
                    "pocket_evolution": latest_ens.pocket_evolution,
                }
                if affinity_by_beta:
                    outcome_payload["affinity_by_beta"] = affinity_by_beta
                self.cv_store.update_outcome(
                    target_id=tid,
                    round_idx=round_idx,
                    cv_name=cv_rec.cv_name,
                    outcome_metrics=outcome_payload,
                )

            print(
                f"[agent] Round {round_idx} done: pass_rate={pass_rate}, "
                f"rmsf_mean={latest_ens.rmsf_global_mean:.2f} A, "
                f"pocket_rmsf_frac={latest_ens.rmsf_pocket_fraction}, "
                f"flags={latest_ens.diagnostic_flags}",
                flush=True,
            )

            round_summaries.append(
                AgentRoundSummary(
                    round_idx=round_idx,
                    stopped=False,
                    retries_used=retries_used,
                    cv_names=cv_names,
                    custom_cv_file=cv_rec.file_path if cv_rec is not None else None,
                    ref_cv_value=(custom_cv_report or {}).get("ref_cv_value"),
                    artifact_dir=str(round_dir),
                    coords_npz_path=str(exec_rec.coords_npz_path) if exec_rec.coords_npz_path else None,
                    pass_rate=pass_rate,
                    rmsf_global_mean=latest_ens.rmsf_global_mean,
                    rmsf_pocket_fraction=latest_ens.rmsf_pocket_fraction,
                    pc1_beta_spearman=pc1_mono,
                    diagnostic_flags=list(latest_ens.diagnostic_flags),
                    affinity_by_beta=affinity_by_beta,
                )
            )

        mem_path = out_root / "working_memory.json"
        memory.save(mem_path)
        summary_path = out_root / "agent_summary.json"
        result = AgentRunResult(
            target_id=tid,
            out_dir=str(out_root),
            rounds=round_summaries,
            designed_cvs=designed_cvs,
            static_anatomy=anatomy,
            working_memory_path=str(mem_path),
            summary_path=str(summary_path),
        )
        summary_path.write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return result

    def run(
        self,
        data_path: str | Path,
        out_dir: str | Path,
        target_id: Optional[str] = None,
        use_msa_server: bool = False,
        recycling_steps: int = 3,
        ref_sampling_steps: Optional[int] = None,
    ) -> AgentRunResult:
        """Full zero-leakage end-to-end run from FASTA/YAML input to multi-round LLM sampling."""
        out_root = Path(out_dir).expanduser()
        out_root.mkdir(parents=True, exist_ok=True)

        print(f"[agent] Preparing Boltz-2 inputs from {data_path}...", flush=True)
        batch, processed = self.runner.prepare_inputs(
            data_path=data_path,
            work_dir=out_root / "boltz_work",
            use_msa_server=use_msa_server,
        )

        print("[agent] Computing TrunkCache and zero-leakage default reference prediction...", flush=True)
        cache, ctx, ref_result = self.runner.prepare_target(
            batch=batch,
            processed=processed,
            recycling_steps=recycling_steps,
            generate_reference=True,
            ref_sampling_steps=ref_sampling_steps or self.loop_config.default_sampling_steps,
            ref_seed=self.loop_config.seed,
            offload_trunk_to_cpu=True,
        )

        if ref_result is not None:
            self.runner.save_results(
                ref_result,
                cache,
                out_dir=out_root,
                tag="default_reference",
            )

        tid = target_id or cache.target_id
        print(f"[agent] Running static & dynamic anatomy on default prediction ({tid})...", flush=True)
        anatomy, anm_result = analyze_static_anatomy(
            ctx=ctx,
            target_id=tid,
            confidence=ref_result.confidence if ref_result is not None else None,
            enrich_ctx=True,
        )

        return self.run_on_prepared_target(
            cache=cache,
            ctx=ctx,
            anatomy=anatomy,
            anm_result=anm_result,
            out_dir=out_root,
            target_id=tid,
        )
