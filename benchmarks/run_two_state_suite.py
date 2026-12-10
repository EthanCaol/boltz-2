"""Zero-leakage cross-family two-state benchmark runner (membrane transporters, fold-switching, domain motion).

For each protein:
1. Extracts ONLY the primary amino-acid sequence into a protein-only FASTA (strictly zero leakage).
2. Runs the zero-leakage LLM AdaptiveSamplingAgent (2+ rounds, saving CVs into ``custom_cvs/<id>/``).
3. Reuses the cached MSA & identical ``TrunkCache`` to run fair baselines:
   - Unguided Boltz-2 (alpha=0)
   - Built-in Default RMSD (structured_only=True)
4. Evaluates all methods strictly post-hoc against experimental State-1 & State-2 mmCIF structures
   using ``benchmarks/evaluate_conformations.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import click
import numpy as np

from agent.config import AgentLoopConfig, LLMConfig
from agent.orchestrator import AdaptiveSamplingAgent
from benchmarks.evaluate_conformations import evaluate_two_state_ensembles
from benchmarks.plotting import load_chain_ca_from_cif
from engine.config import SteeringConfig
from engine.cv import RMSDCollectiveVariable
from engine.runner import Boltz2GuidedRunner


def run_two_state_target(
    target_id: str,
    state1_cif: Path,
    state1_chain: str,
    state1_label: str,
    state2_cif: Path,
    state2_chain: str,
    state2_label: str,
    out_root: Path,
    custom_cv_root: Path,
    llm_cfg: LLMConfig,
    max_rounds: int = 2,
    sampling_steps: int = 40,
    num_particles: int = 5,
    micro_batch_size: int = 2,
    seed: int = 42,
    use_msa_server: bool = True,
) -> dict[str, Any]:
    sys_out = out_root / target_id
    sys_out.mkdir(parents=True, exist_ok=True)
    agent_out = sys_out / "agent"
    bench_out = sys_out / "baselines"
    bench_out.mkdir(parents=True, exist_ok=True)

    # Zero-leakage input: primary sequence ONLY (no coordinates, no state labels)
    seq = load_chain_ca_from_cif(state1_cif, chain_name=state1_chain).sequence
    fasta_path = sys_out / f"{target_id}.fasta"
    fasta_path.write_text(f">A|PROTEIN|\n{seq}\n", encoding="utf-8")

    print(
        f"\n==================== TWO-STATE TARGET: {target_id} ({len(seq)} aa | {state1_label} vs {state2_label}) ====================",
        flush=True,
    )

    runner = Boltz2GuidedRunner(use_kernels=True, recycling_steps=3)
    loop_cfg = AgentLoopConfig(
        max_rounds=max_rounds,
        default_sampling_steps=sampling_steps,
        default_num_particles=num_particles,
        default_micro_batch_size=micro_batch_size,
        custom_cv_root=str(custom_cv_root),
        seed=seed,
    )
    agent = AdaptiveSamplingAgent(
        runner=runner,
        llm_config=llm_cfg,
        loop_config=loop_cfg,
    )

    agent_res = agent.run(
        data_path=fasta_path,
        out_dir=agent_out,
        target_id=target_id,
        use_msa_server=use_msa_server,
        recycling_steps=3,
        ref_sampling_steps=sampling_steps,
    )

    # Fair baselines on identical cached MSA & TrunkCache
    batch, processed = runner.prepare_inputs(
        fasta_path,
        work_dir=agent_out / "boltz_work",
        use_msa_server=False,
    )
    cache, ctx, _ = runner.prepare_target(
        batch=batch,
        processed=processed,
        recycling_steps=3,
        generate_reference=True,
        ref_sampling_steps=sampling_steps,
        ref_seed=seed,
        offload_trunk_to_cpu=True,
    )
    ca_idx_np = ctx.ca_idx.detach().cpu().numpy()
    ref_ca = ctx.ref_coords.detach().cpu().numpy()[ca_idx_np]

    def _save_base(tag: str, coords_all: np.ndarray, betas_all: np.ndarray, pr: float) -> None:
        np.savez_compressed(
            bench_out / f"{tag}.npz",
            sample_coords=coords_all.astype(np.float32),
            sample_ca=coords_all[:, ca_idx_np, :].astype(np.float32),
            sample_betas=betas_all.astype(np.float32),
            ref_ca=ref_ca.astype(np.float32),
            ca_idx=ca_idx_np,
            mean_pass_rate=np.asarray([pr], dtype=np.float32),
        )

    ensembles: list[tuple[str, np.ndarray, np.ndarray, float | None]] = []

    print(f"[two_state:{target_id}] Running Unguided Boltz-2 baseline...", flush=True)
    cfg_ug = SteeringConfig(
        mode="hybrid",
        num_sampling_steps=sampling_steps,
        num_particles=3 * num_particles,
        alpha=0.0,
        use_fk_resampling=False,
        tstart=sampling_steps,
        tstop=4,
        micro_batch_size=micro_batch_size,
        seed=seed,
    )
    res_ug = runner.sample_with_cv(cache, ctx, potential=None, config=cfg_ug, compute_confidence=True)
    ug_c = res_ug.coords.detach().cpu().numpy()
    ug_b = np.zeros(len(ug_c), dtype=np.float32)
    ug_pr = float(res_ug.filter_report.get("pass_rate", float("nan")))
    _save_base("unguided", ug_c, ug_b, ug_pr)
    ensembles.append(("Unguided Boltz-2", ug_c[:, ca_idx_np, :], ug_b, ug_pr))

    print(f"[two_state:{target_id}] Running Default RMSD (SS) baseline...", flush=True)
    alpha_rmsd = 45.0 if ctx.num_protein_residues >= 320 else 25.0
    cfg_rmsd = SteeringConfig(
        mode="hybrid",
        num_sampling_steps=sampling_steps,
        num_particles=num_particles,
        alpha=alpha_rmsd,
        gamma_mode="always_nonzero",
        tstart=sampling_steps,
        tstop=4,
        fk_lambda=1.5,
        fk_ll_weight=0.0,
        fk_log_g_clip=2.5,
        micro_batch_size=micro_batch_size,
        seed=seed,
    )
    rmsd_res = runner.sweep_betas(
        cache,
        ctx,
        cv=RMSDCollectiveVariable(name="rmsd_ss", structured_only=True),
        beta_values=[1.5, 3.0, 4.5],
        config=cfg_rmsd,
        compute_confidence=True,
    )
    rmsd_c = np.concatenate([r.coords.detach().cpu().numpy() for r in rmsd_res.values()], axis=0)
    rmsd_b = np.concatenate([np.full(len(r.coords), b) for b, r in rmsd_res.items()], axis=0)
    rmsd_pr = float(np.mean([r.filter_report.get("pass_rate", 0.0) for r in rmsd_res.values()]))
    _save_base("default_rmsd", rmsd_c, rmsd_b, rmsd_pr)
    ensembles.append(("Default RMSD (SS)", rmsd_c[:, ca_idx_np, :], rmsd_b, rmsd_pr))

    for rsum in agent_res.rounds:
        if rsum.stopped or not rsum.coords_npz_path:
            continue
        npz = np.load(rsum.coords_npz_path)
        lbl = f"LLM R{rsum.round_idx}: {rsum.cv_names[0]}"
        ensembles.append((lbl, npz["sample_ca"], npz["sample_betas"], rsum.pass_rate))

    runner.unload_model()

    return evaluate_two_state_ensembles(
        ensembles=ensembles,
        ref_ca=ref_ca,
        sample_seq=seq,
        state1_cif=state1_cif,
        state1_chain=state1_chain,
        state1_label=state1_label,
        state2_cif=state2_cif,
        state2_chain=state2_chain,
        state2_label=state2_label,
        out_dir=sys_out / "posthoc_eval",
        title_prefix=target_id,
    )


@click.command()
@click.option("--datasets_dir", type=click.Path(exists=True), default="/home/ethan/conformix-ethan/datasets", show_default=True)
@click.option("--out_dir", type=click.Path(), default="/home/ethan/boltz-2/agent_runs/cross_family_suite", show_default=True)
@click.option("--custom_cv_root", type=click.Path(), default="/home/ethan/boltz-2/custom_cvs", show_default=True)
@click.option("--max_rounds", type=int, default=2, show_default=True)
@click.option("--sampling_steps", type=int, default=40, show_default=True)
@click.option("--num_particles", type=int, default=5, show_default=True)
@click.option("--micro_batch_size", type=int, default=2, show_default=True)
@click.option("--use_msa_server/--no_msa_server", default=True, show_default=True)
def main(
    datasets_dir: str,
    out_dir: str,
    custom_cv_root: str,
    max_rounds: int,
    sampling_steps: int,
    num_particles: int,
    micro_batch_size: int,
    use_msa_server: bool,
) -> None:
    ds = Path(datasets_dir).expanduser()
    out_root = Path(out_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    llm_cfg = LLMConfig()

    targets = [
        (
            "fs_4zrb",
            ds / "foldswitching/fs-4zrb_C-4zrb_H/4zrb.cif",
            "C",
            "Fold1 (4zrb_C)",
            ds / "foldswitching/fs-4zrb_C-4zrb_H/4zrb.cif",
            "H",
            "Fold2 (4zrb_H)",
        ),
        (
            "mdfA_transporter",
            ds / "membranetransporters/mdfA/6vs1.cif",
            "A",
            "IF (6vs1_A)",
            ds / "membranetransporters/mdfA/6gv1.cif",
            "A",
            "OF (6gv1_A)",
        ),
    ]

    results = []
    for tid, c1, ch1, l1, c2, ch2, l2 in targets:
        res = run_two_state_target(
            target_id=tid,
            state1_cif=c1,
            state1_chain=ch1,
            state1_label=l1,
            state2_cif=c2,
            state2_chain=ch2,
            state2_label=l2,
            out_root=out_root,
            custom_cv_root=Path(custom_cv_root),
            llm_cfg=llm_cfg,
            max_rounds=max_rounds,
            sampling_steps=sampling_steps,
            num_particles=num_particles,
            micro_batch_size=micro_batch_size,
            use_msa_server=use_msa_server,
        )
        results.append(res)
        (out_root / "cross_family_leaderboard.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    click.echo(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
