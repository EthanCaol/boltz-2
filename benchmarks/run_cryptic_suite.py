"""Multi-protein zero-leakage cryptic-pocket benchmark suite runner.

For each target protein in ``crypticpockets.csv``:
1. Runs the zero-leakage LLM AdaptiveSamplingAgent (2+ rounds, saving CVs into ``custom_cvs/<id>/``).
2. Reuses the cached MSA & identical ``TrunkCache`` to run fair baselines:
   - Unguided Boltz-2 (alpha=0)
   - Built-in Default RMSD (structured_only=True)
   - Reference conformix-ethan ``lining_contact`` (strictly isolated in benchmarks/)
3. Evaluates all methods post-hoc against experimental Apo & Holo mmCIF structures using
   both Global Cα RMSD and Core-Shell Pocket Cα RMSD, automatically identifying which
   experimental state is the *alternate* (harder) state opposite Boltz-2's default prediction.
4. Produces per-system 3-panel comparison figures and a unified ``leaderboard.md`` / ``leaderboard.json``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Optional

import click
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agent.config import AgentLoopConfig, LLMConfig
from agent.orchestrator import AdaptiveSamplingAgent
from benchmarks.compare_p19491_baselines import _make_reference_lining_contact_cv
from benchmarks.evaluate_cryptic import core_shell_rmsd, extract_holo_pocket_and_scaffold
from benchmarks.plotting import (
    align_sequences,
    coords_to_distmat_flat,
    kabsch_rmsd,
    load_chain_ca_from_cif,
    read_protein_sequence_from_fasta_or_yaml,
)
from engine.config import SteeringConfig
from engine.cv import RMSDCollectiveVariable
from engine.runner import Boltz2GuidedRunner


def _parse_pdb_chain(spec: str) -> tuple[str, str]:
    pdb, chain = spec.strip().split("_", 1)
    return pdb.lower(), chain.strip()


def _load_cryptic_metadata(csv_path: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["system_id"].strip()] = {k.strip(): v.strip() for k, v in row.items()}
    return out


def _eval_ensemble_against_refs(
    sample_ca: np.ndarray,
    sample_betas: np.ndarray,
    c_s: list[int],
    apo_ca_c: np.ndarray,
    holo_ca_c: np.ndarray,
    c_scaffold: np.ndarray,
    c_pocket: np.ndarray,
    alt_is_apo: bool,
) -> dict[str, Any]:
    """Compute overall and best-beta-branch Global & Pocket RMSD metrics."""
    ga = np.array([kabsch_rmsd(sample_ca[k, c_s], apo_ca_c) for k in range(len(sample_ca))])
    gh = np.array([kabsch_rmsd(sample_ca[k, c_s], holo_ca_c) for k in range(len(sample_ca))])
    pa = np.array([core_shell_rmsd(sample_ca[k, c_s], apo_ca_c, c_scaffold, c_pocket) for k in range(len(sample_ca))])
    ph = np.array([core_shell_rmsd(sample_ca[k, c_s], holo_ca_c, c_scaffold, c_pocket) for k in range(len(sample_ca))])

    g_alt = ga if alt_is_apo else gh
    p_alt = pa if alt_is_apo else ph

    # Best-branch metric (for bidirectional sweeps, pick the beta branch with lowest mean pocket alt RMSD)
    unique_b = sorted(set(float(x) for x in sample_betas))
    best_b = unique_b[0]
    best_branch_p_mean = float("inf")
    best_branch_stats: dict[str, Any] = {}
    for b in unique_b:
        idx = np.where(np.isclose(sample_betas, b))[0]
        if len(idx) == 0:
            continue
        pm = float(p_alt[idx].mean())
        if pm < best_branch_p_mean:
            best_branch_p_mean = pm
            best_b = b
            best_branch_stats = {
                "beta": round(b, 3),
                "n": int(len(idx)),
                "global_alt_min": round(float(g_alt[idx].min()), 3),
                "global_alt_mean": round(float(g_alt[idx].mean()), 3),
                "pocket_alt_min": round(float(p_alt[idx].min()), 3),
                "pocket_alt_mean": round(float(p_alt[idx].mean()), 3),
                "pocket_alt_hit_lt_1A": round(float(np.mean(p_alt[idx] < 1.0)), 3),
                "pocket_alt_hit_lt_1p5A": round(float(np.mean(p_alt[idx] < 1.5)), 3),
            }

    return {
        "n": int(len(sample_ca)),
        "global_alt_min": round(float(g_alt.min()), 3),
        "global_alt_mean": round(float(g_alt.mean()), 3),
        "pocket_alt_min": round(float(p_alt.min()), 3),
        "pocket_alt_mean": round(float(p_alt.mean()), 3),
        "pocket_alt_hit_lt_1A": round(float(np.mean(p_alt < 1.0)), 3),
        "pocket_alt_hit_lt_1p5A": round(float(np.mean(p_alt < 1.5)), 3),
        "best_branch": best_branch_stats,
        "_arrays": (ga, gh, pa, ph),
    }


def run_single_system(
    system_id: str,
    meta: dict[str, str],
    datasets_dir: Path,
    out_root: Path,
    custom_cv_root: Path,
    llm_cfg: LLMConfig,
    max_rounds: int,
    sampling_steps: int,
    num_particles: int,
    micro_batch_size: int,
    seed: int,
    use_msa_server: bool,
) -> dict[str, Any]:
    sys_dir = datasets_dir / "crypticpockets" / system_id
    pdb1, ch1 = _parse_pdb_chain(meta["pdb1"])
    pdb2, ch2 = _parse_pdb_chain(meta["pdb2"])
    holo_pdb, holo_ch = _parse_pdb_chain(meta["holo_pdb"])
    apo_pdb, apo_ch = (pdb2, ch2) if pdb1 == holo_pdb else (pdb1, ch1)
    ligand_name = meta["ligand_name"]

    holo_fasta = sys_dir / f"{holo_pdb}.fasta"
    apo_cif = sys_dir / f"{apo_pdb}.cif"
    holo_cif = sys_dir / f"{holo_pdb}.cif"

    sys_out = out_root / system_id
    sys_out.mkdir(parents=True, exist_ok=True)
    agent_out = sys_out / "agent"
    bench_out = sys_out / "baselines"
    bench_out.mkdir(parents=True, exist_ok=True)

    print(f"\n==================== SUITE TARGET: {system_id} ({holo_pdb}_{holo_ch}/{ligand_name} vs {apo_pdb}_{apo_ch}) ====================", flush=True)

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

    # 1. Run zero-leakage LLM Agent (also fetches & caches MSA in agent_out/boltz_work)
    agent_res = agent.run(
        data_path=holo_fasta,
        out_dir=agent_out,
        target_id=system_id,
        use_msa_server=use_msa_server,
        recycling_steps=3,
        ref_sampling_steps=sampling_steps,
    )

    # 2. Run fair baselines reusing the exact cached MSA & same TrunkCache
    batch, processed = runner.prepare_inputs(
        holo_fasta,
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

    methods_raw: list[tuple[str, np.ndarray, np.ndarray, float]] = []

    # 2a. Unguided Boltz-2
    print(f"[suite:{system_id}] Running Unguided Boltz-2 baseline (P={3 * num_particles})...", flush=True)
    cfg_ug = SteeringConfig(
        mode="hybrid", num_sampling_steps=sampling_steps, num_particles=3 * num_particles,
        alpha=0.0, use_fk_resampling=False, tstart=sampling_steps, tstop=4,
        micro_batch_size=micro_batch_size, seed=seed,
    )
    res_ug = runner.sample_with_cv(cache, ctx, potential=None, config=cfg_ug, compute_confidence=True)
    ug_c = res_ug.coords.detach().cpu().numpy()
    ug_b = np.zeros(len(ug_c), dtype=np.float32)
    ug_pr = float(res_ug.filter_report.get("pass_rate", float("nan")))
    _save_base("unguided", ug_c, ug_b, ug_pr)
    methods_raw.append(("Unguided Boltz-2", ug_c[:, ca_idx_np, :], ug_b, ug_pr))

    # 2b. Default RMSD (structured_only=True)
    print(f"[suite:{system_id}] Running Default RMSD baseline...", flush=True)
    alpha_rmsd = 40.0 if ctx.num_protein_residues >= 320 else 25.0
    cfg_rmsd = SteeringConfig(
        mode="hybrid", num_sampling_steps=sampling_steps, num_particles=num_particles,
        alpha=alpha_rmsd, gamma_mode="always_nonzero", tstart=sampling_steps, tstop=4,
        fk_lambda=1.5, fk_ll_weight=0.0, fk_log_g_clip=2.5,
        micro_batch_size=micro_batch_size, seed=seed,
    )
    rmsd_res = runner.sweep_betas(
        cache, ctx,
        cv=RMSDCollectiveVariable(name="rmsd_ss", structured_only=True),
        beta_values=[1.5, 3.0, 4.5],
        config=cfg_rmsd,
        compute_confidence=True,
    )
    rmsd_c = np.concatenate([r.coords.detach().cpu().numpy() for r in rmsd_res.values()], axis=0)
    rmsd_b = np.concatenate([np.full(len(r.coords), b) for b, r in rmsd_res.items()], axis=0)
    rmsd_pr = float(np.mean([r.filter_report.get("pass_rate", 0.0) for r in rmsd_res.values()]))
    _save_base("default_rmsd", rmsd_c, rmsd_b, rmsd_pr)
    methods_raw.append(("Default RMSD (SS)", rmsd_c[:, ca_idx_np, :], rmsd_b, rmsd_pr))

    # 2c. Reference lining_contact (when ligand lining exists)
    if ctx.lining_idx is not None and ctx.lining_idx.numel() >= 2:
        print(f"[suite:{system_id}] Running Reference lining_contact baseline...", flush=True)
        lc_cv = _make_reference_lining_contact_cv(ctx, d0=8.0, tau=1.5)
        cfg_lc = SteeringConfig(
            mode="hybrid", num_sampling_steps=sampling_steps, num_particles=num_particles,
            alpha=25.0, gamma_mode="always_nonzero", tstart=sampling_steps, tstop=4,
            fk_lambda=1.5, fk_ll_weight=0.0, fk_log_g_clip=2.5,
            micro_batch_size=micro_batch_size, seed=seed,
        )
        lc_res = runner.sweep_betas(
            cache, ctx, cv=lc_cv, beta_values=[0.5, 0.3, 0.1], config=cfg_lc, compute_confidence=True
        )
        lc_c = np.concatenate([r.coords.detach().cpu().numpy() for r in lc_res.values()], axis=0)
        lc_b = np.concatenate([np.full(len(r.coords), b) for b, r in lc_res.items()], axis=0)
        lc_pr = float(np.mean([r.filter_report.get("pass_rate", 0.0) for r in lc_res.values()]))
        _save_base("ref_lining_contact", lc_c, lc_b, lc_pr)
        methods_raw.append(("Ref lining_contact", lc_c[:, ca_idx_np, :], lc_b, lc_pr))

    # 2d. Add LLM Agent rounds
    for rsum in agent_res.rounds:
        if rsum.stopped or not rsum.coords_npz_path:
            continue
        npz = np.load(rsum.coords_npz_path)
        lbl = f"LLM R{rsum.round_idx}: {rsum.cv_names[0]}"
        pr = float(rsum.pass_rate) if rsum.pass_rate is not None else float("nan")
        methods_raw.append((lbl, npz["sample_ca"], npz["sample_betas"], pr))

    # Release GPU memory cleanly before next system
    runner.unload_model()

    # 3. Post-hoc evaluation against experimental Apo & Holo
    seq_sample = read_protein_sequence_from_fasta_or_yaml(holo_fasta)
    ref_apo = load_chain_ca_from_cif(apo_cif, chain_name=apo_ch, anchor_seq=seq_sample)
    ref_holo, holo_pocket_mask, holo_scaffold_mask = extract_holo_pocket_and_scaffold(
        holo_cif=holo_cif, chain_name=holo_ch, ligand_name=ligand_name, pocket_cutoff=5.0
    )
    idx_s_holo, idx_holo_s = align_sequences(seq_sample, ref_holo.sequence)
    idx_apo_holo, idx_holo_apo = align_sequences(ref_apo.sequence, ref_holo.sequence)
    h2s = dict(zip(idx_holo_s, idx_s_holo))
    h2a = dict(zip(idx_holo_apo, idx_apo_holo))
    common_holo = sorted(set(h2s) & set(h2a))
    c_s = [h2s[h] for h in common_holo]
    c_a = [h2a[h] for h in common_holo]
    c_pocket = holo_pocket_mask[common_holo]
    c_scaffold = holo_scaffold_mask[common_holo]

    apo_ca_c = ref_apo.ca_coords[c_a]
    holo_ca_c = ref_holo.ca_coords[common_holo]
    ref_g = kabsch_rmsd(apo_ca_c, holo_ca_c)
    ref_p = core_shell_rmsd(apo_ca_c, holo_ca_c, c_scaffold, c_pocket)

    def_g_apo = kabsch_rmsd(ref_ca[c_s], apo_ca_c)
    def_g_holo = kabsch_rmsd(ref_ca[c_s], holo_ca_c)
    def_p_apo = core_shell_rmsd(ref_ca[c_s], apo_ca_c, c_scaffold, c_pocket)
    def_p_holo = core_shell_rmsd(ref_ca[c_s], holo_ca_c, c_scaffold, c_pocket)
    # The alternate (target-to-discover) state is whichever experimental state is farther from Boltz-2 default
    alt_is_apo = def_g_apo >= def_g_holo
    alt_state_label = f"Apo ({apo_pdb}_{apo_ch})" if alt_is_apo else f"Holo ({holo_pdb}_{holo_ch})"

    method_reports: list[dict[str, Any]] = []
    plot_items = []
    for label, sca, sbetas, pr in methods_raw:
        ev = _eval_ensemble_against_refs(sca, sbetas, c_s, apo_ca_c, holo_ca_c, c_scaffold, c_pocket, alt_is_apo)
        ga, gh, pa, ph = ev.pop("_arrays")
        ev["method"] = label
        ev["pass_rate"] = round(pr, 3) if np.isfinite(pr) else None
        method_reports.append(ev)
        plot_items.append((label, sca[:, c_s, :], ga, gh, pa, ph))

    # Plot 3-panel comparison
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    palette = plt.cm.tab10(np.linspace(0, 0.9, max(len(plot_items), 1)))
    for i, (label, _, ga, gh, pa, ph) in enumerate(plot_items):
        axes[0].scatter(ga, gh, color=palette[i], alpha=0.65, s=60, label=label)
        axes[1].scatter(pa, ph, color=palette[i], alpha=0.65, s=60, label=label)

    for ax, rdist, title, xl, yl, d_x, d_y in [
        (axes[0], ref_g, f"{system_id} Global Cα RMSD (Apo–Holo={ref_g:.2f} Å)", f"Global RMSD to Apo {apo_pdb}_{apo_ch} (Å)", f"Global RMSD to Holo {holo_pdb}_{holo_ch} (Å)", def_g_apo, def_g_holo),
        (axes[1], ref_p, f"{system_id} Pocket Cα RMSD (n={int(c_pocket.sum())}, Apo–Holo={ref_p:.2f} Å)", f"Pocket RMSD to Apo {apo_pdb}_{apo_ch} (Å)", f"Pocket RMSD to Holo {holo_pdb}_{holo_ch} (Å)", def_p_apo, def_p_holo),
    ]:
        ax.plot([0, rdist], [rdist, 0], "k--", alpha=0.35)
        ax.scatter([0.0, rdist], [rdist, 0.0], c="darkblue", marker="D", s=110, zorder=10, label="Exp Apo/Holo")
        ax.scatter([d_x], [d_y], c="crimson", marker="*", s=200, zorder=12, edgecolors="black", label="Boltz-2 default")
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title); ax.legend(fontsize=7.5); ax.grid(alpha=0.2)

    all_ca = np.concatenate([x[1] for x in plot_items], axis=0)
    feats = np.stack([coords_to_distmat_flat(c / 10.0) for c in all_ca], axis=0)
    mf = feats.mean(0, keepdims=True)
    Xc = feats - mf
    _, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    vp = 100.0 * (sv**2) / ((sv**2).sum() + 1e-12)
    proj = Xc @ Vt[:2].T
    p_apo = (coords_to_distmat_flat(apo_ca_c / 10.0)[None, :] - mf) @ Vt[:2].T
    p_holo = (coords_to_distmat_flat(holo_ca_c / 10.0)[None, :] - mf) @ Vt[:2].T
    if p_apo[0, 0] > p_holo[0, 0]:
        proj[:, 0] *= -1; p_apo[:, 0] *= -1; p_holo[:, 0] *= -1
    off = 0
    for i, (label, cm, *_) in enumerate(plot_items):
        nk = len(cm)
        axes[2].scatter(proj[off : off + nk, 0], proj[off : off + nk, 1], color=palette[i], alpha=0.65, s=60, label=label)
        off += nk
    axes[2].scatter([p_apo[0, 0], p_holo[0, 0]], [p_apo[0, 1], p_holo[0, 1]], c="darkblue", marker="D", s=110, zorder=10, label="Exp Apo/Holo")
    axes[2].annotate(f"Apo ({apo_pdb})", (p_apo[0, 0], p_apo[0, 1]), xytext=(5, 5), textcoords="offset points", fontsize=8, color="darkblue")
    axes[2].annotate(f"Holo ({holo_pdb})", (p_holo[0, 0], p_holo[0, 1]), xytext=(5, 5), textcoords="offset points", fontsize=8, color="darkblue")
    axes[2].set_xlabel(f"PC1 ({vp[0]:.1f}%)"); axes[2].set_ylabel(f"PC2 ({vp[1]:.1f}%)")
    axes[2].set_title(f"{system_id} Distance-Matrix PCA"); axes[2].legend(fontsize=7.5); axes[2].grid(alpha=0.2)

    fig.tight_layout()
    png_path = sys_out / f"{system_id}_comparison.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "system_id": system_id,
        "num_residues": int(ctx.num_protein_residues),
        "apo_ref": f"{apo_pdb}_{apo_ch}",
        "holo_ref": f"{holo_pdb}_{holo_ch}",
        "ligand": ligand_name,
        "alt_state": alt_state_label,
        "exp_global_rmsd": round(ref_g, 3),
        "exp_pocket_rmsd": round(ref_p, 3),
        "n_pocket_residues": int(c_pocket.sum()),
        "boltz2_default": {
            "global_to_apo": round(def_g_apo, 3),
            "global_to_holo": round(def_g_holo, 3),
            "pocket_to_apo": round(def_p_apo, 3),
            "pocket_to_holo": round(def_p_holo, 3),
        },
        "methods": method_reports,
        "plot_path": str(png_path),
    }
    (sys_out / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


@click.command()
@click.option("--systems", type=str, required=True, help="Comma-separated system IDs, e.g. P69441,P0AEX9,Q16539")
@click.option("--datasets_dir", type=click.Path(exists=True), default="/home/ethan/conformix-ethan/datasets", show_default=True)
@click.option("--out_dir", type=click.Path(), default="/home/ethan/boltz-2/agent_runs/cryptic_suite", show_default=True)
@click.option("--custom_cv_root", type=click.Path(), default="/home/ethan/boltz-2/custom_cvs", show_default=True)
@click.option("--base_url", type=str, default="http://127.0.0.1:3425/v1", show_default=True)
@click.option("--api_key", type=str, default="magpie", show_default=True)
@click.option("--model", type=str, default="group/deepseek-flash", show_default=True)
@click.option("--reasoning_effort", type=str, default="high", show_default=True)
@click.option("--max_rounds", type=int, default=2, show_default=True)
@click.option("--sampling_steps", type=int, default=40, show_default=True)
@click.option("--num_particles", type=int, default=5, show_default=True)
@click.option("--micro_batch_size", type=int, default=2, show_default=True)
@click.option("--use_msa_server/--no_msa_server", default=True, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
def main(
    systems: str,
    datasets_dir: str,
    out_dir: str,
    custom_cv_root: str,
    base_url: str,
    api_key: str,
    model: str,
    reasoning_effort: str,
    max_rounds: int,
    sampling_steps: int,
    num_particles: int,
    micro_batch_size: int,
    use_msa_server: bool,
    seed: int,
) -> None:
    ds_path = Path(datasets_dir).expanduser()
    out_root = Path(out_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    meta_map = _load_cryptic_metadata(ds_path / "crypticpockets.csv")

    llm_cfg = LLMConfig(
        base_url=base_url,
        api_key=api_key,
        model=model,
        reasoning_effort=reasoning_effort if reasoning_effort and reasoning_effort.lower() != "none" else None,
    )

    sys_list = [s.strip() for s in systems.split(",") if s.strip()]
    all_results: list[dict[str, Any]] = []
    failed_systems: dict[str, str] = {}
    for sid in sys_list:
        if sid not in meta_map:
            raise click.ClickException(f"System '{sid}' not found in crypticpockets.csv")
        try:
            res = run_single_system(
                system_id=sid,
                meta=meta_map[sid],
                datasets_dir=ds_path,
                out_root=out_root,
                custom_cv_root=Path(custom_cv_root),
                llm_cfg=llm_cfg,
                max_rounds=max_rounds,
                sampling_steps=sampling_steps,
                num_particles=num_particles,
                micro_batch_size=micro_batch_size,
                seed=seed,
                use_msa_server=use_msa_server,
            )
            all_results.append(res)
            # Write incremental leaderboard after every system
            (out_root / "leaderboard.json").write_text(
                json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except Exception as exc:
            import traceback
            tb = traceback.format_exc()
            print(f"[suite:{sid}] ERROR: {exc}\n{tb}", flush=True)
            failed_systems[sid] = str(exc)
            (out_root / "failed_systems.json").write_text(
                json.dumps(failed_systems, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    # Render Markdown summary table
    md_lines = [
        "# Cryptic Pocket Multi-Protein Benchmark Leaderboard",
        "",
        "| System | Size | Exp Global / Pocket RMSD | Alt State | Method | Pass | Global Alt Min | Pocket Alt Min | Best-Branch Pocket Mean / Hit<1Å |",
        "| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for s in all_results:
        for m in s["methods"]:
            bb = m.get("best_branch", {})
            bb_str = (
                f"β={bb.get('beta')}: {bb.get('pocket_alt_mean')} Å ({bb.get('pocket_alt_hit_lt_1A', 0)*100:.0f}%)"
                if bb
                else "N/A"
            )
            md_lines.append(
                f"| `{s['system_id']}` | {s['num_residues']} aa | {s['exp_global_rmsd']} / {s['exp_pocket_rmsd']} Å | "
                f"{s['alt_state']} | {m['method']} | {m.get('pass_rate')} | "
                f"{m['global_alt_min']} Å | {m['pocket_alt_min']} Å | {bb_str} |"
            )
    (out_root / "leaderboard.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    click.echo("\n".join(md_lines))


if __name__ == "__main__":
    main()
