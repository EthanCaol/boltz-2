"""Head-to-head P19491 benchmark: Unguided vs Default RMSD vs Reference lining_contact vs LLM Custom CVs.

Strictly isolated in ``benchmarks/``: the reference ``lining_contact`` potential is defined
ONLY here as an external benchmark baseline, never exposed to ``engine/``, ``knowledge/``, or ``agent/``.
All generated 3D coordinates are persisted to disk (.npz + summary JSON + comparison PNG).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import click
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from benchmarks.evaluate_cryptic import core_shell_rmsd, extract_holo_pocket_and_scaffold
from benchmarks.plotting import (
    align_sequences,
    coords_to_distmat_flat,
    kabsch_rmsd,
    load_chain_ca_from_cif,
    read_protein_sequence_from_fasta_or_yaml,
)
from custom_cvs.store import CustomCVStore
from engine.config import PotentialFormSpec, SteeringConfig
from engine.cv import CompositePotential, CustomCVWrapper, RMSDCollectiveVariable, WeightedCVTerm
from engine.runner import Boltz2GuidedRunner
from engine.schedules import ConstantSchedule


def _make_reference_lining_contact_cv(
    ctx,
    d0: float = 8.0,
    tau: float = 1.5,
    seq_gap_min: int = 6,
    d_ref_low: float = 5.0,
    d_ref_high: float = 12.0,
) -> CustomCVWrapper:
    """Reference conformix-ethan lining_contact CV (benchmark baseline only)."""
    assert ctx.lining_idx is not None and ctx.lining_idx.numel() >= 2
    lin = ctx.lining_idx.detach().cpu()
    rid = ctx.atom_res_id.detach().cpu()
    ref = ctx.ref_coords.detach().cpu().float()
    pair_i, pair_j = [], []
    N = int(lin.numel())
    for a in range(N):
        for b in range(a + 1, N):
            ai, aj = int(lin[a].item()), int(lin[b].item())
            if abs(int(rid[ai].item()) - int(rid[aj].item())) < seq_gap_min:
                continue
            d = float(torch.linalg.norm(ref[ai] - ref[aj]).item())
            if d_ref_low <= d < d_ref_high:
                pair_i.append(ai)
                pair_j.append(aj)
    if not pair_i:
        for a in range(N):
            for b in range(a + 1, N):
                ai, aj = int(lin[a].item()), int(lin[b].item())
                if abs(int(rid[ai].item()) - int(rid[aj].item())) >= 3:
                    pair_i.append(ai)
                    pair_j.append(aj)
    pi_t = torch.tensor(pair_i, dtype=torch.long)
    pj_t = torch.tensor(pair_j, dtype=torch.long)

    def _fn(coords: torch.Tensor, _ref: torch.Tensor, _ctx) -> torch.Tensor:
        dev = coords.device
        a = pi_t.to(dev)
        b = pj_t.to(dev)
        diff = coords[:, a, :] - coords[:, b, :]
        dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)
        return torch.sigmoid(-(dist - d0) / tau).mean(dim=-1)

    return CustomCVWrapper(name="ref_lining_contact", fn=_fn)


@click.command()
@click.option("--fasta", type=click.Path(exists=True), required=True)
@click.option("--work_dir", type=click.Path(exists=True), required=True, help="Existing boltz_work with cached MSA.")
@click.option("--apo_cif", type=click.Path(exists=True), required=True)
@click.option("--apo_chain", type=str, default="C")
@click.option("--holo_cif", type=click.Path(exists=True), required=True)
@click.option("--holo_chain", type=str, default="A")
@click.option("--ligand_name", type=str, default="DNQ")
@click.option("--llm_cv_py", "llm_cv_pys", type=click.Path(exists=True), multiple=True, help="Optional LLM custom_cv .py files to evaluate under identical full window.")
@click.option("--agent_npz", "agent_npzs", type=str, multiple=True, help="Optional label=path.npz pairs from already-run Agent rounds to include in comparison.")
@click.option("--out_dir", type=click.Path(), required=True)
@click.option("--sampling_steps", type=int, default=40)
@click.option("--particles_per_beta", type=int, default=5)
@click.option("--seed", type=int, default=42)
def main(
    fasta: str,
    work_dir: str,
    apo_cif: str,
    apo_chain: str,
    holo_cif: str,
    holo_chain: str,
    ligand_name: str,
    llm_cv_pys: tuple[str, ...],
    agent_npzs: tuple[str, ...],
    out_dir: str,
    sampling_steps: int,
    particles_per_beta: int,
    seed: int,
) -> None:
    out_root = Path(out_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)

    runner = Boltz2GuidedRunner(use_kernels=True, recycling_steps=3)
    batch, processed = runner.prepare_inputs(fasta, work_dir=work_dir, use_msa_server=False)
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

    def _save_method(tag: str, coords_all: np.ndarray, betas_all: np.ndarray, pass_rates: list[float]) -> Path:
        p = out_root / f"{tag}.npz"
        np.savez_compressed(
            p,
            sample_coords=coords_all.astype(np.float32),
            sample_ca=coords_all[:, ca_idx_np, :].astype(np.float32),
            sample_betas=betas_all.astype(np.float32),
            ref_ca=ref_ca.astype(np.float32),
            ca_idx=ca_idx_np,
            mean_pass_rate=np.asarray([float(np.mean(pass_rates))], dtype=np.float32),
        )
        return p

    methods_data: list[tuple[str, np.ndarray, float]] = []

    # 1. Unguided Boltz-2 baseline (alpha=0, 15 samples)
    print("[bench] Running unguided Boltz-2 baseline (alpha=0, P=15)...", flush=True)
    cfg_ug = SteeringConfig(
        mode="hybrid",
        num_sampling_steps=sampling_steps,
        num_particles=3 * particles_per_beta,
        alpha=0.0,
        use_fk_resampling=False,
        tstart=sampling_steps,
        tstop=4,
        micro_batch_size=2,
        seed=seed,
    )
    res_ug = runner.sample_with_cv(cache, ctx, potential=None, config=cfg_ug, compute_confidence=True)
    ug_c = res_ug.coords.detach().cpu().numpy()
    ug_pr = float(res_ug.filter_report.get("pass_rate", float("nan")))
    _save_method("unguided", ug_c, np.zeros(len(ug_c)), [ug_pr])
    methods_data.append(("Unguided Boltz-2 (alpha=0)", ug_c[:, ca_idx_np, :], ug_pr))

    # 2. Default built-in RMSD CV (structured_only=True, betas=[1.0, 2.0, 3.0])
    print("[bench] Running built-in default RMSD baseline (betas=[1.0, 2.0, 3.0])...", flush=True)
    cfg_rmsd = SteeringConfig(
        mode="hybrid",
        num_sampling_steps=sampling_steps,
        num_particles=particles_per_beta,
        alpha=25.0,
        gamma_mode="always_nonzero",
        tstart=sampling_steps,
        tstop=4,
        fk_lambda=1.5,
        fk_ll_weight=0.0,
        micro_batch_size=2,
        seed=seed,
    )
    rmsd_res = runner.sweep_betas(
        cache, ctx,
        cv=RMSDCollectiveVariable(name="rmsd_ss", structured_only=True),
        beta_values=[1.0, 2.0, 3.0],
        config=cfg_rmsd,
        compute_confidence=True,
    )
    rmsd_c = np.concatenate([r.coords.detach().cpu().numpy() for r in rmsd_res.values()], axis=0)
    rmsd_b = np.concatenate([np.full(len(r.coords), b) for b, r in rmsd_res.items()], axis=0)
    rmsd_pr = float(np.mean([r.filter_report.get("pass_rate", 0.0) for r in rmsd_res.values()]))
    _save_method("default_rmsd", rmsd_c, rmsd_b, [rmsd_pr])
    methods_data.append(("Default RMSD (structured)", rmsd_c[:, ca_idx_np, :], rmsd_pr))

    # 3. Reference conformix-ethan lining_contact baseline (betas=[0.5, 0.3, 0.1])
    print("[bench] Running reference lining_contact baseline (betas=[0.5, 0.3, 0.1])...", flush=True)
    lc_cv = _make_reference_lining_contact_cv(ctx, d0=8.0, tau=1.5)
    lc_ref_val = float(lc_cv.compute(ctx.ref_coords.unsqueeze(0), ctx.ref_coords, ctx).item())
    print(f"[bench]   ref lining_contact value = {lc_ref_val:.3f}", flush=True)
    cfg_lc = SteeringConfig(
        mode="hybrid",
        num_sampling_steps=sampling_steps,
        num_particles=particles_per_beta,
        alpha=25.0,
        gamma_mode="always_nonzero",
        tstart=sampling_steps,
        tstop=4,
        fk_lambda=1.5,
        fk_ll_weight=0.0,
        micro_batch_size=2,
        seed=seed,
    )
    lc_res = runner.sweep_betas(
        cache, ctx,
        cv=lc_cv,
        beta_values=[0.5, 0.3, 0.1],
        config=cfg_lc,
        compute_confidence=True,
    )
    lc_c = np.concatenate([r.coords.detach().cpu().numpy() for r in lc_res.values()], axis=0)
    lc_b = np.concatenate([np.full(len(r.coords), b) for b, r in lc_res.items()], axis=0)
    lc_pr = float(np.mean([r.filter_report.get("pass_rate", 0.0) for r in lc_res.values()]))
    _save_method("ref_lining_contact", lc_c, lc_b, [lc_pr])
    methods_data.append(("Ref lining_contact (baseline)", lc_c[:, ca_idx_np, :], lc_pr))

    # 4. Optional full-window re-run of saved LLM custom_cv .py files
    for py_path in llm_cv_pys:
        p = Path(py_path)
        wrapper, rep = CustomCVStore.load_and_compile(p, ctx=ctx)
        print(f"[bench] Running LLM CV {p.stem} (ref_cv={rep['ref_cv_value']:.3f})...", flush=True)
        llm_res = runner.sweep_betas(
            cache, ctx,
            cv=wrapper,
            beta_values=[0.3, 0.6, 1.0],
            config=cfg_lc,
            compute_confidence=True,
        )
        c_all = np.concatenate([r.coords.detach().cpu().numpy() for r in llm_res.values()], axis=0)
        b_all = np.concatenate([np.full(len(r.coords), b) for b, r in llm_res.items()], axis=0)
        pr = float(np.mean([r.filter_report.get("pass_rate", 0.0) for r in llm_res.values()]))
        _save_method(f"llm_{p.stem}", c_all, b_all, [pr])
        methods_data.append((f"LLM CV (full-win): {p.stem}", c_all[:, ca_idx_np, :], pr))

    # 5. Include any pre-run Agent round .npz ensembles directly
    for spec in agent_npzs:
        label, npz_path = spec.split("=", 1)
        npz = np.load(npz_path)
        pr_val = float("nan")
        ens_json = Path(npz_path).parent / "ensemble_report.json"
        if ens_json.exists():
            pr_val = float(json.loads(ens_json.read_text()).get("physical_health", {}).get("pass_rate", float("nan")))
        methods_data.append((label, npz["sample_ca"], pr_val))

    # Post-hoc evaluation against experimental Apo (1my1_C) & Holo (1ftl_A)
    seq_sample = read_protein_sequence_from_fasta_or_yaml(fasta)
    ref_apo = load_chain_ca_from_cif(apo_cif, chain_name=apo_chain, anchor_seq=seq_sample)
    ref_holo, holo_pocket_mask, holo_scaffold_mask = extract_holo_pocket_and_scaffold(
        holo_cif=holo_cif, chain_name=holo_chain, ligand_name=ligand_name, pocket_cutoff=5.0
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

    rows: list[dict[str, Any]] = []
    plot_items = []
    for label, sca, pr in methods_data:
        ga = np.array([kabsch_rmsd(sca[k, c_s], apo_ca_c) for k in range(len(sca))])
        gh = np.array([kabsch_rmsd(sca[k, c_s], holo_ca_c) for k in range(len(sca))])
        pa = np.array([core_shell_rmsd(sca[k, c_s], apo_ca_c, c_scaffold, c_pocket) for k in range(len(sca))])
        ph = np.array([core_shell_rmsd(sca[k, c_s], holo_ca_c, c_scaffold, c_pocket) for k in range(len(sca))])
        apo_hit_1a = float(np.mean(ga < 1.0))
        pock_hit_1a = float(np.mean(pa < 1.0))
        rows.append(
            {
                "method": label,
                "n": int(len(sca)),
                "pass_rate": round(pr, 3) if np.isfinite(pr) else None,
                "global_apo_min": round(float(ga.min()), 3),
                "global_apo_mean": round(float(ga.mean()), 3),
                "pocket_apo_min": round(float(pa.min()), 3),
                "pocket_apo_mean": round(float(pa.mean()), 3),
                "global_apo_hit_lt_1A": round(apo_hit_1a, 3),
                "pocket_apo_hit_lt_1A": round(pock_hit_1a, 3),
                "global_holo_min": round(float(gh.min()), 3),
            }
        )
        plot_items.append((label, sca[:, c_s, :], ga, gh, pa, ph))

    # Plot 3-panel head-to-head comparison
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    palette = plt.cm.tab10(np.linspace(0, 0.9, max(len(plot_items), 1)))

    for idx_m, (label, _, ga, gh, pa, ph) in enumerate(plot_items):
        axes[0].scatter(ga, gh, color=palette[idx_m], alpha=0.65, s=65, label=label)
        axes[1].scatter(pa, ph, color=palette[idx_m], alpha=0.65, s=65, label=label)

    for ax, rdist, title, xl, yl in [
        (
            axes[0],
            ref_g,
            f"Global Cα RMSD (Apo–Holo={ref_g:.2f} Å)",
            f"Global Cα RMSD to Apo {ref_apo.name} (Å)",
            f"Global Cα RMSD to Holo {ref_holo.name} (Å)",
        ),
        (
            axes[1],
            ref_p,
            f"Pocket Cα RMSD (n={int(c_pocket.sum())}, Apo–Holo={ref_p:.2f} Å)",
            f"Pocket Cα RMSD to Apo {ref_apo.name} (Å)",
            f"Pocket Cα RMSD to Holo {ref_holo.name} (Å)",
        ),
    ]:
        ax.plot([0, rdist], [rdist, 0], "k--", alpha=0.35)
        ax.scatter([0.0, rdist], [rdist, 0.0], c="darkblue", marker="D", s=110, zorder=10, label="Exp Apo/Holo")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title)
        ax.legend(fontsize=7.5)
        ax.grid(alpha=0.2)

    # Panel 3: PCA
    all_ca = np.concatenate([x[1] for x in plot_items], axis=0)
    feats = np.stack([coords_to_distmat_flat(c / 10.0) for c in all_ca], axis=0)
    mean_f = feats.mean(axis=0, keepdims=True)
    Xc = feats - mean_f
    _, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    vp = 100.0 * (sv ** 2) / ((sv ** 2).sum() + 1e-12)
    proj = Xc @ Vt[:2].T
    p_apo = (coords_to_distmat_flat(apo_ca_c / 10.0)[None, :] - mean_f) @ Vt[:2].T
    p_holo = (coords_to_distmat_flat(holo_ca_c / 10.0)[None, :] - mean_f) @ Vt[:2].T
    if p_apo[0, 0] > p_holo[0, 0]:
        proj[:, 0] *= -1.0
        p_apo[:, 0] *= -1.0
        p_holo[:, 0] *= -1.0
    off = 0
    for idx_m, (label, ca_m, *_) in enumerate(plot_items):
        nk = len(ca_m)
        axes[2].scatter(proj[off : off + nk, 0], proj[off : off + nk, 1], color=palette[idx_m], alpha=0.65, s=65, label=label)
        off += nk
    axes[2].scatter([p_apo[0, 0], p_holo[0, 0]], [p_apo[0, 1], p_holo[0, 1]], c="darkblue", marker="D", s=110, zorder=10, label="Exp Apo/Holo")
    axes[2].annotate(f"Apo ({ref_apo.name})", (p_apo[0, 0], p_apo[0, 1]), xytext=(5, 5), textcoords="offset points", fontsize=8, color="darkblue")
    axes[2].annotate(f"Holo ({ref_holo.name})", (p_holo[0, 0], p_holo[0, 1]), xytext=(5, 5), textcoords="offset points", fontsize=8, color="darkblue")
    axes[2].set_xlabel(f"PC1 ({vp[0]:.1f}%)")
    axes[2].set_ylabel(f"PC2 ({vp[1]:.1f}%)")
    axes[2].set_title("Cα Distance-Matrix PCA (All Methods)")
    axes[2].legend(fontsize=7.5)
    axes[2].grid(alpha=0.2)

    fig.tight_layout()
    png_path = out_root / f"{Path(out_root).name}.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {"exp_global_rmsd": round(ref_g, 3), "exp_pocket_rmsd": round(ref_p, 3), "methods": rows, "plot_path": str(png_path)}
    (out_root / "head_to_head_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    click.echo(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
