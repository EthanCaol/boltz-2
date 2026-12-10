"""Ligand-free two-state conformational benchmark evaluator (e.g. transporters, fold-switching, domain motion).

Strictly post-hoc: experimental State-1 / State-2 mmCIF structures are ONLY loaded here
for evaluation and plotting, never passed to inference or sampling.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import click
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.plotting import (
    align_sequences,
    coords_to_distmat_flat,
    kabsch_rmsd,
    load_chain_ca_from_cif,
    read_protein_sequence_from_fasta_or_yaml,
)


def evaluate_two_state_ensembles(
    ensembles: list[tuple[str, np.ndarray, np.ndarray, Optional[float]]],
    ref_ca: np.ndarray,
    sample_seq: str,
    state1_cif: str | Path,
    state1_chain: str,
    state1_label: str,
    state2_cif: str | Path,
    state2_chain: str,
    state2_label: str,
    out_dir: str | Path,
    title_prefix: str = "Two-State",
) -> dict[str, Any]:
    """Evaluate one or more sampled Cα ensembles against two experimental reference states."""
    out_path = Path(out_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)

    r1 = load_chain_ca_from_cif(state1_cif, chain_name=state1_chain, anchor_seq=sample_seq)
    r2 = load_chain_ca_from_cif(state2_cif, chain_name=state2_chain, anchor_seq=sample_seq)

    idx_s1, idx_1s = align_sequences(sample_seq, r1.sequence)
    idx_21, idx_12 = align_sequences(r2.sequence, r1.sequence)
    map_1_to_s = dict(zip(idx_1s, idx_s1))
    map_1_to_2 = dict(zip(idx_12, idx_21))
    common_1 = sorted(set(map_1_to_s) & set(map_1_to_2))

    c_s = [map_1_to_s[i] for i in common_1]
    c_2 = [map_1_to_2[i] for i in common_1]
    ca1 = r1.ca_coords[common_1]
    ca2 = r2.ca_coords[c_2]

    exp_rmsd = kabsch_rmsd(ca1, ca2)
    def_r1 = kabsch_rmsd(ref_ca[c_s], ca1)
    def_r2 = kabsch_rmsd(ref_ca[c_s], ca2)
    alt_is_state1 = def_r1 >= def_r2
    alt_label = state1_label if alt_is_state1 else state2_label

    method_reports: list[dict[str, Any]] = []
    plot_items = []
    for label, sca, sbetas, pr in ensembles:
        d1 = np.array([kabsch_rmsd(sca[k, c_s], ca1) for k in range(len(sca))])
        d2 = np.array([kabsch_rmsd(sca[k, c_s], ca2) for k in range(len(sca))])
        d_alt = d1 if alt_is_state1 else d2

        unique_b = sorted(set(float(x) for x in sbetas))
        best_branch: dict[str, Any] = {}
        best_m = float("inf")
        for b in unique_b:
            idx = np.where(np.isclose(sbetas, b))[0]
            if len(idx) == 0:
                continue
            m_val = float(d_alt[idx].mean())
            if m_val < best_m:
                best_m = m_val
                best_branch = {
                    "beta": round(b, 3),
                    "n": int(len(idx)),
                    "alt_min": round(float(d_alt[idx].min()), 3),
                    "alt_mean": round(m_val, 3),
                    "state1_min": round(float(d1[idx].min()), 3),
                    "state2_min": round(float(d2[idx].min()), 3),
                }

        method_reports.append(
            {
                "method": label,
                "n": int(len(sca)),
                "pass_rate": round(float(pr), 3) if pr is not None and np.isfinite(pr) else None,
                "state1_min": round(float(d1.min()), 3),
                "state1_mean": round(float(d1.mean()), 3),
                "state2_min": round(float(d2.min()), 3),
                "state2_mean": round(float(d2.mean()), 3),
                "alt_min": round(float(d_alt.min()), 3),
                "alt_mean": round(float(d_alt.mean()), 3),
                "best_branch": best_branch,
            }
        )
        plot_items.append((label, sca[:, c_s, :], d1, d2))

    # 2-panel plot: Global Cα RMSD scatter + Distance-Matrix 2D PCA
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    palette = plt.cm.tab10(np.linspace(0, 0.9, max(len(plot_items), 1)))
    for i, (label, _, d1, d2) in enumerate(plot_items):
        axes[0].scatter(d1, d2, color=palette[i], alpha=0.65, s=60, label=label)
    axes[0].plot([0, exp_rmsd], [exp_rmsd, 0], "k--", alpha=0.35)
    axes[0].scatter([0.0, exp_rmsd], [exp_rmsd, 0.0], c="darkblue", marker="D", s=110, zorder=10, label="Exp States")
    axes[0].scatter([def_r1], [def_r2], c="crimson", marker="*", s=200, zorder=12, edgecolors="black", label="Boltz-2 default")
    axes[0].set_xlabel(f"Global Cα RMSD to {state1_label} (Å)")
    axes[0].set_ylabel(f"Global Cα RMSD to {state2_label} (Å)")
    axes[0].set_title(f"{title_prefix} Two-State RMSD (Exp Δ={exp_rmsd:.2f} Å)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)

    all_ca = np.concatenate([x[1] for x in plot_items], axis=0)
    feats = np.stack([coords_to_distmat_flat(c / 10.0) for c in all_ca], axis=0)
    mf = feats.mean(0, keepdims=True)
    Xc = feats - mf
    _, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    vp = 100.0 * (sv**2) / ((sv**2).sum() + 1e-12)
    proj = Xc @ Vt[:2].T
    p1 = (coords_to_distmat_flat(ca1 / 10.0)[None, :] - mf) @ Vt[:2].T
    p2 = (coords_to_distmat_flat(ca2 / 10.0)[None, :] - mf) @ Vt[:2].T
    if p1[0, 0] > p2[0, 0]:
        proj[:, 0] *= -1
        p1[:, 0] *= -1
        p2[:, 0] *= -1
    off = 0
    for i, (label, cm, *_) in enumerate(plot_items):
        nk = len(cm)
        axes[1].scatter(proj[off : off + nk, 0], proj[off : off + nk, 1], color=palette[i], alpha=0.65, s=60, label=label)
        off += nk
    axes[1].scatter([p1[0, 0], p2[0, 0]], [p1[0, 1], p2[0, 1]], c="darkblue", marker="D", s=110, zorder=10, label="Exp States")
    axes[1].annotate(state1_label, (p1[0, 0], p1[0, 1]), xytext=(5, 5), textcoords="offset points", fontsize=8, color="darkblue")
    axes[1].annotate(state2_label, (p2[0, 0], p2[0, 1]), xytext=(5, 5), textcoords="offset points", fontsize=8, color="darkblue")
    axes[1].set_xlabel(f"PC1 ({vp[0]:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({vp[1]:.1f}%)")
    axes[1].set_title(f"{title_prefix} Distance-Matrix PCA")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2)

    fig.tight_layout()
    png_path = out_path / f"{title_prefix}_two_state_eval.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "title": title_prefix,
        "n_common_residues": int(len(common_1)),
        "state1": state1_label,
        "state2": state2_label,
        "alt_state": alt_label,
        "exp_rmsd": round(exp_rmsd, 3),
        "boltz2_default": {
            "to_state1": round(def_r1, 3),
            "to_state2": round(def_r2, 3),
        },
        "methods": method_reports,
        "plot_path": str(png_path),
    }
    (out_path / "two_state_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


@click.command()
@click.option("--run_dir", type=click.Path(exists=True), required=True)
@click.option("--input_fasta", type=click.Path(exists=True), required=True)
@click.option("--state1_cif", type=click.Path(exists=True), required=True)
@click.option("--state1_chain", type=str, required=True)
@click.option("--state1_label", type=str, default="State1")
@click.option("--state2_cif", type=click.Path(exists=True), required=True)
@click.option("--state2_chain", type=str, required=True)
@click.option("--state2_label", type=str, default="State2")
@click.option("--title", type=str, default="Target")
def main(
    run_dir: str,
    input_fasta: str,
    state1_cif: str,
    state1_chain: str,
    state1_label: str,
    state2_cif: str,
    state2_chain: str,
    state2_label: str,
    title: str,
) -> None:
    rdir = Path(run_dir).expanduser()
    seq = read_protein_sequence_from_fasta_or_yaml(input_fasta)
    ensembles = []
    ref_ca = None
    for rd in sorted(rdir.glob("round_*")):
        npz_p = rd / "ensemble_coords.npz"
        if not npz_p.exists():
            continue
        data = np.load(npz_p)
        if ref_ca is None and "ref_ca" in data:
            ref_ca = data["ref_ca"]
        pr = None
        rep_p = rd / "ensemble_report.json"
        if rep_p.exists():
            pr = json.loads(rep_p.read_text(encoding="utf-8")).get("physical_health", {}).get("pass_rate")
        cv_lbl = rd.name
        act_p = rd / "action.json"
        if act_p.exists():
            ad = json.loads(act_p.read_text(encoding="utf-8"))
            if ad.get("custom_cv"):
                cv_lbl = f"{rd.name}: {ad['custom_cv']['name']}"
        ensembles.append((cv_lbl, data["sample_ca"], data["sample_betas"], pr))
    if not ensembles or ref_ca is None:
        raise click.ClickException(f"No round_*/ensemble_coords.npz found in {rdir}")
    summary = evaluate_two_state_ensembles(
        ensembles=ensembles,
        ref_ca=ref_ca,
        sample_seq=seq,
        state1_cif=state1_cif,
        state1_chain=state1_chain,
        state1_label=state1_label,
        state2_cif=state2_cif,
        state2_chain=state2_chain,
        state2_label=state2_label,
        out_dir=rdir / "posthoc_two_state",
        title_prefix=title,
    )
    click.echo(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
