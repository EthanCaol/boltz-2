"""Post-hoc cryptic-pocket benchmark evaluation (strictly isolated from inference).

Evaluates saved sampling ensembles (``ensemble_coords.npz``) against experimental Apo and Holo
mmCIF structures using both:
1. Global Cα Kabsch RMSD to Apo and Holo
2. Core-shell Pocket Cα RMSD (Kabsch-aligned on ``DSSP(H/E) \\ pocket``, evaluated on pocket
   residues within ``pocket_cutoff`` Å of the experimental holo ligand)
3. SE(3)-invariant Cα distance-matrix SVD-PCA projection
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import click
import gemmi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.plotting import (
    _THREE_TO_ONE,
    ReferenceStructure,
    align_sequences,
    coords_to_distmat_flat,
    kabsch_rmsd,
    load_chain_ca_from_cif,
    read_protein_sequence_from_fasta_or_yaml,
)
from engine.context import compute_dssp_ss_mask


def extract_holo_pocket_and_scaffold(
    holo_cif: str | Path,
    chain_name: str,
    ligand_name: str,
    pocket_cutoff: float = 5.0,
) -> tuple[ReferenceStructure, np.ndarray, np.ndarray]:
    """Extract holo Cα coordinates, pocket mask (within cutoff of ligand), and DSSP scaffold mask.

    Returns ``(ref_struct, pocket_mask [N], scaffold_mask [N])`` aligned to ``ref_struct``.
    """
    st = gemmi.read_structure(str(Path(holo_cif).expanduser()))
    model = st[0]
    chain = model[chain_name]

    # Gather ligand heavy-atom coordinates across all chains (holo ligand may share chain or be separate)
    lig_coords: list[list[float]] = []
    for ch in model:
        for res in ch:
            if res.name.strip().upper() == ligand_name.strip().upper():
                for atom in res:
                    if atom.element.name != "H":
                        lig_coords.append([float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)])
    if not lig_coords:
        msg = f"Ligand '{ligand_name}' not found in {holo_cif}"
        raise ValueError(msg)
    lig_arr = np.asarray(lig_coords, dtype=np.float64)

    ca_coords: list[list[float]] = []
    ncaco_coords: list[list[list[float]]] = []
    ncaco_valid: list[bool] = []
    seq: list[str] = []
    is_pocket: list[bool] = []

    for res in chain:
        if res.name not in _THREE_TO_ONE or "CA" not in res:
            continue
        ca = res["CA"][0]
        ca_coords.append([float(ca.pos.x), float(ca.pos.y), float(ca.pos.z)])
        seq.append(_THREE_TO_ONE[res.name])

        # Backbone N, CA, C, O for pure-Python DSSP
        bb = []
        ok = True
        for aname in ("N", "CA", "C", "O"):
            if aname in res:
                a = res[aname][0]
                bb.append([float(a.pos.x), float(a.pos.y), float(a.pos.z)])
            else:
                bb.append([0.0, 0.0, 0.0])
                ok = False
        ncaco_coords.append(bb)
        ncaco_valid.append(ok)

        # Heavy-atom min distance to ligand
        res_heavy = np.asarray(
            [
                [float(a.pos.x), float(a.pos.y), float(a.pos.z)]
                for a in res
                if a.element.name != "H"
            ],
            dtype=np.float64,
        )
        if len(res_heavy) > 0:
            dmat = np.sqrt(
                np.sum((res_heavy[:, None, :] - lig_arr[None, :, :]) ** 2, axis=-1)
            )
            is_pocket.append(bool(dmat.min() <= pocket_cutoff))
        else:
            is_pocket.append(False)

    ca_arr = np.asarray(ca_coords, dtype=np.float64)
    ss_mask_t, _ = compute_dssp_ss_mask(
        np.asarray(ncaco_coords, dtype=np.float64),
        valid_mask=np.asarray(ncaco_valid, dtype=bool),
    )
    ss_mask = ss_mask_t.numpy().astype(bool)
    pocket_mask = np.asarray(is_pocket, dtype=bool)
    scaffold_mask = ss_mask & (~pocket_mask)
    if scaffold_mask.sum() < 3:
        scaffold_mask = ~pocket_mask

    ref = ReferenceStructure(
        name=f"{Path(holo_cif).stem}_{chain_name}",
        ca_coords=ca_arr,
        sequence="".join(seq),
        chain_id=chain_name,
    )
    return ref, pocket_mask, scaffold_mask


def core_shell_rmsd(
    mobile_ca: np.ndarray,
    target_ca: np.ndarray,
    align_mask: np.ndarray,
    eval_mask: np.ndarray,
) -> float:
    """Weighted Kabsch alignment on ``align_mask``, RMSD evaluated on ``eval_mask`` (Å)."""
    if align_mask.sum() < 3 or eval_mask.sum() < 1:
        return float("nan")
    a = np.asarray(mobile_ca, dtype=np.float64)
    b = np.asarray(target_ca, dtype=np.float64)
    w = align_mask.astype(np.float64)
    w_sum = w.sum()
    ca = (w[:, None] * a).sum(axis=0) / w_sum
    cb = (w[:, None] * b).sum(axis=0) / w_sum
    ac = a - ca
    bc = b - cb
    H = (w[:, None] * ac).T @ bc
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(U @ Vt)
    R = U @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ Vt
    a_rot = ac @ R
    em = eval_mask.astype(bool)
    return float(np.sqrt(np.mean(np.sum((a_rot[em] - bc[em]) ** 2, axis=-1))))


def evaluate_agent_run(
    run_dir: str | Path,
    input_fasta: str | Path,
    apo_cif: str | Path,
    apo_chain: str,
    holo_cif: str | Path,
    holo_chain: str,
    ligand_name: str,
    out_dir: Optional[str | Path] = None,
    pocket_cutoff: float = 5.0,
) -> dict[str, Any]:
    """Evaluate all rounds of an agent run against experimental Apo and Holo structures."""
    run_path = Path(run_dir).expanduser()
    eval_out = Path(out_dir).expanduser() if out_dir else (run_path / "posthoc_eval")
    eval_out.mkdir(parents=True, exist_ok=True)

    seq_sample = read_protein_sequence_from_fasta_or_yaml(input_fasta)
    ref_apo = load_chain_ca_from_cif(apo_cif, chain_name=apo_chain, anchor_seq=seq_sample)
    ref_holo, holo_pocket_mask, holo_scaffold_mask = extract_holo_pocket_and_scaffold(
        holo_cif=holo_cif,
        chain_name=holo_chain,
        ligand_name=ligand_name,
        pocket_cutoff=pocket_cutoff,
    )

    # Alignences: sample <-> apo, sample <-> holo, apo <-> holo
    idx_s_apo, idx_apo_s = align_sequences(seq_sample, ref_apo.sequence)
    idx_s_holo, idx_holo_s = align_sequences(seq_sample, ref_holo.sequence)
    idx_apo_holo, idx_holo_apo = align_sequences(ref_apo.sequence, ref_holo.sequence)

    # Map holo pocket/scaffold masks onto common (sample <-> apo <-> holo) indices
    holo_to_sample = {h: s for s, h in zip(idx_s_holo, idx_holo_s)}
    holo_to_apo = {h: a for a, h in zip(idx_apo_holo, idx_holo_apo)}
    common_holo = sorted(set(holo_to_sample.keys()) & set(holo_to_apo.keys()))
    c_sample = [holo_to_sample[h] for h in common_holo]
    c_apo = [holo_to_apo[h] for h in common_holo]
    c_holo = common_holo
    c_pocket = holo_pocket_mask[c_holo]
    c_scaffold = holo_scaffold_mask[c_holo]

    apo_ca_c = ref_apo.ca_coords[c_apo]
    holo_ca_c = ref_holo.ca_coords[c_holo]

    ref_global_dist = kabsch_rmsd(apo_ca_c, holo_ca_c)
    ref_pocket_dist = core_shell_rmsd(apo_ca_c, holo_ca_c, c_scaffold, c_pocket)

    # Discover rounds
    round_dirs = sorted(p for p in run_path.glob("round_*") if (p / "ensemble_coords.npz").exists())
    default_ref_ca: Optional[np.ndarray] = None

    rounds_report: list[dict[str, Any]] = []
    all_plot_data: list[dict[str, Any]] = []

    for rdir in round_dirs:
        npz = np.load(rdir / "ensemble_coords.npz")
        sample_ca = npz["sample_ca"]  # [N, N_prot, 3]
        sample_betas = npz["sample_betas"]
        if default_ref_ca is None and "ref_ca" in npz:
            default_ref_ca = npz["ref_ca"]

        action_data = {}
        if (rdir / "action.json").exists():
            action_data = json.loads((rdir / "action.json").read_text(encoding="utf-8"))
        ens_data = {}
        if (rdir / "ensemble_report.json").exists():
            ens_data = json.loads((rdir / "ensemble_report.json").read_text(encoding="utf-8"))

        cv_label = (
            action_data.get("custom_cv", {}).get("name")
            if action_data.get("custom_cv")
            else "+".join(c.get("name", "rmsd") for c in action_data.get("cvs", []))
        ) or rdir.name

        g_apo, g_holo, p_apo, p_holo = [], [], [], []
        for k in range(sample_ca.shape[0]):
            sc = sample_ca[k, c_sample, :]
            g_apo.append(kabsch_rmsd(sc, apo_ca_c))
            g_holo.append(kabsch_rmsd(sc, holo_ca_c))
            p_apo.append(core_shell_rmsd(sc, apo_ca_c, c_scaffold, c_pocket))
            p_holo.append(core_shell_rmsd(sc, holo_ca_c, c_scaffold, c_pocket))

        g_apo_a = np.asarray(g_apo)
        g_holo_a = np.asarray(g_holo)
        p_apo_a = np.asarray(p_apo)
        p_holo_a = np.asarray(p_holo)

        rounds_report.append(
            {
                "round": rdir.name,
                "cv_name": cv_label,
                "num_samples": int(sample_ca.shape[0]),
                "pass_rate": ens_data.get("physical_health", {}).get("pass_rate"),
                "global_rmsd_to_apo": {
                    "min": round(float(g_apo_a.min()), 3),
                    "mean": round(float(g_apo_a.mean()), 3),
                    "max": round(float(g_apo_a.max()), 3),
                },
                "global_rmsd_to_holo": {
                    "min": round(float(g_holo_a.min()), 3),
                    "mean": round(float(g_holo_a.mean()), 3),
                    "max": round(float(g_holo_a.max()), 3),
                },
                "pocket_rmsd_to_apo": {
                    "min": round(float(p_apo_a.min()), 3),
                    "mean": round(float(p_apo_a.mean()), 3),
                    "max": round(float(p_apo_a.max()), 3),
                },
                "pocket_rmsd_to_holo": {
                    "min": round(float(p_holo_a.min()), 3),
                    "mean": round(float(p_holo_a.mean()), 3),
                    "max": round(float(p_holo_a.max()), 3),
                },
            }
        )
        all_plot_data.append(
            {
                "label": f"{rdir.name}: {cv_label}",
                "sample_ca_c": sample_ca[:, c_sample, :],
                "betas": sample_betas,
                "g_apo": g_apo_a,
                "g_holo": g_holo_a,
                "p_apo": p_apo_a,
                "p_holo": p_holo_a,
            }
        )

    default_metrics: dict[str, Any] = {}
    if default_ref_ca is not None:
        d_c = default_ref_ca[c_sample, :]
        default_metrics = {
            "global_rmsd_to_apo": round(kabsch_rmsd(d_c, apo_ca_c), 3),
            "global_rmsd_to_holo": round(kabsch_rmsd(d_c, holo_ca_c), 3),
            "pocket_rmsd_to_apo": round(core_shell_rmsd(d_c, apo_ca_c, c_scaffold, c_pocket), 3),
            "pocket_rmsd_to_holo": round(core_shell_rmsd(d_c, holo_ca_c, c_scaffold, c_pocket), 3),
        }

    # Plot 3-panel summary figure: Global RMSD | Pocket RMSD | Distance-matrix SVD-PCA
    fig, axes = plt.subplots(1, 3, figsize=(19, 6))
    colors = plt.cm.tab10(np.linspace(0, 0.8, max(len(all_plot_data), 1)))

    # Panel 1: Global Ca RMSD
    ax = axes[0]
    for i, item in enumerate(all_plot_data):
        ax.scatter(
            item["g_apo"], item["g_holo"],
            color=colors[i], alpha=0.65, s=65, label=item["label"], edgecolors="none"
        )
    ax.plot([0, ref_global_dist], [ref_global_dist, 0], "k--", alpha=0.35, lw=1.2)
    ax.scatter([0.0, ref_global_dist], [ref_global_dist, 0.0], c="darkblue", marker="D", s=110, zorder=10, label="Exp Apo/Holo")
    ax.annotate(ref_apo.name, (0.0, ref_global_dist), xytext=(5, 5), textcoords="offset points", fontsize=8, color="darkblue")
    ax.annotate(ref_holo.name, (ref_global_dist, 0.0), xytext=(5, 5), textcoords="offset points", fontsize=8, color="darkblue")
    if default_metrics:
        ax.scatter(
            [default_metrics["global_rmsd_to_apo"]],
            [default_metrics["global_rmsd_to_holo"]],
            c="crimson", marker="*", s=220, zorder=12, edgecolors="black", label="Boltz-2 default",
        )
    g_max = max([ref_global_dist] + [float(x["g_apo"].max()) for x in all_plot_data] + [float(x["g_holo"].max()) for x in all_plot_data]) * 1.1 + 0.3
    ax.set_xlim(0, g_max)
    ax.set_ylim(0, g_max)
    ax.set_xlabel(f"Global Cα RMSD to Apo {ref_apo.name} (Å)")
    ax.set_ylabel(f"Global Cα RMSD to Holo {ref_holo.name} (Å)")
    ax.set_title(f"Global Cα RMSD (Apo–Holo = {ref_global_dist:.2f} Å)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.2)

    # Panel 2: Core-shell Pocket Ca RMSD
    ax = axes[1]
    for i, item in enumerate(all_plot_data):
        ax.scatter(
            item["p_apo"], item["p_holo"],
            color=colors[i], alpha=0.65, s=65, label=item["label"], edgecolors="none"
        )
    ax.plot([0, ref_pocket_dist], [ref_pocket_dist, 0], "k--", alpha=0.35, lw=1.2)
    ax.scatter([0.0, ref_pocket_dist], [ref_pocket_dist, 0.0], c="darkblue", marker="D", s=110, zorder=10, label="Exp Apo/Holo")
    ax.annotate(ref_apo.name, (0.0, ref_pocket_dist), xytext=(5, 5), textcoords="offset points", fontsize=8, color="darkblue")
    ax.annotate(ref_holo.name, (ref_pocket_dist, 0.0), xytext=(5, 5), textcoords="offset points", fontsize=8, color="darkblue")
    if default_metrics:
        ax.scatter(
            [default_metrics["pocket_rmsd_to_apo"]],
            [default_metrics["pocket_rmsd_to_holo"]],
            c="crimson", marker="*", s=220, zorder=12, edgecolors="black", label="Boltz-2 default",
        )
    p_max = max([ref_pocket_dist] + [float(x["p_apo"].max()) for x in all_plot_data] + [float(x["p_holo"].max()) for x in all_plot_data]) * 1.1 + 0.3
    ax.set_xlim(0, p_max)
    ax.set_ylim(0, p_max)
    ax.set_xlabel(f"Pocket Cα RMSD to Apo {ref_apo.name} (Å)")
    ax.set_ylabel(f"Pocket Cα RMSD to Holo {ref_holo.name} (Å)")
    ax.set_title(f"Pocket Cα RMSD (n_pocket={int(c_pocket.sum())}, Apo–Holo = {ref_pocket_dist:.2f} Å)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.2)

    # Panel 3: Distance-matrix SVD-PCA across all samples + Apo/Holo/Default
    ax = axes[2]
    all_sample_ca = np.concatenate([x["sample_ca_c"] for x in all_plot_data], axis=0)
    feats_samples = np.stack([coords_to_distmat_flat(c / 10.0) for c in all_sample_ca], axis=0)
    mean_f = feats_samples.mean(axis=0, keepdims=True)
    Xc = feats_samples - mean_f
    _, svals, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = (svals ** 2) / max(len(Xc) - 1, 1)
    var_pct = 100.0 * var / (var.sum() + 1e-12)
    proj_all = Xc @ Vt[:2].T
    proj_apo = (coords_to_distmat_flat(apo_ca_c / 10.0)[None, :] - mean_f) @ Vt[:2].T
    proj_holo = (coords_to_distmat_flat(holo_ca_c / 10.0)[None, :] - mean_f) @ Vt[:2].T
    if proj_apo[0, 0] > proj_holo[0, 0]:
        proj_all[:, 0] *= -1.0
        proj_apo[:, 0] *= -1.0
        proj_holo[:, 0] *= -1.0
        sign_flip = -1.0
    else:
        sign_flip = 1.0

    offset = 0
    for i, item in enumerate(all_plot_data):
        n_k = item["sample_ca_c"].shape[0]
        ax.scatter(
            proj_all[offset : offset + n_k, 0],
            proj_all[offset : offset + n_k, 1],
            color=colors[i], alpha=0.65, s=65, label=item["label"], edgecolors="none",
        )
        offset += n_k
    ax.scatter([proj_apo[0, 0], proj_holo[0, 0]], [proj_apo[0, 1], proj_holo[0, 1]], c="darkblue", marker="D", s=110, zorder=10, label="Exp Apo/Holo")
    ax.annotate(f"Apo ({ref_apo.name})", (proj_apo[0, 0], proj_apo[0, 1]), xytext=(5, 5), textcoords="offset points", fontsize=8, color="darkblue")
    ax.annotate(f"Holo ({ref_holo.name})", (proj_holo[0, 0], proj_holo[0, 1]), xytext=(5, 5), textcoords="offset points", fontsize=8, color="darkblue")
    if default_ref_ca is not None:
        proj_def = (coords_to_distmat_flat(default_ref_ca[c_sample, :] / 10.0)[None, :] - mean_f) @ Vt[:2].T
        proj_def[:, 0] *= sign_flip
        ax.scatter([proj_def[0, 0]], [proj_def[0, 1]], c="crimson", marker="*", s=220, zorder=12, edgecolors="black", label="Boltz-2 default")
    ax.set_xlabel(f"PC1 ({var_pct[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({var_pct[1]:.1f}%)")
    ax.set_title("Cα Distance-Matrix PCA")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig_path = eval_out / "cryptic_pocket_eval.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "apo_ref": ref_apo.name,
        "holo_ref": ref_holo.name,
        "ligand": ligand_name,
        "n_common_residues": len(common_holo),
        "n_pocket_residues": int(c_pocket.sum()),
        "n_scaffold_residues": int(c_scaffold.sum()),
        "exp_apo_holo_global_rmsd": round(ref_global_dist, 3),
        "exp_apo_holo_pocket_rmsd": round(ref_pocket_dist, 3),
        "boltz2_default": default_metrics,
        "rounds": rounds_report,
        "plot_path": str(fig_path),
    }
    (eval_out / "eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


@click.command()
@click.option("--run_dir", type=click.Path(exists=True), required=True)
@click.option("--input_fasta", type=click.Path(exists=True), required=True)
@click.option("--apo_cif", type=click.Path(exists=True), required=True)
@click.option("--apo_chain", type=str, required=True)
@click.option("--holo_cif", type=click.Path(exists=True), required=True)
@click.option("--holo_chain", type=str, required=True)
@click.option("--ligand_name", type=str, required=True)
@click.option("--out_dir", type=click.Path(), default=None)
def main(
    run_dir: str,
    input_fasta: str,
    apo_cif: str,
    apo_chain: str,
    holo_cif: str,
    holo_chain: str,
    ligand_name: str,
    out_dir: Optional[str],
) -> None:
    res = evaluate_agent_run(
        run_dir=run_dir,
        input_fasta=input_fasta,
        apo_cif=apo_cif,
        apo_chain=apo_chain,
        holo_cif=holo_cif,
        holo_chain=holo_chain,
        ligand_name=ligand_name,
        out_dir=out_dir,
    )
    click.echo(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
