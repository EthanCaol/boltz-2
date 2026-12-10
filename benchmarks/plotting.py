"""ConforMix-style Cα RMSD and distance-matrix PCA plotting for post-hoc benchmark evaluation.

Strictly isolated from inference/sampling (``engine/``, ``perception/``, ``actions/``):
experimental Apo/Holo ``.cif`` structures are only loaded here for evaluation and visualization.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import click
import gemmi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from Bio import Align

_THREE_TO_ONE: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


@dataclass
class ReferenceStructure:
    """Experimental reference chain Cα coordinates (Å) and 1-letter sequence."""

    name: str
    ca_coords: np.ndarray  # Float[N_ref, 3] in Angstroms
    sequence: str
    chain_id: str = ""


def _make_aligner() -> Align.PairwiseAligner:
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = Align.substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    return aligner


def align_sequences(seq_a: str, seq_b: str) -> tuple[list[int], list[int]]:
    """Global BLOSUM62 alignment returning matched non-gap index lists ``(idx_a, idx_b)``."""
    aligner = _make_aligner()
    best = next(iter(aligner.align(seq_a, seq_b)))
    idx_a: list[int] = []
    idx_b: list[int] = []
    for a, b in zip(best.indices[0], best.indices[1]):
        if a != -1 and b != -1:
            idx_a.append(int(a))
            idx_b.append(int(b))
    if len(idx_a) < 3:
        msg = f"Sequence alignment yielded fewer than 3 matched residues ({len(idx_a)})."
        raise ValueError(msg)
    return idx_a, idx_b


def kabsch_rmsd(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
    """Compute proper-rotation Kabsch RMSD (Å) between matched coordinate arrays ``[N, 3]``."""
    P = np.asarray(coords_a, dtype=np.float64)
    Q = np.asarray(coords_b, dtype=np.float64)
    P = P - P.mean(axis=0, keepdims=True)
    Q = Q - Q.mean(axis=0, keepdims=True)
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.linalg.det(U @ Vt)
    R = U @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ Vt
    return float(np.sqrt(np.mean(np.sum((P @ R - Q) ** 2, axis=-1))))


def coords_to_distmat_flat(ca_xyz_nm: np.ndarray) -> np.ndarray:
    """Flatten upper triangle of pairwise Cα distance matrix (SE(3)-invariant, in nm)."""
    xyz = np.asarray(ca_xyz_nm, dtype=np.float64)
    diff = xyz[:, None, :] - xyz[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    r, c = np.triu_indices(dist.shape[0], k=1)
    return dist[r, c].astype(np.float32)


def _extract_chain_ca(chain: gemmi.Chain) -> tuple[np.ndarray, str]:
    coords: list[list[float]] = []
    seq: list[str] = []
    for res in chain:
        if res.name in _THREE_TO_ONE and "CA" in res:
            atom = res["CA"][0]
            coords.append([float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)])
            seq.append(_THREE_TO_ONE[res.name])
    if not coords:
        return np.zeros((0, 3), dtype=np.float64), ""
    return np.asarray(coords, dtype=np.float64), "".join(seq)


def load_chain_ca_from_cif(
    cif_path: str | Path,
    chain_name: Optional[str] = None,
    anchor_seq: Optional[str] = None,
    label: Optional[str] = None,
    min_chain_len: int = 10,
) -> ReferenceStructure:
    """Load Cα coordinates (Å) and sequence from an mmCIF/PDB file using ``gemmi``.

    If ``chain_name`` is provided, selects that exact chain. Otherwise, if ``anchor_seq``
    is provided, selects the protein chain with highest BLOSUM62 alignment score; else the
    first protein chain of length ``>= min_chain_len``.
    """
    path = Path(cif_path).expanduser()
    st = gemmi.read_structure(str(path))
    if len(st) == 0:
        msg = f"No models found in structure file: {path}"
        raise ValueError(msg)
    model = st[0]
    ref_label = label or path.stem

    if chain_name is not None:
        for ch in model:
            if ch.name.strip() == chain_name.strip():
                coords, seq = _extract_chain_ca(ch)
                if len(seq) == 0:
                    msg = f"Chain '{chain_name}' in {path} contains no protein CA atoms."
                    raise ValueError(msg)
                # Guard against mmCIF auth_asym_id vs label_asym_id mismatch (e.g. 3puw chain A vs E)
                if anchor_seq is not None and len(seq) >= min_chain_len:
                    ia, ib = align_sequences(anchor_seq, seq)
                    ident = sum(1 for a, b in zip(ia, ib) if anchor_seq[a] == seq[b]) / max(len(ia), 1)
                    if ident < 0.50:
                        break  # fall through to sequence-matched chain selection
                return ReferenceStructure(name=ref_label, ca_coords=coords, sequence=seq, chain_id=ch.name.strip())
        if anchor_seq is None:
            avail = [c.name for c in model]
            msg = f"Chain '{chain_name}' not found in {path} (available: {avail})."
            raise ValueError(msg)

    candidates: list[tuple[str, np.ndarray, str]] = []
    for ch in model:
        coords, seq = _extract_chain_ca(ch)
        if len(seq) >= min_chain_len:
            candidates.append((ch.name.strip(), coords, seq))
    if not candidates:
        msg = f"No protein chains (>= {min_chain_len} residues) found in {path}."
        raise ValueError(msg)

    if anchor_seq is not None:
        aligner = _make_aligner()
        best = max(candidates, key=lambda item: float(aligner.score(anchor_seq, item[2])))
    else:
        best = candidates[0]

    return ReferenceStructure(name=ref_label, ca_coords=best[1], sequence=best[2], chain_id=best[0])


def read_protein_sequence_from_fasta_or_yaml(path: str | Path) -> str:
    """Read the primary protein 1-letter sequence from a FASTA or Boltz-2 YAML file."""
    p = Path(path).expanduser()
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml

        data = yaml.safe_load(text) or {}
        for item in data.get("sequences", []):
            if isinstance(item, dict) and "protein" in item:
                return str(item["protein"]["sequence"]).strip()
        msg = f"No protein sequence found in YAML: {p}"
        raise ValueError(msg)

    seq_parts: list[str] = []
    reading_protein = True
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if seq_parts:
                break
            reading_protein = ("CCD" not in line.upper()) and ("SMILES" not in line.upper())
            continue
        if reading_protein:
            seq_parts.append(line)
    if not seq_parts:
        msg = f"No protein sequence found in FASTA: {p}"
        raise ValueError(msg)
    return "".join(seq_parts)


def load_ensemble_from_npz(
    npz_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Load persisted ``(sample_ca [N, L, 3], sample_betas [N], ref_ca [L, 3] | None)`` from ``.npz``."""
    npz = np.load(Path(npz_path).expanduser())
    if "sample_ca" in npz:
        sample_ca = np.asarray(npz["sample_ca"], dtype=np.float64)
    elif "sample_coords" in npz and "ca_idx" in npz:
        sample_ca = np.asarray(npz["sample_coords"][:, npz["ca_idx"], :], dtype=np.float64)
    else:
        msg = f"NPZ {npz_path} must contain `sample_ca` or (`sample_coords` and `ca_idx`)."
        raise ValueError(msg)

    sample_betas = (
        np.asarray(npz["sample_betas"], dtype=np.float64)
        if "sample_betas" in npz
        else np.full(len(sample_ca), np.nan, dtype=np.float64)
    )
    ref_ca: Optional[np.ndarray] = None
    if "ref_ca" in npz:
        ref_ca = np.asarray(npz["ref_ca"], dtype=np.float64)
    elif "ref_coords" in npz and "ca_idx" in npz:
        ref_ca = np.asarray(npz["ref_coords"][npz["ca_idx"], :], dtype=np.float64)

    return sample_ca, sample_betas, ref_ca


def _parse_beta_from_path(path: Path) -> float:
    """Parse beta target value from parent folder or filename (e.g. ``beta_4p0`` or ``target_2.5``)."""
    text = f"{path.parent.parent.name}/{path.parent.name}/{path.stem}"
    m = re.search(r"(?:beta|target)[_-]?([0-9]+(?:[p.][0-9]+)?)", text, flags=re.IGNORECASE)
    if m:
        return float(m.group(1).replace("p", "."))
    return float("nan")


def load_ensemble_from_cif_dir(
    cif_dir: str | Path,
    anchor_seq: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Recursively load sampled ``.cif`` structures into ``(sample_ca [N, L, 3], sample_betas [N], seq)``."""
    root = Path(cif_dir).expanduser()
    cif_files = sorted(p for p in root.rglob("*.cif") if "reference" not in p.parts)
    if not cif_files:
        msg = f"No .cif files found under {root}"
        raise FileNotFoundError(msg)

    ca_list: list[np.ndarray] = []
    betas: list[float] = []
    seq_ref: Optional[str] = anchor_seq

    for cf in cif_files:
        ref_s = load_chain_ca_from_cif(cf, anchor_seq=seq_ref)
        if seq_ref is None:
            seq_ref = ref_s.sequence
        if len(ref_s.ca_coords) == len(seq_ref):
            ca_list.append(ref_s.ca_coords)
            betas.append(_parse_beta_from_path(cf))

    if not ca_list or seq_ref is None:
        msg = f"Failed to extract consistent Cα arrays from {root}"
        raise ValueError(msg)
    return np.stack(ca_list, axis=0), np.asarray(betas, dtype=np.float64), seq_ref


def plot_rmsd_scatter(
    sample_ca: np.ndarray,
    sample_betas: np.ndarray,
    sample_seq: str,
    ref_x: ReferenceStructure,
    ref_y: ReferenceStructure,
    out_path: str | Path,
    system_id: str = "target",
    default_ref_ca: Optional[np.ndarray] = None,
    show_slope_minus_one: bool = True,
    filter_outliers: bool = False,
    title: Optional[str] = None,
) -> dict[str, Any]:
    """Plot ConforMix-style Cα RMSD scatter (x = ``ref_x``, y = ``ref_y``) colored by ``beta``."""
    ia_x, ib_x = align_sequences(sample_seq, ref_x.sequence)
    ia_y, ib_y = align_sequences(sample_seq, ref_y.sequence)
    ix_r, iy_r = align_sequences(ref_x.sequence, ref_y.sequence)
    rmsd_x_to_y = kabsch_rmsd(ref_x.ca_coords[ix_r], ref_y.ca_coords[iy_r])

    rxs: list[float] = []
    rys: list[float] = []
    betas_kept: list[float] = []
    points: list[dict[str, Any]] = []

    for i in range(len(sample_ca)):
        rx = kabsch_rmsd(sample_ca[i, ia_x], ref_x.ca_coords[ib_x])
        ry = kabsch_rmsd(sample_ca[i, ia_y], ref_y.ca_coords[ib_y])
        b_val = float(sample_betas[i])
        if filter_outliers and rmsd_x_to_y > 0 and (rx > rmsd_x_to_y * 2.5 or ry > rmsd_x_to_y * 2.5):
            continue
        rxs.append(rx)
        rys.append(ry)
        betas_kept.append(b_val)
        points.append({"sample_idx": i, "beta": b_val, "rmsd_x": round(rx, 4), "rmsd_y": round(ry, 4)})

    rx_arr = np.asarray(rxs, dtype=np.float64)
    ry_arr = np.asarray(rys, dtype=np.float64)
    b_arr = np.asarray(betas_kept, dtype=np.float64)

    def_rx: Optional[float] = None
    def_ry: Optional[float] = None
    if default_ref_ca is not None:
        def_rx = kabsch_rmsd(default_ref_ca[ia_x], ref_x.ca_coords[ib_x])
        def_ry = kabsch_rmsd(default_ref_ca[ia_y], ref_y.ca_coords[ib_y])

    fig, ax = plt.subplots(figsize=(8, 8))
    cmap = plt.cm.viridis

    if show_slope_minus_one and rmsd_x_to_y > 0:
        lx = np.linspace(0.0, rmsd_x_to_y, 100)
        ax.plot(
            lx,
            rmsd_x_to_y - lx,
            linestyle="--",
            color="gray",
            alpha=0.5,
            linewidth=1.2,
            label=f"slope -1 ({rmsd_x_to_y:.2f} A)",
        )

    unique_betas = sorted({float(b) for b in b_arr if np.isfinite(b)})
    by_beta: dict[str, dict[str, float]] = {}
    for i, b in enumerate(unique_betas):
        mask = np.isclose(b_arr, b)
        color = cmap(i / max(len(unique_betas) - 1, 1))
        ax.scatter(
            rx_arr[mask],
            ry_arr[mask],
            c=[color],
            label=f"{b:.1f} β",
            alpha=0.55,
            s=120,
            edgecolors="none",
        )
        by_beta[f"{b:g}"] = {
            "count": int(np.sum(mask)),
            "rmsd_x_mean": round(float(np.mean(rx_arr[mask])), 3),
            "rmsd_x_min": round(float(np.min(rx_arr[mask])), 3),
            "rmsd_y_mean": round(float(np.mean(ry_arr[mask])), 3),
            "rmsd_y_min": round(float(np.min(ry_arr[mask])), 3),
        }

    nan_mask = ~np.isfinite(b_arr)
    if np.any(nan_mask):
        ax.scatter(
            rx_arr[nan_mask],
            ry_arr[nan_mask],
            c="gray",
            alpha=0.4,
            s=90,
            label="unknown β",
        )

    if def_rx is not None and def_ry is not None:
        ax.scatter(
            def_rx,
            def_ry,
            c="crimson",
            marker="*",
            s=260,
            edgecolors="black",
            linewidths=1.0,
            zorder=11,
            label="Boltz-2 default ref",
        )

    for stem, (px, py) in {
        ref_x.name: (0.0, rmsd_x_to_y),
        ref_y.name: (rmsd_x_to_y, 0.0),
    }.items():
        ax.scatter(
            px,
            py,
            c="darkblue",
            marker="D",
            s=150,
            edgecolors="black",
            linewidths=1.5,
            zorder=10,
            label=f"ref ({stem})",
        )
        ax.annotate(
            stem,
            xy=(px, py),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
            color="darkblue",
            fontweight="bold",
        )

    all_vals = list(rx_arr) + list(ry_arr) + [rmsd_x_to_y]
    if def_rx is not None and def_ry is not None:
        all_vals.extend([def_rx, def_ry])
    ax_max = max(all_vals) * 1.08 + 0.4
    ax.set_xlim(0.0, ax_max)
    ax.set_ylim(0.0, ax_max)
    ax.set_xlabel(f"Ca RMSD to {ref_x.name} (A)", fontsize=12)
    ax.set_ylabel(f"Ca RMSD to {ref_y.name} (A)", fontsize=12)
    ax.set_title(
        title or f"{system_id} -- Boltz-2 ConforMix Ca RMSD (n={len(rx_arr)})",
        fontsize=13,
    )
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()

    out_p = Path(out_path).expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "plot_path": str(out_p),
        "ref_x": ref_x.name,
        "ref_y": ref_y.name,
        "ref_x_to_y_rmsd": round(rmsd_x_to_y, 4),
        "default_ref": (
            {"rmsd_x": round(def_rx, 4), "rmsd_y": round(def_ry, 4)}
            if def_rx is not None and def_ry is not None
            else None
        ),
        "n_samples": len(rx_arr),
        "by_beta": by_beta,
        "points": points,
    }


def plot_pca_scatter(
    sample_ca: np.ndarray,
    sample_betas: np.ndarray,
    sample_seq: str,
    refs: Sequence[ReferenceStructure],
    out_path: str | Path,
    system_id: str = "target",
    default_ref_ca: Optional[np.ndarray] = None,
    orient_pc1_by_refs: bool = True,
    title: Optional[str] = None,
) -> dict[str, Any]:
    """Plot ConforMix-style 2D distance-matrix PCA matching ``conformix-ethan/analysis_pca.py``."""
    # Determine common aligned CA positions across sample_seq and all experimental references
    ref_maps: dict[str, dict[int, int]] = {}
    common_set = set(range(len(sample_seq)))
    for ref in refs:
        ia, ib = align_sequences(sample_seq, ref.sequence)
        m = dict(zip(ia, ib))
        ref_maps[ref.name] = m
        common_set &= set(m.keys())

    common_anchor = sorted(common_set)
    n_common = len(common_anchor)
    if n_common < 4:
        msg = f"Fewer than 4 common aligned CA residues ({n_common}) across samples and refs."
        raise ValueError(msg)

    # Pairwise distance matrix upper triangle in nm (matching mdtraj units in conformix-ethan)
    X_np = np.stack(
        [coords_to_distmat_flat(sample_ca[i, common_anchor] * 0.1) for i in range(len(sample_ca))],
        axis=0,
    )
    X = torch.from_numpy(X_np).float()
    feat_mean = X.mean(dim=0, keepdim=True)
    Z = X - feat_mean
    _, _, Vh = torch.linalg.svd(Z, full_matrices=False)
    components = Vh[:2]  # [2, F]
    transformed = Z @ components.T  # [N, 2]

    total_var = torch.var(Z, dim=0, correction=0).sum().clamp(min=1e-12)
    explained_var = torch.var(transformed, dim=0, correction=0)
    var_ratio = (explained_var / total_var * 100.0).numpy()

    def _project(ca_angstrom: np.ndarray) -> tuple[float, float]:
        ft = torch.from_numpy(coords_to_distmat_flat(ca_angstrom * 0.1)).float().unsqueeze(0)
        proj = ((ft - feat_mean) @ components.T)[0]
        return float(proj[0].item()), float(proj[1].item())

    ref_projections: dict[str, tuple[float, float]] = {}
    for ref in refs:
        idx_r = [ref_maps[ref.name][i] for i in common_anchor]
        ref_projections[ref.name] = _project(ref.ca_coords[idx_r])

    def_proj: Optional[tuple[float, float]] = (
        _project(default_ref_ca[common_anchor]) if default_ref_ca is not None else None
    )

    # Consistent PC1 orientation: refs[0] on left, refs[1] on right when >= 2 refs
    if orient_pc1_by_refs and len(refs) >= 2:
        p0 = ref_projections[refs[0].name][0]
        p1 = ref_projections[refs[1].name][0]
        if p0 > p1:
            transformed[:, 0] *= -1.0
            ref_projections = {k: (-v[0], v[1]) for k, v in ref_projections.items()}
            if def_proj is not None:
                def_proj = (-def_proj[0], def_proj[1])

    pc1 = transformed[:, 0].numpy()
    pc2 = transformed[:, 1].numpy()

    all_x = list(pc1) + [v[0] for v in ref_projections.values()]
    all_y = list(pc2) + [v[1] for v in ref_projections.values()]
    if def_proj is not None:
        all_x.append(def_proj[0])
        all_y.append(def_proj[1])

    span = max(max(all_x) - min(all_x), max(all_y) - min(all_y))
    margin = span * 0.08 + 1e-6
    cx = (max(all_x) + min(all_x)) / 2.0
    cy = (max(all_y) + min(all_y)) / 2.0
    half = span / 2.0 + margin

    fig, ax = plt.subplots(figsize=(8, 8))
    cmap = plt.cm.viridis

    unique_betas = sorted({float(b) for b in sample_betas if np.isfinite(b)})
    by_beta: dict[str, dict[str, float]] = {}
    for i, b in enumerate(unique_betas):
        mask = np.isclose(sample_betas, b)
        color = cmap(i / max(len(unique_betas) - 1, 1))
        ax.scatter(
            pc1[mask],
            pc2[mask],
            c=[color],
            label=f"{b:.1f} β",
            alpha=0.50,
            s=120,
            edgecolors="none",
        )
        by_beta[f"{b:g}"] = {
            "pc1_mean": round(float(np.mean(pc1[mask])), 3),
            "pc2_mean": round(float(np.mean(pc2[mask])), 3),
        }

    nan_mask = ~np.isfinite(sample_betas)
    if np.any(nan_mask):
        ax.scatter(pc1[nan_mask], pc2[nan_mask], c="gray", alpha=0.4, s=90, label="unknown β")

    if def_proj is not None:
        ax.scatter(
            def_proj[0],
            def_proj[1],
            c="crimson",
            marker="*",
            s=260,
            edgecolors="black",
            linewidths=1.0,
            zorder=11,
            label="Boltz-2 default ref",
        )

    for stem, (px, py) in ref_projections.items():
        ax.scatter(
            px,
            py,
            c="darkblue",
            marker="D",
            s=150,
            edgecolors="black",
            linewidths=1.5,
            zorder=10,
            label=f"ref ({stem})",
        )
        ax.annotate(
            stem,
            xy=(px, py),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
            color="darkblue",
            fontweight="bold",
        )

    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_xlabel(f"PC1 ({var_ratio[0]:.1f}%)", fontsize=12)
    ax.set_ylabel(f"PC2 ({var_ratio[1]:.1f}%)", fontsize=12)
    ax.set_title(
        title or f"{system_id} -- Boltz-2 ConforMix PCA (n={len(pc1)}, common Ca={n_common})",
        fontsize=12,
    )
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()

    out_p = Path(out_path).expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "plot_path": str(out_p),
        "n_samples": int(len(pc1)),
        "n_common_ca": n_common,
        "feat_dim": int(X.shape[1]),
        "pc1_var_pct": round(float(var_ratio[0]), 2),
        "pc2_var_pct": round(float(var_ratio[1]), 2),
        "ref_projections": {k: {"pc1": round(v[0], 3), "pc2": round(v[1], 3)} for k, v in ref_projections.items()},
        "default_ref_projection": (
            {"pc1": round(def_proj[0], 3), "pc2": round(def_proj[1], 3)} if def_proj is not None else None
        ),
        "by_beta": by_beta,
    }


def plot_rmsd_and_pca(
    sample_ca: np.ndarray,
    sample_betas: np.ndarray,
    sample_seq: str,
    refs: Sequence[ReferenceStructure],
    out_dir: str | Path,
    system_id: str = "target",
    default_ref_ca: Optional[np.ndarray] = None,
    filter_outliers: bool = False,
) -> dict[str, Any]:
    """Generate both Cα RMSD (when >=2 refs) and distance-matrix PCA plots + JSON summary."""
    out_root = Path(out_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"system_id": system_id}
    if len(refs) >= 2:
        summary["rmsd"] = plot_rmsd_scatter(
            sample_ca=sample_ca,
            sample_betas=sample_betas,
            sample_seq=sample_seq,
            ref_x=refs[0],
            ref_y=refs[1],
            out_path=out_root / f"{system_id}_rmsd.png",
            system_id=system_id,
            default_ref_ca=default_ref_ca,
            filter_outliers=filter_outliers,
        )

    summary["pca"] = plot_pca_scatter(
        sample_ca=sample_ca,
        sample_betas=sample_betas,
        sample_seq=sample_seq,
        refs=refs,
        out_path=out_root / f"{system_id}_pca.png",
        system_id=system_id,
        default_ref_ca=default_ref_ca,
    )

    (out_root / f"{system_id}_eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def _parse_ref_spec(spec: str) -> tuple[str, Optional[str]]:
    """Parse ``/path/to/1pkl.cif:B`` into ``('/path/to/1pkl.cif', 'B')``."""
    if ":" in spec:
        path_part, chain_part = spec.rsplit(":", 1)
        if chain_part and "/" not in chain_part and "\\" not in chain_part:
            return path_part, chain_part
    return spec, None


@click.command()
@click.option("--npz", type=click.Path(exists=True), default=None, help="Persisted ensemble .npz containing sample_ca/sample_betas.")
@click.option("--cif_dir", type=click.Path(exists=True), default=None, help="Directory of sampled .cif files (alternative to --npz).")
@click.option("--fasta", "seq_file", type=click.Path(exists=True), default=None, help="FASTA or Boltz-2 YAML supplying the sampled protein sequence (required with --npz).")
@click.option("--ref", "ref_specs", multiple=True, help="Experimental reference CIF path, optionally with `:CHAIN` suffix (e.g. `1pkl.cif:B`). Pass twice for RMSD plot.")
@click.option("--system_id", type=str, default="target", show_default=True)
@click.option("--out_dir", type=click.Path(), default="./benchmark_plots", show_default=True)
@click.option("--filter_outliers", is_flag=True, default=False)
def main(
    npz: Optional[str],
    cif_dir: Optional[str],
    seq_file: Optional[str],
    ref_specs: tuple[str, ...],
    system_id: str,
    out_dir: str,
    filter_outliers: bool,
) -> None:
    """Plot ConforMix-style Cα RMSD and distance-matrix PCA from persisted Boltz-2 ensembles."""
    if (npz is None) == (cif_dir is None):
        raise click.UsageError("Specify exactly one of --npz or --cif_dir.")

    default_ref_ca: Optional[np.ndarray] = None
    if npz is not None:
        if seq_file is None:
            raise click.UsageError("--fasta (FASTA or YAML sequence file) is required when using --npz.")
        sample_seq = read_protein_sequence_from_fasta_or_yaml(seq_file)
        sample_ca, sample_betas, default_ref_ca = load_ensemble_from_npz(npz)
    else:
        assert cif_dir is not None
        anchor_seq = read_protein_sequence_from_fasta_or_yaml(seq_file) if seq_file else None
        sample_ca, sample_betas, sample_seq = load_ensemble_from_cif_dir(cif_dir, anchor_seq=anchor_seq)

    refs: list[ReferenceStructure] = []
    for spec in ref_specs:
        rpath, chain_name = _parse_ref_spec(spec)
        refs.append(
            load_chain_ca_from_cif(
                cif_path=rpath,
                chain_name=chain_name,
                anchor_seq=sample_seq,
            )
        )

    summary = plot_rmsd_and_pca(
        sample_ca=sample_ca,
        sample_betas=sample_betas,
        sample_seq=sample_seq,
        refs=refs,
        out_dir=out_dir,
        system_id=system_id,
        default_ref_ca=default_ref_ca,
        filter_outliers=filter_outliers,
    )
    click.echo(f"Saved evaluation plots to {out_dir}")
    if "rmsd" in summary:
        click.echo(f"  RMSD plot: {summary['rmsd']['plot_path']} (ref_x<->ref_y={summary['rmsd']['ref_x_to_y_rmsd']:.2f} A)")
    click.echo(
        f"  PCA plot : {summary['pca']['plot_path']} "
        f"(PC1={summary['pca']['pc1_var_pct']:.1f}%, PC2={summary['pca']['pc2_var_pct']:.1f}%)"
    )


if __name__ == "__main__":
    main()
