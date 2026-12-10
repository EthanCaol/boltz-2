"""Static and dynamic anatomy analyzer for initial Boltz-2 default predictions."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import eigh
from scipy.spatial.distance import squareform
from torch import Tensor

from engine.context import ProteinContext
from perception.anm import ANMAnalysisResult, compute_anm_modes
from perception.pocket import analyze_pocket_environment
from perception.report import StaticAnatomyReport


def _extract_ss_segments(ss_codes: Sequence[str], res_ids: np.ndarray) -> list[dict[str, Any]]:
    """Collapse per-residue DSSP codes into contiguous (H/E/C) intervals."""
    segments: list[dict[str, Any]] = []
    N = len(ss_codes)
    i = 0
    while i < N:
        code = ss_codes[i]
        j = i + 1
        while j < N and ss_codes[j] == code:
            j += 1
        segments.append(
            {
                "ss": code,
                "start_res": int(res_ids[i]),
                "end_res": int(res_ids[j - 1]),
                "length": int(j - i),
            }
        )
        i = j
    return segments


def _to_prot_1d(
    arr_like: Optional[Tensor | np.ndarray],
    ctx: ProteinContext,
) -> Optional[np.ndarray]:
    """Slice a token-level or protein-residue-level 1D/2D array to ``[N_prot]``."""
    if arr_like is None:
        return None
    arr = (
        arr_like.detach().cpu().numpy().astype(np.float32)
        if isinstance(arr_like, Tensor)
        else np.asarray(arr_like, dtype=np.float32)
    )
    if arr.ndim == 2:
        arr = arr[0]
    if arr.size > 0 and float(np.nanmax(arr)) > 1.5 and arr.ndim == 1:
        # Normalize pLDDT if on 0..100 scale
        arr = arr / 100.0
    N_prot = ctx.num_protein_residues
    if len(arr) == N_prot:
        return arr
    if "token_pad_mask" in ctx.feats and "mol_type" in ctx.feats:
        t_pad = ctx.feats["token_pad_mask"]
        t_mol = ctx.feats["mol_type"]
        t_pad_np = (t_pad[0] if t_pad.ndim == 2 else t_pad).detach().cpu().numpy().astype(bool)
        t_mol_np = (t_mol[0] if t_mol.ndim == 2 else t_mol).detach().cpu().numpy()
        prot_mask = t_pad_np & (t_mol_np == 0)
        if len(arr) == len(prot_mask):
            return arr[prot_mask]
    return arr[:N_prot]


def _to_prot_2d(
    mat_like: Optional[Tensor | np.ndarray],
    ctx: ProteinContext,
) -> Optional[np.ndarray]:
    """Slice a ``[N_tok, N_tok]`` (or ``[B, N_tok, N_tok]``) PAE/PDE matrix to ``[N_prot, N_prot]``."""
    if mat_like is None:
        return None
    mat = (
        mat_like.detach().cpu().numpy().astype(np.float32)
        if isinstance(mat_like, Tensor)
        else np.asarray(mat_like, dtype=np.float32)
    )
    if mat.ndim == 3:
        mat = mat[0]
    N_prot = ctx.num_protein_residues
    if mat.shape == (N_prot, N_prot):
        return mat
    if "token_pad_mask" in ctx.feats and "mol_type" in ctx.feats:
        t_pad = ctx.feats["token_pad_mask"]
        t_mol = ctx.feats["mol_type"]
        t_pad_np = (t_pad[0] if t_pad.ndim == 2 else t_pad).detach().cpu().numpy().astype(bool)
        t_mol_np = (t_mol[0] if t_mol.ndim == 2 else t_mol).detach().cpu().numpy()
        prot_mask = t_pad_np & (t_mol_np == 0)
        if mat.shape[0] == len(prot_mask):
            return mat[np.ix_(prot_mask, prot_mask)]
    return mat[:N_prot, :N_prot]


def detect_domains_from_pae_or_coords(
    pae_prot: Optional[np.ndarray],
    ca_coords: Optional[np.ndarray],
    res_ids: np.ndarray,
    plddt_prot: Optional[np.ndarray] = None,
    pae_threshold: float = 8.0,
    min_domain_len: int = 20,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], np.ndarray]:
    """Cluster residues into rigid domains and summarize high-PAE off-diagonal blocks.

    Uses symmetrized PAE when available; falls back to spatial Cα contact clustering
    when PAE is absent. Returns ``(domains, pae_blocks, residue_domain_labels)``.
    """
    N = len(res_ids)
    if N < min_domain_len * 2:
        dom = {
            "domain_id": 1,
            "start_res": int(res_ids[0]) if N > 0 else 1,
            "end_res": int(res_ids[-1]) if N > 0 else 1,
            "length": N,
            "residues": [int(r) for r in res_ids],
            "mean_plddt": round(float(np.mean(plddt_prot)), 3) if plddt_prot is not None and N > 0 else None,
        }
        return [dom], [], np.ones(N, dtype=np.int64)

    if pae_prot is not None:
        sym_pae = 0.5 * (pae_prot + pae_prot.T)
        np.fill_diagonal(sym_pae, 0.0)
        dist_mat = np.clip(sym_pae, 0.0, None)
        cutoff = float(pae_threshold)
    elif ca_coords is not None:
        diff = ca_coords[:, None, :] - ca_coords[None, :, :]
        dist_mat = np.sqrt(np.sum(diff * diff, axis=-1))
        np.fill_diagonal(dist_mat, 0.0)
        cutoff = 28.0
    else:
        return [], [], np.ones(N, dtype=np.int64)

    condensed = squareform(dist_mat, checks=False)
    Z = linkage(condensed, method="average")
    raw_labels = fcluster(Z, t=cutoff, criterion="distance")

    # Keep only substantial domains (>= min_domain_len); absorb tiny fragments into nearest domain
    unique_ids, counts = np.unique(raw_labels, return_counts=True)
    major_ids = [int(uid) for uid, cnt in zip(unique_ids, counts) if cnt >= min_domain_len]
    if len(major_ids) == 0:
        major_ids = [int(unique_ids[int(np.argmax(counts))])]

    # Relabel domains 1..K sorted by median residue index
    major_ids.sort(key=lambda uid: float(np.median(np.where(raw_labels == uid)[0])))
    clean_labels = np.zeros(N, dtype=np.int64)
    major_masks = {new_id: (raw_labels == old_id) for new_id, old_id in enumerate(major_ids, start=1)}
    for new_id, mask in major_masks.items():
        clean_labels[mask] = new_id

    # Assign unassigned fragment residues to the domain with lowest mean distance
    unassigned = np.where(clean_labels == 0)[0]
    for idx in unassigned:
        best_dom = 1
        best_val = float("inf")
        for new_id, mask in major_masks.items():
            val = float(np.mean(dist_mat[idx, mask]))
            if val < best_val:
                best_val = val
                best_dom = new_id
        clean_labels[idx] = best_dom

    domains: list[dict[str, Any]] = []
    for dom_id in range(1, len(major_ids) + 1):
        idx = np.where(clean_labels == dom_id)[0]
        r_list = [int(res_ids[i]) for i in idx]
        domains.append(
            {
                "domain_id": dom_id,
                "start_res": min(r_list),
                "end_res": max(r_list),
                "length": len(r_list),
                "residues": r_list,
                "mean_plddt": (
                    round(float(np.mean(plddt_prot[idx])), 3)
                    if plddt_prot is not None and len(idx) > 0
                    else None
                ),
            }
        )

    # Summarize off-diagonal inter-domain PAE blocks
    pae_blocks: list[dict[str, Any]] = []
    if pae_prot is not None and len(domains) >= 2:
        sym_pae = 0.5 * (pae_prot + pae_prot.T)
        for i in range(len(domains)):
            for j in range(i + 1, len(domains)):
                da, db = domains[i]["domain_id"], domains[j]["domain_id"]
                idx_a = np.where(clean_labels == da)[0]
                idx_b = np.where(clean_labels == db)[0]
                sub = sym_pae[np.ix_(idx_a, idx_b)]
                mean_pae = float(np.mean(sub))
                max_pae = float(np.max(sub))
                pae_blocks.append(
                    {
                        "domain_a": da,
                        "domain_b": db,
                        "domain_a_range": [domains[i]["start_res"], domains[i]["end_res"]],
                        "domain_b_range": [domains[j]["start_res"], domains[j]["end_res"]],
                        "mean_pae": round(mean_pae, 3),
                        "max_pae": round(max_pae, 3),
                    }
                )
        pae_blocks.sort(key=lambda x: x["mean_pae"], reverse=True)

    return domains, pae_blocks, clean_labels


def _mask_to_segments(mask: np.ndarray, res_ids: np.ndarray, min_seg_len: int = 4) -> list[list[int]]:
    """Collapse a boolean residue mask into contiguous ``[start_res, end_res]`` segments."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    segs: list[list[int]] = []
    start = int(res_ids[idx[0]])
    prev = start
    for k in idx[1:]:
        r = int(res_ids[k])
        if r == prev + 1:
            prev = r
        else:
            if (prev - start + 1) >= min_seg_len:
                segs.append([start, prev])
            start = prev = r
    if (prev - start + 1) >= min_seg_len:
        segs.append([start, prev])
    return segs


def detect_geometric_lobes(
    ca_coords: Optional[np.ndarray],
    res_ids: np.ndarray,
    lig_coords: Optional[np.ndarray] = None,
    contact_cutoff: float = 10.0,
    contact_sigma: float = 6.0,
    lambda2_threshold: float = 0.030,
    ncut_threshold: float = 0.12,
    min_lobe_len: int = 25,
) -> dict[str, Any]:
    """Detect bilobal / clamshell subdomain architecture via Fiedler spectral bisection.

    Unlike PAE-only clustering (which merges two tightly-packed lobes into 1 domain when
    Boltz-2 is high-confidence in a closed state), spectral bisection of the Cα contact graph
    identifies geometric lobes and discontinuous multi-segment domains purely from 3D coordinates.
    """
    N = len(res_ids)
    if ca_coords is None or N < min_lobe_len * 2:
        return {"is_bilobal": False, "lambda2": None, "ncut": None, "ligand_spans_lobes": False}

    diff = ca_coords[:, None, :] - ca_coords[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    A = np.where((dist > 0.0) & (dist < contact_cutoff), np.exp(-(dist * dist) / (2.0 * contact_sigma * contact_sigma)), 0.0)
    deg = A.sum(axis=1)
    if float(np.min(deg)) < 1e-8:
        # Ensure graph connectivity along backbone
        for i in range(N - 1):
            A[i, i + 1] = max(A[i, i + 1], 0.1)
            A[i + 1, i] = max(A[i + 1, i], 0.1)
        deg = A.sum(axis=1)

    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    L_sym = np.eye(N, dtype=np.float64) - (A * inv_sqrt_d[:, None] * inv_sqrt_d[None, :])
    evals, evecs = eigh(L_sym, subset_by_index=[0, min(2, N - 1)])
    lambda2 = float(evals[1]) if len(evals) > 1 else 1.0
    fiedler = evecs[:, 1] * inv_sqrt_d if len(evals) > 1 else np.ones(N)

    m1 = fiedler >= 0.0
    m2 = ~m1
    # Canonical ordering: Lobe 1 has smaller median residue index
    if m1.any() and m2.any() and float(np.median(res_ids[m1])) > float(np.median(res_ids[m2])):
        m1, m2 = m2, m1

    n1, n2 = int(m1.sum()), int(m2.sum())
    vol1 = float(deg[m1].sum())
    vol2 = float(deg[m2].sum())
    cut = float(A[np.ix_(m1, m2)].sum())
    ncut = cut * (1.0 / max(vol1, 1e-12) + 1.0 / max(vol2, 1e-12))

    is_bilobal = (
        lambda2 < lambda2_threshold
        and ncut < ncut_threshold
        and n1 >= min_lobe_len
        and n2 >= min_lobe_len
    )

    lin1, lin2 = 0, 0
    ligand_spans_lobes = False
    if lig_coords is not None and len(lig_coords) > 0:
        d_lig = np.sqrt(np.sum((ca_coords[:, None, :] - lig_coords[None, :, :]) ** 2, axis=-1)).min(axis=1)
        lin_mask = d_lig < 8.0
        lin1 = int((lin_mask & m1).sum())
        lin2 = int((lin_mask & m2).sum())
        total_lin = max(lin1 + lin2, 1)
        ligand_spans_lobes = (
            is_bilobal
            and min(lin1, lin2) >= 3
            and (min(lin1, lin2) / total_lin) >= 0.15
        )

    return {
        "is_bilobal": bool(is_bilobal),
        "lambda2": round(lambda2, 4),
        "ncut": round(ncut, 4),
        "ligand_spans_lobes": bool(ligand_spans_lobes),
        "lobe_1": {
            "length": n1,
            "segments": _mask_to_segments(m1, res_ids),
            "residues": [int(r) for r in res_ids[m1]],
            "lining_8A_count": lin1,
        },
        "lobe_2": {
            "length": n2,
            "segments": _mask_to_segments(m2, res_ids),
            "residues": [int(r) for r in res_ids[m2]],
            "lining_8A_count": lin2,
        },
    }


def _extract_flexible_loops(
    plddt_prot: Optional[np.ndarray],
    res_ids: np.ndarray,
    threshold: float = 0.70,
    min_len: int = 3,
) -> list[dict[str, Any]]:
    """Find contiguous low-pLDDT regions indicating local loop flexibility."""
    if plddt_prot is None or len(plddt_prot) == 0:
        return []
    low = plddt_prot < threshold
    regions: list[dict[str, Any]] = []
    N = len(plddt_prot)
    i = 0
    while i < N:
        if not low[i]:
            i += 1
            continue
        j = i
        while j < N and low[j]:
            j += 1
        if (j - i) >= min_len:
            seg = plddt_prot[i:j]
            regions.append(
                {
                    "start_res": int(res_ids[i]),
                    "end_res": int(res_ids[j - 1]),
                    "length": int(j - i),
                    "mean_plddt": round(float(np.mean(seg)), 3),
                    "min_plddt": round(float(np.min(seg)), 3),
                }
            )
        i = j
    regions.sort(key=lambda x: x["mean_plddt"])
    return regions


def analyze_static_anatomy(
    ctx: ProteinContext,
    target_id: str = "target",
    confidence: Optional[dict[str, Any]] = None,
    affinity: Optional[dict[str, float]] = None,
    custom_pocket_residues: Optional[Sequence[int]] = None,
    n_anm_modes: int = 5,
    anm_cutoff: float = 15.0,
    pae_domain_threshold: float = 8.0,
    enrich_ctx: bool = True,
) -> tuple[StaticAnatomyReport, ANMAnalysisResult]:
    """Run complete inference-time static + dynamic anatomy analysis on a target.

    Strictly uses inference-time observables (default Boltz-2 prediction, confidence,
    affinity, DSSP, ANM, pocket geometry). Never touches experimental ground truth.
    """
    N_prot = ctx.num_protein_residues
    res_ids = (
        ctx.prot_res_id.detach().cpu().numpy().astype(np.int64)
        if ctx.prot_res_id is not None
        else np.arange(1, N_prot + 1, dtype=np.int64)
    )
    ss_codes = ctx.ss_codes if len(ctx.ss_codes) == N_prot else ["C"] * N_prot
    n_h = sum(c == "H" for c in ss_codes)
    n_e = sum(c == "E" for c in ss_codes)
    n_c = N_prot - n_h - n_e
    ss_summary = {
        "H": n_h,
        "E": n_e,
        "C": n_c,
        "structured_fraction": round((n_h + n_e) / max(N_prot, 1), 4),
    }
    ss_segments = _extract_ss_segments(ss_codes, res_ids)

    # Extract Boltz-2 intrinsic confidence signals
    conf = confidence or {}
    plddt_prot = _to_prot_1d(conf.get("plddt"), ctx)
    pae_prot = _to_prot_2d(conf.get("pae"), ctx)
    pde_prot = _to_prot_2d(conf.get("pde"), ctx)

    conf_baseline: dict[str, Any] = {}
    for key in ("confidence_score", "complex_plddt", "ptm", "iptm", "ligand_iptm", "protein_iptm", "complex_pde"):
        if key in conf and conf[key] is not None:
            val = conf[key]
            if isinstance(val, Tensor):
                conf_baseline[key] = round(float(val.detach().cpu().float().mean().item()), 4)
            elif isinstance(val, np.ndarray):
                conf_baseline[key] = round(float(np.mean(val)), 4)
            else:
                conf_baseline[key] = round(float(val), 4)
    if plddt_prot is not None and len(plddt_prot) > 0:
        conf_baseline["mean_protein_plddt"] = round(float(np.mean(plddt_prot)), 4)
    if pae_prot is not None and pae_prot.size > 0:
        conf_baseline["mean_pae"] = round(float(np.mean(pae_prot)), 3)
    if pde_prot is not None and pde_prot.size > 0:
        conf_baseline["mean_pde"] = round(float(np.mean(pde_prot)), 3)

    flexible_loops = _extract_flexible_loops(plddt_prot, res_ids)

    # Cα coordinates from default reference structure
    ca_coords: Optional[np.ndarray] = None
    if ctx.ref_coords is not None and N_prot > 0:
        ca_idx_np = ctx.ca_idx.detach().cpu().numpy()
        ca_coords = ctx.ref_coords.detach().cpu().numpy()[ca_idx_np].astype(np.float64)

    # Domain partitioning & high-PAE blocks
    domains, pae_blocks, dom_labels = detect_domains_from_pae_or_coords(
        pae_prot=pae_prot,
        ca_coords=ca_coords,
        res_ids=res_ids,
        plddt_prot=plddt_prot,
        pae_threshold=pae_domain_threshold,
    )

    # Geometric spectral lobe detection (catches high-confidence closed bilobal clamshells)
    lig_coords_np: Optional[np.ndarray] = None
    if ctx.ref_coords is not None and ctx.lig_idx.numel() > 0:
        lig_idx_np = ctx.lig_idx.detach().cpu().numpy()
        lig_coords_np = ctx.ref_coords.detach().cpu().numpy()[lig_idx_np].astype(np.float64)
    geo_lobes = detect_geometric_lobes(
        ca_coords=ca_coords,
        res_ids=res_ids,
        lig_coords=lig_coords_np,
    )

    # ANM elastic network modes
    if ca_coords is not None:
        anm_res = compute_anm_modes(
            ca_coords=ca_coords,
            res_ids=res_ids,
            n_modes=n_anm_modes,
            cutoff=anm_cutoff,
        )
    else:
        anm_res = ANMAnalysisResult(
            num_residues=N_prot,
            cutoff=anm_cutoff,
            eigenvalues=np.zeros(0, dtype=np.float32),
            modes=np.zeros((0, N_prot, 3), dtype=np.float32),
            mode_summaries=[],
            overall_mobility_top_segments=[],
            dominant_motion_class="local_loop",
        )

    # Pocket multi-shell environment & ray-casting
    pocket_profile = analyze_pocket_environment(
        ctx=ctx,
        custom_pocket_residues=custom_pocket_residues,
    )

    # Classify whether ligand sits within a single domain or at an inter-domain interface
    lig_location = "none"
    if ctx.lig_idx.numel() > 0:
        inner_res = pocket_profile.shells.get("0-5A", {}).get("residues", [])
        if not inner_res:
            inner_res = pocket_profile.shells.get("5-10A", {}).get("residues", [])
        if inner_res and len(dom_labels) == N_prot:
            res_to_dom = {int(r): int(d) for r, d in zip(res_ids, dom_labels)}
            touched_doms = {res_to_dom[r] for r in inner_res if r in res_to_dom}
            lig_location = "inter_domain_interface" if len(touched_doms) >= 2 else "intra_domain"
        else:
            lig_location = "intra_domain"
        if lig_location == "intra_domain" and geo_lobes.get("ligand_spans_lobes", False):
            lig_location = "inter_lobe_cleft"

    # Optionally populate ProteinContext.pae_blocks, anm_modes, geometric_lobes, and apo lining_idx
    if enrich_ctx:
        ctx.pae_blocks = pae_blocks
        if anm_res.modes.size > 0:
            ctx.anm_modes = torch.from_numpy(anm_res.modes).to(device=ctx.device, dtype=torch.float32)
        ctx.geometric_lobes = geo_lobes
        if (ctx.lining_idx is None or ctx.lining_idx.numel() == 0) and pocket_profile.has_pocket_center:
            inner_res = pocket_profile.shells.get("0-5A", {}).get("residues", [])
            if inner_res:
                apo_lin_cb = ctx.residue_cb_indices(inner_res)
                if apo_lin_cb.numel() >= 2:
                    ctx.lining_idx = apo_lin_cb.to(ctx.device)

    # Compact geometric lobes summary for report (omit full residue lists; kept on ctx.geometric_lobes)
    compact_lobes = {
        k: (
            {sk: sv for sk, sv in v.items() if sk != "residues"}
            if isinstance(v, dict)
            else v
        )
        for k, v in geo_lobes.items()
    }

    # Compact domain dicts for JSON report (omit huge residue arrays when domains > 100 aa, keep range)
    compact_domains = [
        {
            "domain_id": d["domain_id"],
            "start_res": d["start_res"],
            "end_res": d["end_res"],
            "length": d["length"],
            "mean_plddt": d["mean_plddt"],
        }
        for d in domains
    ]

    report = StaticAnatomyReport(
        target_id=target_id,
        num_protein_residues=N_prot,
        num_ligand_atoms=int(ctx.lig_idx.numel()),
        ss_summary=ss_summary,
        ss_segments=ss_segments,
        domains=compact_domains,
        pae_blocks=pae_blocks,
        ligand_domain_location=lig_location,
        confidence_baseline=conf_baseline,
        flexible_loop_regions=flexible_loops,
        affinity_baseline=affinity,
        anm=anm_res.to_dict(),
        pocket=pocket_profile.to_dict(),
        geometric_lobes=compact_lobes,
    )
    return report, anm_res
