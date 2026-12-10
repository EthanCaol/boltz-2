"""Ensemble diagnostics: RMSF hotspots, distance-matrix PCA, target achievement, and pocket evolution."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import Tensor

from engine.config import SamplingResult
from engine.context import ProteinContext
from engine.filtering import FilterConfig, evaluate_physical_filters
from perception.anm import ANMAnalysisResult
from perception.pocket import ray_cast_pocket
from perception.report import EnsembleDiagnosticReport


def _kabsch_align_to_ref(mobile: np.ndarray, ref: np.ndarray, align_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Rigidly align ``mobile [N, 3]`` onto ``ref [N, 3]`` using optional boolean ``align_mask``."""
    m = np.ones(len(ref), dtype=bool) if align_mask is None or not np.any(align_mask) else align_mask
    P = mobile[m].astype(np.float64)
    Q = ref[m].astype(np.float64)
    cP = P.mean(axis=0, keepdims=True)
    cQ = Q.mean(axis=0, keepdims=True)
    U, _, Vt = np.linalg.svd((P - cP).T @ (Q - cQ))
    d = np.linalg.det(U @ Vt)
    R = U @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ Vt
    return (mobile.astype(np.float64) - cP) @ R + cQ


def _extract_rmsf_hotspots(
    rmsf: np.ndarray,
    res_ids: np.ndarray,
    ss_codes: Sequence[str],
    res_dist_to_lig: Optional[np.ndarray] = None,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Group contiguous high-RMSF residues into diagnostic hotspot intervals."""
    N = len(rmsf)
    if N == 0:
        return []
    thresh = float(np.mean(rmsf) + 0.5 * np.std(rmsf))
    above = rmsf >= max(thresh, 0.25)
    hotspots: list[dict[str, Any]] = []
    i = 0
    while i < N:
        if not above[i]:
            i += 1
            continue
        j = i
        while j < N and above[j]:
            j += 1
        seg_rmsf = rmsf[i:j]
        ss_counts = {"H": 0, "E": 0, "C": 0}
        for k in range(i, j):
            code = ss_codes[k] if k < len(ss_codes) else "C"
            ss_counts[code if code in ss_counts else "C"] += 1
        min_d_lig: Optional[float] = None
        if res_dist_to_lig is not None:
            min_d_lig = round(float(np.min(res_dist_to_lig[i:j])), 2)
        hotspots.append(
            {
                "start_res": int(res_ids[i]),
                "end_res": int(res_ids[j - 1]),
                "length": int(j - i),
                "mean_rmsf": round(float(np.mean(seg_rmsf)), 3),
                "peak_rmsf": round(float(np.max(seg_rmsf)), 3),
                "peak_res": int(res_ids[i + int(np.argmax(seg_rmsf))]),
                "ss_counts": ss_counts,
                "min_dist_to_ligand": min_d_lig,
            }
        )
        i = j

    hotspots.sort(key=lambda h: h["mean_rmsf"], reverse=True)
    return hotspots[:top_k]


def _compute_distance_pca(
    ca_ensemble: np.ndarray,
    betas: np.ndarray,
    ref_ca: Optional[np.ndarray] = None,
    n_components: int = 3,
    max_ca_for_distmat: int = 400,
) -> tuple[dict[str, Any], np.ndarray]:
    """Compute distance-matrix PCA summary and per-beta progression."""
    N_samp, N_res, _ = ca_ensemble.shape
    if N_samp < 2 or N_res < 4:
        return {"explained_variance_pct": [], "by_beta": {}, "pc1_beta_spearman": None}, np.zeros((N_samp, 0))

    # Subsample evenly along sequence only if protein is huge (> max_ca_for_distmat) to keep RAM bounded
    stride = max(1, N_res // max_ca_for_distmat)
    sub_idx = np.arange(0, N_res, stride)
    r, c = np.triu_indices(len(sub_idx), k=1)

    feats = []
    for i in range(N_samp):
        xyz = ca_ensemble[i, sub_idx] * 0.1  # Angstrom -> nm
        diff = xyz[:, None, :] - xyz[None, :, :]
        dmat = np.sqrt(np.sum(diff * diff, axis=-1))
        feats.append(dmat[r, c])
    X = np.stack(feats, axis=0).astype(np.float64)  # [N_samp, F]
    mean_x = X.mean(axis=0, keepdims=True)
    Z = X - mean_x

    k = min(n_components, N_samp - 1, Z.shape[1])
    if k < 1:
        return {"explained_variance_pct": [], "by_beta": {}, "pc1_beta_spearman": None}, np.zeros((N_samp, 0))

    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    scores = U[:, :k] * S[:k][None, :]  # [N_samp, k]
    total_var = float(np.sum(S**2))
    var_pct = [round(float((S[i] ** 2) / max(total_var, 1e-12) * 100.0), 2) for i in range(k)]

    # Orient PC1 so higher beta corresponds to positive PC1 when possible
    unique_betas = sorted({float(b) for b in betas if np.isfinite(b)})
    by_beta: dict[str, dict[str, float]] = {}
    if len(unique_betas) >= 2:
        pc1_means = [float(scores[np.isclose(betas, b), 0].mean()) for b in unique_betas]
        if pc1_means[-1] < pc1_means[0]:
            scores[:, 0] *= -1.0

    for b in unique_betas:
        mask = np.isclose(betas, b)
        entry: dict[str, float] = {"pc1_mean": round(float(scores[mask, 0].mean()), 3)}
        if k >= 2:
            entry["pc2_mean"] = round(float(scores[mask, 1].mean()), 3)
        by_beta[f"{b:g}"] = entry

    spearman_val: Optional[float] = None
    if len(unique_betas) >= 3:
        b_means = [float(scores[np.isclose(betas, b), 0].mean()) for b in unique_betas]
        rho, _ = spearmanr(unique_betas, b_means)
        if np.isfinite(rho):
            spearman_val = round(float(rho), 4)

    ref_proj: Optional[list[float]] = None
    if ref_ca is not None:
        r_xyz = ref_ca[sub_idx] * 0.1
        diff = r_xyz[:, None, :] - r_xyz[None, :, :]
        r_feat = np.sqrt(np.sum(diff * diff, axis=-1))[r, c]
        r_z = (r_feat - mean_x[0]) @ Vt[:k].T
        if len(unique_betas) >= 2 and float(scores[np.isclose(betas, unique_betas[-1]), 0].mean()) < 0:
            pass  # orientation already aligned above
        ref_proj = [round(float(x), 3) for x in r_z]

    return {
        "explained_variance_pct": var_pct,
        "by_beta": by_beta,
        "pc1_beta_spearman": spearman_val,
        "ref_projection": ref_proj,
    }, scores


def diagnose_ensemble(
    ctx: ProteinContext,
    results_by_beta: dict[float, SamplingResult] | SamplingResult,
    target_id: str = "target",
    primary_cv_name: Optional[str] = None,
    ref_plddt: Optional[Tensor | np.ndarray] = None,
    anm_result: Optional[ANMAnalysisResult] = None,
    filter_config: Optional[FilterConfig] = None,
) -> EnsembleDiagnosticReport:
    """Produce a comprehensive, zero-leakage diagnostic report from one sampling round.

    Accepts either a single ``SamplingResult`` or a ``dict[beta, SamplingResult]``
    from ``Boltz2GuidedRunner.sweep_betas``.
    """
    if isinstance(results_by_beta, SamplingResult):
        beta_val = float(results_by_beta.metadata.get("beta", 0.0))
        grouped: dict[float, SamplingResult] = {beta_val: results_by_beta}
    else:
        grouped = {float(k): v for k, v in sorted(results_by_beta.items(), key=lambda kv: float(kv[0]))}

    N_prot = ctx.num_protein_residues
    ca_idx_np = ctx.ca_idx.detach().cpu().numpy()
    cb_idx_np = ctx.cb_idx.detach().cpu().numpy()
    lig_idx_np = ctx.lig_idx.detach().cpu().numpy()
    res_ids = (
        ctx.prot_res_id.detach().cpu().numpy().astype(np.int64)
        if ctx.prot_res_id is not None
        else np.arange(1, N_prot + 1, dtype=np.int64)
    )
    ss_codes = ctx.ss_codes if len(ctx.ss_codes) == N_prot else ["C"] * N_prot
    ss_res_mask = ctx.ss_res_mask.detach().cpu().numpy().astype(bool)

    all_coords_list: list[np.ndarray] = []
    all_betas_list: list[float] = []
    all_plddt_list: list[np.ndarray] = []
    all_per_sample_filters: list[dict[str, Any]] = []
    min_ess_vals: list[float] = []
    total_resamples = 0
    target_achievement: dict[str, Any] = {}
    conf_evolution: dict[str, Any] = {}
    per_beta_health: dict[str, dict[str, float]] = {}

    for beta_f, res in grouped.items():
        coords_np = res.coords.detach().cpu().numpy().astype(np.float32)  # [P, M, 3]
        P = coords_np.shape[0]
        all_coords_list.append(coords_np)
        all_betas_list.extend([beta_f] * P)

        # Ensure filter report exists
        f_rep = res.filter_report
        if not f_rep or "per_sample" not in f_rep:
            f_rep = evaluate_physical_filters(
                coords=res.coords,
                ctx=ctx,
                plddt=res.confidence.get("plddt") if res.confidence else None,
                ref_plddt=ref_plddt,
                config=filter_config,
            )
        per_s = f_rep.get("per_sample", [])
        all_per_sample_filters.extend(per_s)
        if per_s:
            n_b = len(per_s)
            per_beta_health[f"{beta_f:g}"] = {
                "pass_rate": round(sum(1 for x in per_s if x.get("passed", False)) / n_b, 3),
                "clash_rate": round(sum(1 for x in per_s if x.get("num_clashes", 0) > 0) / n_b, 3),
            }

        # SMC traces
        if "ess_trace" in res.traces and len(res.traces["ess_trace"]) > 0:
            min_ess_vals.append(float(np.min(res.traces["ess_trace"])))
        if "resample_steps" in res.traces:
            total_resamples += int(len(res.traces["resample_steps"]))

        # Target achievement for primary CV
        cv_name = primary_cv_name
        if cv_name is None and res.cv_values:
            cv_name = next(iter(res.cv_values.keys()))
        if cv_name is not None and cv_name in res.cv_values:
            vals = np.asarray(res.cv_values[cv_name], dtype=np.float64)
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals))
            ratio = mean_v / beta_f if abs(beta_f) > 1e-6 else (1.0 if abs(mean_v) < 1.5 else 0.0)
            target_achievement[f"{beta_f:g}"] = {
                "cv_name": cv_name,
                "target_beta": beta_f,
                "mean": round(mean_v, 3),
                "std": round(std_v, 3),
                "achievement_ratio": round(float(ratio), 3),
            }

        # Confidence evolution per beta
        if res.confidence:
            c_entry: dict[str, float] = {}
            for key in ("complex_plddt", "iptm", "ligand_iptm", "ptm", "confidence_score"):
                if key in res.confidence and res.confidence[key] is not None:
                    v = res.confidence[key]
                    c_entry[key] = round(
                        float(v.detach().cpu().float().mean().item() if isinstance(v, Tensor) else np.mean(v)),
                        4,
                    )
            if c_entry:
                conf_evolution[f"{beta_f:g}"] = c_entry
            if "plddt" in res.confidence and res.confidence["plddt"] is not None:
                p_arr = res.confidence["plddt"]
                all_plddt_list.append(
                    p_arr.detach().cpu().numpy() if isinstance(p_arr, Tensor) else np.asarray(p_arr)
                )

    all_coords = np.concatenate(all_coords_list, axis=0)  # [N_tot, M, 3]
    all_betas = np.asarray(all_betas_list, dtype=np.float64)
    N_tot = all_coords.shape[0]
    ca_ens = all_coords[:, ca_idx_np, :]  # [N_tot, N_prot, 3]

    # Identify geometrically sane (non-exploded) particles so 1-2 numeric outliers (>300 A radius
    # or >25 A catastrophic bond jump) cannot hijack RMSF, PCA, ANM overlap, or pocket evolution,
    # while physical_health still reports exact metrics over ALL particles.
    sane_mask = np.ones(N_tot, dtype=bool)
    for i in range(N_tot):
        c_i = ca_ens[i]
        if not np.all(np.isfinite(c_i)):
            sane_mask[i] = False
            continue
        rad = float(np.max(np.linalg.norm(c_i - c_i.mean(axis=0, keepdims=True), axis=-1))) if N_prot > 0 else 0.0
        if rad > 300.0:
            sane_mask[i] = False
            continue
        if N_prot >= 2:
            adj_max = float(np.max(np.linalg.norm(c_i[1:] - c_i[:-1], axis=-1)))
            if adj_max > 25.0:
                sane_mask[i] = False
    n_excluded_outliers = int(np.sum(~sane_mask))
    use_sane_subset = n_excluded_outliers > 0 and int(np.sum(sane_mask)) >= 2
    ca_diag = ca_ens[sane_mask] if use_sane_subset else ca_ens
    betas_diag = all_betas[sane_mask] if use_sane_subset else all_betas
    N_diag = ca_diag.shape[0]

    # Reference Cα coordinates (default Boltz-2 prediction or ensemble centroid)
    ref_all = ctx.ref_coords.detach().cpu().numpy().astype(np.float64) if ctx.ref_coords is not None else all_coords[0].astype(np.float64)
    ref_ca = ref_all[ca_idx_np]

    # Align ensemble onto reference Cα (on structured SS atoms when available)
    align_mask = ss_res_mask if np.sum(ss_res_mask) >= 6 else np.ones(N_prot, dtype=bool)
    aligned_ca = np.stack([_kabsch_align_to_ref(ca_diag[i], ref_ca, align_mask) for i in range(N_diag)], axis=0)

    # Per-residue RMSF relative to reference structure
    disp_from_ref = aligned_ca - ref_ca[None, :, :]  # [N_diag, N_prot, 3]
    rmsf_per_res = np.sqrt(np.mean(np.sum(disp_from_ref**2, axis=-1), axis=0))  # [N_prot]
    rmsf_global_mean = round(float(np.mean(rmsf_per_res)), 3) if N_prot > 0 else 0.0

    # Distance of each residue's CA to ligand (for pocket vs non-pocket attribution)
    res_dist_to_lig: Optional[np.ndarray] = None
    rmsf_pocket_fraction: Optional[float] = None
    if len(lig_idx_np) > 0 and N_prot > 0:
        lig_ref_xyz = ref_all[lig_idx_np]
        d_ca_lig = np.linalg.norm(ref_ca[:, None, :] - lig_ref_xyz[None, :, :], axis=-1)
        res_dist_to_lig = d_ca_lig.min(axis=-1)
        pocket_res_mask = res_dist_to_lig <= 10.0
        if np.any(pocket_res_mask) and np.sum(rmsf_per_res) > 1e-8:
            rmsf_pocket_fraction = round(
                float(np.sum(rmsf_per_res[pocket_res_mask]) / np.sum(rmsf_per_res)),
                4,
            )

    rmsf_hotspots = _extract_rmsf_hotspots(rmsf_per_res, res_ids, ss_codes, res_dist_to_lig)

    # Distance-matrix PCA summary
    pca_summary, pca_scores = _compute_distance_pca(ca_diag, betas_diag, ref_ca=ref_ca)

    # Overlap between ensemble primary Cartesian displacement vector and ANM modes
    anm_overlap: dict[str, Any] = {}
    if anm_result is not None and anm_result.modes.size > 0 and N_diag >= 2:
        # Compute dominant Cartesian motion vector across aligned ensemble via SVD
        flat_disp = (aligned_ca - aligned_ca.mean(axis=0, keepdims=True)).reshape(N_diag, -1)
        _, _, vt_cart = np.linalg.svd(flat_disp, full_matrices=False)
        dom_vec = vt_cart[0]  # [3*N_prot]
        dom_norm = np.linalg.norm(dom_vec) + 1e-12
        overlaps: list[float] = []
        for m_i in range(anm_result.modes.shape[0]):
            m_vec = anm_result.modes[m_i].reshape(-1).astype(np.float64)
            cos_sim = abs(float(np.dot(dom_vec, m_vec) / (dom_norm * (np.linalg.norm(m_vec) + 1e-12))))
            overlaps.append(round(cos_sim, 4))
        best_idx = int(np.argmax(overlaps))
        anm_overlap = {
            "mode_cosine_overlaps": overlaps,
            "max_cosine_overlap": overlaps[best_idx],
            "best_mode_index": best_idx + 1,
        }

    # Physical health aggregates
    n_f = max(len(all_per_sample_filters), 1)
    pass_rate = sum(1 for x in all_per_sample_filters if x.get("passed", False)) / n_f
    clash_rate = sum(1 for x in all_per_sample_filters if x.get("num_clashes", 0) > 0) / n_f
    break_rate = sum(1 for x in all_per_sample_filters if x.get("ca_breaks", 0) > 0 or x.get("cn_violations", 0) > 0) / n_f
    plddt_drop_rate = sum(1 for x in all_per_sample_filters if not x.get("plddt_ok", True)) / n_f
    physical_health = {
        "pass_rate": round(float(pass_rate), 4),
        "clash_rate": round(float(clash_rate), 4),
        "break_rate": round(float(break_rate), 4),
        "plddt_drop_rate": round(float(plddt_drop_rate), 4),
        "total_clashes": int(sum(x.get("num_clashes", 0) for x in all_per_sample_filters)),
        "exploded_outliers_excluded": n_excluded_outliers if use_sane_subset else 0,
        "by_beta": per_beta_health,
    }

    smc_health = {
        "min_ess": round(float(min(min_ess_vals)), 3) if min_ess_vals else None,
        "total_resamples": total_resamples,
    }

    # Pocket local evolution (if lining_idx or lig_idx is present)
    pocket_evolution: dict[str, Any] = {}
    if ctx.lining_idx is not None and ctx.lining_idx.numel() >= 2:
        l_idx = ctx.lining_idx.detach().cpu().numpy()
        ref_l = ref_all[l_idx]
        ref_center = ref_all[lig_idx_np].mean(axis=0) if len(lig_idx_np) > 0 else ref_l.mean(axis=0)
        ref_rg = float(np.sqrt(np.mean(np.sum((ref_l - ref_center[None, :]) ** 2, axis=-1))))

        rg_by_beta: dict[str, float] = {}
        lig_disp_by_beta: dict[str, float] = {}
        openness_by_beta: dict[str, float] = {}
        prot_mask_np = ctx.protein_atom_mask.detach().cpu().numpy().astype(bool)
        prot_atom_res_ids_np = ctx.atom_res_id.detach().cpu().numpy()[prot_mask_np]
        sample_offset = 0
        for beta_f, res in grouped.items():
            c_np = res.coords.detach().cpu().numpy()
            P_b = c_np.shape[0]
            b_sane = sane_mask[sample_offset : sample_offset + P_b]
            sample_offset += P_b
            valid_indices = [i for i in range(P_b) if (not use_sane_subset or b_sane[i])]
            if not valid_indices:
                valid_indices = list(range(P_b))
            rgs = []
            lig_disps = []
            openness_vals = []
            for p_i in valid_indices:
                l_xyz = c_np[p_i, l_idx]
                ctr = c_np[p_i, lig_idx_np].mean(axis=0) if len(lig_idx_np) > 0 else l_xyz.mean(axis=0)
                rgs.append(float(np.sqrt(np.mean(np.sum((l_xyz - ctr[None, :]) ** 2, axis=-1)))))
                if np.any(prot_mask_np):
                    rc = ray_cast_pocket(ctr, c_np[p_i, prot_mask_np], prot_atom_res_ids_np, n_rays=64)
                    openness_vals.append(float(rc["openness_score"]))
                if len(lig_idx_np) > 0:
                    # Align protein on SS atoms, measure ligand COM displacement
                    al_all = _kabsch_align_to_ref(c_np[p_i], ref_all, ctx.ss_atom_mask.detach().cpu().numpy().astype(bool))
                    lig_disps.append(float(np.linalg.norm(al_all[lig_idx_np].mean(axis=0) - ref_all[lig_idx_np].mean(axis=0))))
            rg_by_beta[f"{beta_f:g}"] = round(float(np.mean(rgs)), 3)
            if lig_disps:
                lig_disp_by_beta[f"{beta_f:g}"] = round(float(np.mean(lig_disps)), 3)
            if openness_vals:
                openness_by_beta[f"{beta_f:g}"] = round(float(np.mean(openness_vals)), 3)

        pocket_evolution["ref_lining_rg"] = round(ref_rg, 3)
        pocket_evolution["lining_rg_by_beta"] = rg_by_beta
        if lig_disp_by_beta:
            pocket_evolution["ligand_com_disp_by_beta"] = lig_disp_by_beta
        if openness_by_beta:
            pocket_evolution["openness_by_beta"] = openness_by_beta

    # Rule-triggering diagnostic flags (consumed by knowledge/playbook.py)
    flags: list[str] = []
    if pass_rate < 0.70:
        flags.append("low_physical_pass_rate")
    if clash_rate > 0.25:
        flags.append("high_clash_rate")
    if plddt_drop_rate > 0.25:
        flags.append("plddt_collapse")
    if target_achievement:
        nonzero_ratios = [
            v["achievement_ratio"]
            for v in target_achievement.values()
            if abs(v["target_beta"]) >= 1.0
        ]
        if nonzero_ratios and float(np.mean(nonzero_ratios)) < 0.65:
            flags.append("under_achieved_beta")
    if rmsf_pocket_fraction is not None and rmsf_pocket_fraction < 0.12 and rmsf_global_mean > 1.0:
        flags.append("off_pocket_rmsf_dilution")
    if pca_summary.get("pc1_beta_spearman") is not None and pca_summary["pc1_beta_spearman"] < 0.5:
        flags.append("non_monotonic_pca_progression")
    if smc_health["min_ess"] is not None and smc_health["min_ess"] < 1.25:
        flags.append("smc_particle_degeneracy")

    return EnsembleDiagnosticReport(
        target_id=target_id,
        num_samples=N_tot,
        rmsf_hotspots=rmsf_hotspots,
        rmsf_global_mean=rmsf_global_mean,
        rmsf_pocket_fraction=rmsf_pocket_fraction,
        pca_summary=pca_summary,
        target_achievement=target_achievement,
        physical_health=physical_health,
        smc_health=smc_health,
        pocket_evolution=pocket_evolution,
        confidence_evolution=conf_evolution,
        anm_overlap=anm_overlap,
        diagnostic_flags=flags,
    )
