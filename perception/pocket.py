"""Pocket multi-shell profiling, Fibonacci ray-casting, critical CB-CB pairs, and SASA."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch
from scipy.spatial import cKDTree

from engine.context import ProteinContext


def _fibonacci_sphere(n_points: int) -> np.ndarray:
    """Generate ``n_points`` nearly uniform unit vectors on S^2."""
    idx = np.arange(n_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / float(n_points))
    theta = math.pi * (1.0 + 5.0**0.5) * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=-1)  # [K, 3]


def compute_shrake_rupley_sasa(
    all_heavy_coords: np.ndarray,
    target_indices: np.ndarray,
    atom_radius: float = 1.75,
    probe_radius: float = 1.4,
    n_sphere_points: int = 92,
) -> float:
    """Pure-NumPy Shrake-Rupley solvent accessible surface area (Å²) for ``target_indices``."""
    if len(target_indices) == 0 or len(all_heavy_coords) == 0:
        return 0.0
    coords = np.asarray(all_heavy_coords, dtype=np.float64)
    r_eff = float(atom_radius + probe_radius)
    unit_pts = _fibonacci_sphere(n_sphere_points)  # [P, 3]
    point_area = 4.0 * math.pi * (r_eff**2) / float(n_sphere_points)

    # Pre-filter neighbor cutoff = 2 * r_eff
    nbr_cut_sq = (2.0 * r_eff) ** 2
    r_eff_sq = r_eff * r_eff
    total_sasa = 0.0

    for idx in target_indices:
        center = coords[idx]
        diff_all = coords - center[None, :]
        d2 = np.sum(diff_all * diff_all, axis=-1)
        nbrs = coords[(d2 > 1e-8) & (d2 < nbr_cut_sq)]
        if len(nbrs) == 0:
            total_sasa += 4.0 * math.pi * (r_eff**2)
            continue
        test_pts = center[None, :] + r_eff * unit_pts  # [P, 3]
        # Squared distance from each test point to each neighbor: [P, N_nbr]
        p_diff = test_pts[:, None, :] - nbrs[None, :, :]
        p_d2 = np.sum(p_diff * p_diff, axis=-1)
        exposed = np.all(p_d2 >= r_eff_sq, axis=-1)
        total_sasa += float(np.sum(exposed)) * point_area

    return float(total_sasa)


def ray_cast_pocket(
    origin: np.ndarray,
    protein_coords: np.ndarray,
    protein_res_ids: np.ndarray,
    n_rays: int = 256,
    max_ray_distance: float = 15.0,
    atom_radius: float = 1.7,
) -> dict[str, Any]:
    """Cast Fibonacci-sphere rays from ``origin`` to measure pocket burial and openness.

    Solves exact ray-sphere intersection against every protein heavy atom sphere.
    """
    dirs = _fibonacci_sphere(n_rays)  # [R, 3]
    rel = protein_coords.astype(np.float64) - origin.astype(np.float64)[None, :]  # [A, 3]
    # Pre-filter atoms within max_ray_distance + atom_radius
    r_lim = max_ray_distance + atom_radius
    atom_d2 = np.sum(rel * rel, axis=-1)
    near_mask = atom_d2 <= (r_lim * r_lim)
    if not np.any(near_mask):
        return {
            "n_rays": n_rays,
            "burial_fraction": 0.0,
            "openness_score": 1.0,
            "hit_distance_mean": max_ray_distance,
            "hit_distance_median": max_ray_distance,
            "hit_distance_p25": max_ray_distance,
            "hit_distance_p75": max_ray_distance,
            "ray_hit_residues": [],
        }

    rel_near = rel[near_mask]  # [A', 3]
    res_near = protein_res_ids[near_mask]  # [A']
    c_term = np.sum(rel_near * rel_near, axis=-1) - (atom_radius * atom_radius)  # [A']

    # For ray p(t) = t * d (t >= 0), ||t*d - rel||^2 = r^2 => t^2 - 2*(d·rel)*t + c = 0
    proj = dirs @ rel_near.T  # [R, A']
    disc = proj * proj - c_term[None, :]  # [R, A']
    valid_hit = (disc >= 0.0) & (proj > 0.0)

    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
    t_hit = np.where(valid_hit, np.maximum(proj - sqrt_disc, 0.0), np.inf)
    t_hit = np.where(t_hit <= max_ray_distance, t_hit, np.inf)

    best_atom = np.argmin(t_hit, axis=-1)  # [R]
    best_dist = t_hit[np.arange(n_rays), best_atom]  # [R]
    hit_mask = np.isfinite(best_dist)

    burial_fraction = float(np.mean(hit_mask))
    openness_score = 1.0 - burial_fraction
    hit_dists = best_dist[hit_mask]
    hit_residues = sorted({int(res_near[a]) for a in best_atom[hit_mask]}) if np.any(hit_mask) else []

    if len(hit_dists) > 0:
        d_mean = float(np.mean(hit_dists))
        d_med = float(np.median(hit_dists))
        d_p25 = float(np.percentile(hit_dists, 25))
        d_p75 = float(np.percentile(hit_dists, 75))
    else:
        d_mean = d_med = d_p25 = d_p75 = float(max_ray_distance)

    return {
        "n_rays": n_rays,
        "burial_fraction": round(burial_fraction, 4),
        "openness_score": round(openness_score, 4),
        "hit_distance_mean": round(d_mean, 3),
        "hit_distance_median": round(d_med, 3),
        "hit_distance_p25": round(d_p25, 3),
        "hit_distance_p75": round(d_p75, 3),
        "ray_hit_residues": hit_residues,
    }


@dataclass
class PocketProfile:
    """Multi-shell pocket environment, ray-casting geometry, SASA, and critical CB-CB pairs."""

    has_pocket_center: bool
    center_source: str  # "ligand" | "custom_residues" | "apo_cavity_grid" | "none"
    shells: dict[str, dict[str, Any]] = field(default_factory=dict)
    ray_cast: dict[str, Any] = field(default_factory=dict)
    lining_rg: Optional[float] = None
    lining_sasa: Optional[float] = None
    pocket_state_hint: str = "unknown"  # "closed_buried" | "partially_open" | "open_exposed"
    critical_cb_pairs: list[dict[str, Any]] = field(default_factory=list)
    apo_cavities: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_apo_cavities(
    protein_coords: np.ndarray,
    protein_res_ids: np.ndarray,
    grid_spacing: float = 2.0,
    min_atom_dist: float = 2.8,
    max_atom_dist: float = 5.5,
    min_neighbors_8A: int = 8,
    min_burial: float = 0.55,
    cluster_cutoff: float = 3.6,
    max_cavities: int = 3,
) -> list[dict[str, Any]]:
    """Pure-NumPy/SciPy geometric cavity & concave-cleft detector for ligand-free Apo proteins.

    Places a 3D probe grid across the protein bounding box, filters for clash-free surface/interior
    voids surrounded by protein atoms, scores each probe by 32-ray Fibonacci burial, and clusters
    buried probe voxels into ranked putative binding pockets.
    """
    coords = np.asarray(protein_coords, dtype=np.float64)
    if len(coords) < 20:
        return []

    tree = cKDTree(coords)
    lo = coords.min(axis=0) - 2.0
    hi = coords.max(axis=0) + 2.0
    xs = np.arange(lo[0], hi[0] + grid_spacing, grid_spacing)
    ys = np.arange(lo[1], hi[1] + grid_spacing, grid_spacing)
    zs = np.arange(lo[2], hi[2] + grid_spacing, grid_spacing)
    if len(xs) * len(ys) * len(zs) > 250_000:
        # Adapt grid spacing slightly for giant proteins (>1000 aa)
        grid_spacing = 2.5
        xs = np.arange(lo[0], hi[0] + grid_spacing, grid_spacing)
        ys = np.arange(lo[1], hi[1] + grid_spacing, grid_spacing)
        zs = np.arange(lo[2], hi[2] + grid_spacing, grid_spacing)

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)

    d_near, _ = tree.query(grid_pts, k=1)
    cand_mask = (d_near >= min_atom_dist) & (d_near <= max_atom_dist)
    cands = grid_pts[cand_mask]
    if len(cands) == 0:
        return []

    # Keep only candidates with sufficient local protein atom enclosure within 8 Å
    nbr_lists = tree.query_ball_point(cands, r=8.0)
    nbr_counts = np.array([len(lst) for lst in nbr_lists], dtype=np.int32)
    keep = nbr_counts >= min_neighbors_8A
    cands = cands[keep]
    if len(cands) == 0:
        return []

    # Score candidate probes by fast 32-ray Fibonacci burial
    burials = np.zeros(len(cands), dtype=np.float64)
    for i, pt in enumerate(cands):
        rc = ray_cast_pocket(
            origin=pt,
            protein_coords=coords,
            protein_res_ids=protein_res_ids,
            n_rays=32,
            max_ray_distance=12.0,
            atom_radius=1.75,
        )
        burials[i] = rc["burial_fraction"]

    buried_mask = burials >= min_burial
    pts = cands[buried_mask]
    b_vals = burials[buried_mask]
    if len(pts) == 0:
        return []

    # Connected-component clustering of buried cavity voxels within `cluster_cutoff`
    pt_tree = cKDTree(pts)
    adj = pt_tree.query_ball_point(pts, r=cluster_cutoff)
    visited = np.zeros(len(pts), dtype=bool)
    clusters: list[list[int]] = []
    for i in range(len(pts)):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        if len(comp) >= 3:
            clusters.append(comp)

    if not clusters:
        # Fallback: take top-burial singletons grouped around the highest-burial probe
        best_i = int(np.argmax(b_vals))
        clusters = [[best_i]]

    cavities: list[dict[str, Any]] = []
    for comp in clusters:
        c_pts = pts[comp]
        c_bur = b_vals[comp]
        centroid = c_pts.mean(axis=0)
        vol_est = float(len(comp) * (grid_spacing**3))
        score = float(len(comp) * np.mean(c_bur))
        # Nearby residues within 5.0 A of any voxel in the cavity cluster
        d_c = np.linalg.norm(coords[:, None, :] - c_pts[None, :, :], axis=-1).min(axis=-1)
        lining_res = sorted({int(protein_res_ids[a]) for a in np.where(d_c < 5.0)[0]})
        cavities.append(
            {
                "center": [round(float(x), 3) for x in centroid],
                "num_voxels": len(comp),
                "approx_volume_A3": round(vol_est, 1),
                "mean_burial": round(float(np.mean(c_bur)), 3),
                "score": round(score, 2),
                "lining_residues": lining_res,
                "_probe_pts": c_pts,
            }
        )

    cavities.sort(key=lambda x: x["score"], reverse=True)
    return cavities[:max_cavities]


def analyze_pocket_environment(
    ctx: ProteinContext,
    coords: Optional[torch.Tensor] = None,
    custom_pocket_residues: Optional[Sequence[int]] = None,
    shell_cutoffs: tuple[float, float, float] = (5.0, 10.0, 15.0),
    critical_cb_range: tuple[float, float] = (6.0, 9.0),
    min_seq_sep: int = 4,
    n_rays: int = 256,
    max_ray_distance: float = 15.0,
    enable_apo_cavity_detection: bool = True,
) -> PocketProfile:
    """Analyze multi-shell pocket composition, ray-cast burial, SASA, and critical CB pairs."""
    xyz_t = coords if coords is not None else ctx.ref_coords
    if xyz_t is None:
        return PocketProfile(has_pocket_center=False, center_source="none")

    xyz = xyz_t.detach().cpu().numpy().astype(np.float64)
    if xyz.ndim == 3:
        xyz = xyz[0]

    prot_mask = ctx.protein_atom_mask.detach().cpu().numpy().astype(bool)
    prot_indices = np.where(prot_mask)[0]
    if len(prot_indices) == 0:
        return PocketProfile(has_pocket_center=False, center_source="none")

    prot_xyz = xyz[prot_indices]
    prot_res_ids = ctx.atom_res_id.detach().cpu().numpy()[prot_indices]

    # Determine pocket anchor coordinates
    lig_idx = ctx.lig_idx.detach().cpu().numpy()
    apo_cavities_clean: list[dict[str, Any]] = []
    if len(lig_idx) > 0:
        anchor_xyz = xyz[lig_idx]
        origin = anchor_xyz.mean(axis=0)
        center_source = "ligand"
    elif custom_pocket_residues is not None and len(custom_pocket_residues) > 0:
        ca_sel = ctx.residue_ca_indices(custom_pocket_residues).detach().cpu().numpy()
        if len(ca_sel) == 0:
            return PocketProfile(has_pocket_center=False, center_source="none")
        anchor_xyz = xyz[ca_sel]
        origin = anchor_xyz.mean(axis=0)
        center_source = "custom_residues"
    elif enable_apo_cavity_detection:
        raw_cavs = detect_apo_cavities(prot_xyz, prot_res_ids)
        if not raw_cavs:
            return PocketProfile(has_pocket_center=False, center_source="none")
        top_cav = raw_cavs[0]
        anchor_xyz = top_cav["_probe_pts"]
        origin = np.asarray(top_cav["center"], dtype=np.float64)
        center_source = "apo_cavity_grid"
        apo_cavities_clean = [
            {k: v for k, v in cav.items() if not k.startswith("_")}
            for cav in raw_cavs
        ]
    else:
        return PocketProfile(has_pocket_center=False, center_source="none")

    # Min distance from every protein heavy atom to anchor atoms
    # [N_prot_atoms, N_anchor]
    dists = np.linalg.norm(prot_xyz[:, None, :] - anchor_xyz[None, :, :], axis=-1)
    min_atom_dist = dists.min(axis=-1)

    # Aggregate minimum distance per protein residue (1-based)
    res_to_min_d: dict[int, float] = {}
    for a_i, r_id in enumerate(prot_res_ids):
        r = int(r_id)
        d = float(min_atom_dist[a_i])
        if r not in res_to_min_d or d < res_to_min_d[r]:
            res_to_min_d[r] = d

    # Residue ID -> SS code lookup
    prot_res_order = (
        ctx.prot_res_id.detach().cpu().numpy()
        if ctx.prot_res_id is not None
        else ctx.atom_res_id[ctx.ca_idx].detach().cpu().numpy()
    )
    res_to_ss = {
        int(r): (ctx.ss_codes[i] if i < len(ctx.ss_codes) else "C")
        for i, r in enumerate(prot_res_order)
    }

    c1, c2, c3 = shell_cutoffs
    shell_defs = [
        (f"0-{int(c1)}A", 0.0, c1),
        (f"{int(c1)}-{int(c2)}A", c1, c2),
        (f"{int(c2)}-{int(c3)}A", c2, c3),
    ]
    shells: dict[str, dict[str, Any]] = {}
    for label, lo, hi in shell_defs:
        res_in_shell = sorted(r for r, d in res_to_min_d.items() if lo <= d < hi)
        ss_counts = {"H": 0, "E": 0, "C": 0}
        for r in res_in_shell:
            code = res_to_ss.get(r, "C")
            ss_counts[code if code in ss_counts else "C"] += 1
        shells[label] = {
            "count": len(res_in_shell),
            "residues": res_in_shell,
            "ss_counts": ss_counts,
        }

    # Ray-casting from pocket origin
    rc = ray_cast_pocket(
        origin=origin,
        protein_coords=prot_xyz,
        protein_res_ids=prot_res_ids,
        n_rays=n_rays,
        max_ray_distance=max_ray_distance,
    )

    # Lining CB indices (residues in inner 0-5A shell; fallback to ray_hit_residues)
    inner_res = shells[f"0-{int(c1)}A"]["residues"]
    if not inner_res:
        inner_res = rc["ray_hit_residues"]

    cb_idx_np = ctx.cb_idx.detach().cpu().numpy()
    res_to_cb = {int(r): int(cb_idx_np[i]) for i, r in enumerate(prot_res_order)}
    lining_res_valid = [r for r in inner_res if r in res_to_cb]
    lining_cb = np.array([res_to_cb[r] for r in lining_res_valid], dtype=np.int64)

    lining_rg: Optional[float] = None
    if len(lining_cb) >= 2:
        l_xyz = xyz[lining_cb]
        lining_rg = round(float(np.sqrt(np.mean(np.sum((l_xyz - origin[None, :]) ** 2, axis=-1)))), 3)

    # Shrake-Rupley SASA of inner lining atoms (computed in protein-only coordinate frame
    # to reflect pocket cavity surface area available to solvent/ligand)
    lining_sasa: Optional[float] = None
    if inner_res:
        inner_set = set(inner_res)
        target_local = np.array(
            [i for i, r in enumerate(prot_res_ids) if int(r) in inner_set],
            dtype=np.int64,
        )
        if len(target_local) > 0:
            lining_sasa = round(compute_shrake_rupley_sasa(prot_xyz, target_local), 2)

    # Critical CB-CB contact pairs (6-9 A, |res_i - res_j| >= min_seq_sep)
    critical_pairs: list[dict[str, Any]] = []
    if len(lining_cb) >= 2:
        l_xyz = xyz[lining_cb]
        d_lo, d_hi = critical_cb_range
        for i in range(len(lining_cb)):
            for j in range(i + 1, len(lining_cb)):
                ri, rj = lining_res_valid[i], lining_res_valid[j]
                if abs(ri - rj) < min_seq_sep:
                    continue
                d = float(np.linalg.norm(l_xyz[i] - l_xyz[j]))
                if d_lo <= d <= d_hi:
                    critical_pairs.append(
                        {
                            "res_i": int(ri),
                            "res_j": int(rj),
                            "cb_idx_i": int(lining_cb[i]),
                            "cb_idx_j": int(lining_cb[j]),
                            "dist_A": round(d, 3),
                        }
                    )
        critical_pairs.sort(key=lambda x: x["dist_A"])

    burial = rc["burial_fraction"]
    if burial >= 0.75:
        state_hint = "closed_buried"
    elif burial >= 0.45:
        state_hint = "partially_open"
    else:
        state_hint = "open_exposed"

    return PocketProfile(
        has_pocket_center=True,
        center_source=center_source,
        shells=shells,
        ray_cast=rc,
        lining_rg=lining_rg,
        lining_sasa=lining_sasa,
        pocket_state_hint=state_hint,
        critical_cb_pairs=critical_pairs[:25],
        apo_cavities=apo_cavities_clean,
    )
