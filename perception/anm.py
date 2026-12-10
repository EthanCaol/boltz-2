"""Pure-NumPy/SciPy Anisotropic Network Model (ANM) for low-cost collective dynamics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import eigsh


@dataclass
class ANMModeSummary:
    """Compact summary of a single non-trivial low-frequency ANM normal mode."""

    mode_index: int  # 1-based (1 = slowest non-trivial mode)
    eigenvalue: float
    variance_weight: float  # normalized inverse eigenvalue weight
    collectivity: float  # Bruschweiler collectivity in (0, 1]
    top_mobile_segments: list[dict[str, Any]] = field(default_factory=list)
    coupled_blocks: list[dict[str, Any]] = field(default_factory=list)
    motion_type_hint: str = "local_loop"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ANMAnalysisResult:
    """Full ANM analysis output including raw mode vectors for custom CVs."""

    num_residues: int
    cutoff: float
    eigenvalues: np.ndarray  # Float[K]
    modes: np.ndarray  # Float[K, N, 3]
    mode_summaries: list[ANMModeSummary]
    overall_mobility_top_segments: list[dict[str, Any]]
    dominant_motion_class: str  # "domain_hinge" | "cavity_breathing" | "local_loop"

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_residues": self.num_residues,
            "cutoff": self.cutoff,
            "dominant_motion_class": self.dominant_motion_class,
            "overall_mobility_top_segments": self.overall_mobility_top_segments,
            "modes": [m.to_dict() for m in self.mode_summaries],
        }


def _extract_segments_from_scores(
    scores: np.ndarray,
    res_ids: np.ndarray,
    threshold: float,
    min_len: int = 2,
    max_segments: int = 5,
) -> list[dict[str, Any]]:
    """Group contiguous residues exceeding ``threshold`` into compact interval dicts."""
    N = len(scores)
    above = scores >= threshold
    segments: list[dict[str, Any]] = []
    i = 0
    while i < N:
        if not above[i]:
            i += 1
            continue
        j = i
        while j < N and above[j]:
            j += 1
        if (j - i) >= min_len:
            seg_scores = scores[i:j]
            segments.append(
                {
                    "start_res": int(res_ids[i]),
                    "end_res": int(res_ids[j - 1]),
                    "length": int(j - i),
                    "mean_score": round(float(np.mean(seg_scores)), 4),
                    "peak_score": round(float(np.max(seg_scores)), 4),
                    "peak_res": int(res_ids[i + int(np.argmax(seg_scores))]),
                }
            )
        i = j
    segments.sort(key=lambda s: s["peak_score"], reverse=True)
    return segments[:max_segments]


def build_anm_hessian(
    ca_coords: np.ndarray,
    cutoff: float = 15.0,
    gamma: float = 1.0,
) -> np.ndarray:
    """Construct the symmetric ``(3N, 3N)`` ANM Hessian matrix from Cα coordinates."""
    coords = np.asarray(ca_coords, dtype=np.float64)
    N = coords.shape[0]
    if N < 4:
        return np.zeros((3 * N, 3 * N), dtype=np.float64)

    diff = coords[:, None, :] - coords[None, :, :]  # [N, N, 3]
    dist_sq = np.sum(diff * diff, axis=-1)  # [N, N]
    mask = (dist_sq <= cutoff * cutoff) & (dist_sq > 1e-8)

    # Off-diagonal 3x3 blocks: H_ij = -gamma * (r_i - r_j)(r_i - r_j)^T / d_ij^2
    inv_d2 = np.where(mask, -gamma / np.where(mask, dist_sq, 1.0), 0.0)  # [N, N]
    # [N, N, 3, 3]
    blocks = inv_d2[:, :, None, None] * (diff[:, :, :, None] * diff[:, :, None, :])

    # Diagonal 3x3 blocks: H_ii = -sum_{j != i} H_ij
    diag_blocks = -np.sum(blocks, axis=1)  # [N, 3, 3]
    idx = np.arange(N)
    blocks[idx, idx] = diag_blocks

    # Reshape [N, N, 3, 3] -> [N, 3, N, 3] -> [3N, 3N]
    H = blocks.transpose(0, 2, 1, 3).reshape(3 * N, 3 * N)
    return 0.5 * (H + H.T)


def compute_anm_modes(
    ca_coords: np.ndarray,
    res_ids: Optional[np.ndarray] = None,
    n_modes: int = 5,
    cutoff: float = 15.0,
    gamma: float = 1.0,
) -> ANMAnalysisResult:
    """Compute the lowest ``n_modes`` non-trivial ANM normal modes and mobile regions.

    Parameters
    ----------
    ca_coords : ndarray
        Cα coordinates of shape ``[N, 3]`` in Angstroms.
    res_ids : ndarray, optional
        1-based residue IDs of shape ``[N]``. Defaults to ``1..N``.
    n_modes : int
        Number of lowest-frequency non-trivial modes to extract (default 5).
    cutoff : float
        Elastic network interaction cutoff in Angstroms (default 15.0).
    gamma : float
        Spring force constant (default 1.0).
    """
    coords = np.asarray(ca_coords, dtype=np.float64)
    N = coords.shape[0]
    rids = np.arange(1, N + 1, dtype=np.int64) if res_ids is None else np.asarray(res_ids, dtype=np.int64)

    if N < 8:
        return ANMAnalysisResult(
            num_residues=N,
            cutoff=cutoff,
            eigenvalues=np.zeros(0, dtype=np.float32),
            modes=np.zeros((0, N, 3), dtype=np.float32),
            mode_summaries=[],
            overall_mobility_top_segments=[],
            dominant_motion_class="local_loop",
        )

    H = build_anm_hessian(coords, cutoff=cutoff, gamma=gamma)
    k_req = min(max(n_modes + 12, 16), 3 * N - 1)

    if 3 * N <= 2400:
        eigvals, eigvecs = eigh(H, subset_by_index=[0, k_req - 1])
    else:
        H_sp = csc_matrix(H)
        eigvals, eigvecs = eigsh(H_sp, k=k_req, sigma=-1e-4, which="LM")
        order = np.argsort(eigvals)
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]

    # Filter out the 6 zero rigid-body modes (and any near-zero disconnected modes)
    nonzero = np.where(eigvals > 1e-5)[0]
    if len(nonzero) == 0:
        return ANMAnalysisResult(
            num_residues=N,
            cutoff=cutoff,
            eigenvalues=np.zeros(0, dtype=np.float32),
            modes=np.zeros((0, N, 3), dtype=np.float32),
            mode_summaries=[],
            overall_mobility_top_segments=[],
            dominant_motion_class="local_loop",
        )

    # Deprioritize spurious ultra-localized tip-wagging modes (e.g. loose terminal/tip spikes
    # with collectivity < 0.05) so true collective hinge/cavity modes surface cleanly.
    collective_idx: list[int] = []
    fallback_idx: list[int] = []
    for cand in nonzero:
        vec_c = eigvecs[:, cand].reshape(N, 3)
        sq = np.sum(vec_c * vec_c, axis=-1)
        sq = sq / max(float(np.sum(sq)), 1e-12)
        p_safe = np.maximum(sq, 1e-15)
        coll = float(np.exp(-float(np.sum(p_safe * np.log(p_safe)))) / max(N, 1))
        term_frac = float(sq[: min(5, N)].sum() + sq[max(0, N - 5) :].sum())
        is_tip_artifact = (N >= 30) and (coll < 0.05 or (coll < 0.08 and term_frac > 0.50))
        if is_tip_artifact:
            fallback_idx.append(int(cand))
        else:
            collective_idx.append(int(cand))

    chosen = (collective_idx + fallback_idx)[:n_modes]
    selected = np.asarray(chosen, dtype=np.int64)

    sel_vals = eigvals[selected].astype(np.float64)
    sel_vecs = eigvecs[:, selected].T.reshape(len(selected), N, 3)  # [K, N, 3]

    inv_vals = 1.0 / np.maximum(sel_vals, 1e-8)
    var_weights = inv_vals / np.sum(inv_vals)

    mode_summaries: list[ANMModeSummary] = []
    overall_fluct = np.zeros(N, dtype=np.float64)

    for m_idx in range(len(selected)):
        vec = sel_vecs[m_idx]  # [N, 3]
        sq_disp = np.sum(vec * vec, axis=-1)  # [N], sums to 1.0
        sq_disp = sq_disp / max(float(np.sum(sq_disp)), 1e-12)
        overall_fluct += var_weights[m_idx] * sq_disp

        # Bruschweiler collectivity: kappa = (1/N) * exp(-sum p_i log p_i)
        p_safe = np.maximum(sq_disp, 1e-15)
        entropy = -float(np.sum(p_safe * np.log(p_safe)))
        collectivity = float(np.exp(entropy) / max(N, 1))

        # Top mobile segments where displacement exceeds mean + 0.75 * std
        thresh = float(np.mean(sq_disp) + 0.75 * np.std(sq_disp))
        top_segs = _extract_segments_from_scores(sq_disp, rids, threshold=thresh, min_len=3, max_segments=4)

        # Detect anti-correlated / coupled rigid blocks via projection onto mode principal axis
        _, _, vt_m = np.linalg.svd(vec, full_matrices=False)
        axis = vt_m[0]  # [3]
        proj = vec @ axis  # [N]
        p_scale = float(np.std(proj)) + 1e-12
        pos_segs = _extract_segments_from_scores(proj / p_scale, rids, threshold=0.6, min_len=5, max_segments=2)
        neg_segs = _extract_segments_from_scores(-proj / p_scale, rids, threshold=0.6, min_len=5, max_segments=2)
        coupled_blocks: list[dict[str, Any]] = []
        for s in pos_segs:
            coupled_blocks.append({"direction": "+", "start_res": s["start_res"], "end_res": s["end_res"], "length": s["length"]})
        for s in neg_segs:
            coupled_blocks.append({"direction": "-", "start_res": s["start_res"], "end_res": s["end_res"], "length": s["length"]})

        if collectivity >= 0.45 and len(pos_segs) > 0 and len(neg_segs) > 0:
            motion_hint = "domain_hinge"
        elif collectivity >= 0.25:
            motion_hint = "cavity_breathing"
        else:
            motion_hint = "local_loop"

        mode_summaries.append(
            ANMModeSummary(
                mode_index=m_idx + 1,
                eigenvalue=round(float(sel_vals[m_idx]), 6),
                variance_weight=round(float(var_weights[m_idx]), 4),
                collectivity=round(collectivity, 4),
                top_mobile_segments=top_segs,
                coupled_blocks=coupled_blocks,
                motion_type_hint=motion_hint,
            )
        )

    overall_thresh = float(np.mean(overall_fluct) + 0.75 * np.std(overall_fluct))
    overall_top = _extract_segments_from_scores(
        overall_fluct, rids, threshold=overall_thresh, min_len=3, max_segments=6
    )

    # Classify dominant motion class from top-2 slowest modes
    top_collect = float(np.mean([m.collectivity for m in mode_summaries[:2]]))
    has_hinge = any(m.motion_type_hint == "domain_hinge" for m in mode_summaries[:2])
    if has_hinge and top_collect >= 0.40:
        dominant_class = "domain_hinge"
    elif top_collect >= 0.22:
        dominant_class = "cavity_breathing"
    else:
        dominant_class = "local_loop"

    return ANMAnalysisResult(
        num_residues=N,
        cutoff=cutoff,
        eigenvalues=sel_vals.astype(np.float32),
        modes=sel_vecs.astype(np.float32),
        mode_summaries=mode_summaries,
        overall_mobility_top_segments=overall_top,
        dominant_motion_class=dominant_class,
    )
