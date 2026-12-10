"""Pure-PyTorch/NumPy physical quality checks and pLDDT filtering (no mdtraj required)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np
import torch
from torch import Tensor

from engine.context import ProteinContext


@dataclass
class FilterConfig:
    """Thresholds for post-sampling physical integrity and confidence filtering."""

    ca_min_dist: float = 2.5
    ca_max_dist: float = 4.2
    cn_min_dist: float = 1.0
    cn_max_dist: float = 1.8
    clash_cutoff: float = 1.5
    max_clashes: int = 0
    plddt_window_size: int = 10
    max_plddt_window_drop: float = 0.15
    min_plddt_window: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_sliding_window_mean(arr: np.ndarray, window: int) -> np.ndarray:
    """Compute 1D sliding window mean; if array is shorter than window, returns global mean."""
    n = len(arr)
    if n == 0:
        return np.array([], dtype=np.float32)
    w = min(max(int(window), 1), n)
    cumsum = np.concatenate(([0.0], np.cumsum(arr, dtype=np.float64)))
    return ((cumsum[w:] - cumsum[:-w]) / float(w)).astype(np.float32)


def _to_residue_plddt(
    plddt: Optional[Tensor | np.ndarray],
    ctx: ProteinContext,
) -> Optional[np.ndarray]:
    """Normalize pLDDT to shape ``[P, N_prot]`` or ``[N_prot]`` in [0, 1] scale."""
    if plddt is None:
        return None
    arr = (
        plddt.detach().cpu().numpy().astype(np.float32)
        if isinstance(plddt, Tensor)
        else np.asarray(plddt, dtype=np.float32)
    )
    # Rescale from [0, 100] to [0, 1] if necessary
    if arr.size > 0 and float(np.nanmax(arr)) > 1.5:
        arr = arr / 100.0

    # If token-level pLDDT includes non-protein/padding tokens, slice to protein tokens
    N_prot = ctx.num_protein_residues
    if arr.ndim == 1:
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
    if arr.ndim == 2:
        if arr.shape[1] == N_prot:
            return arr
        if "token_pad_mask" in ctx.feats and "mol_type" in ctx.feats:
            t_pad = ctx.feats["token_pad_mask"]
            t_mol = ctx.feats["mol_type"]
            t_pad_np = (t_pad[0] if t_pad.ndim == 2 else t_pad).detach().cpu().numpy().astype(bool)
            t_mol_np = (t_mol[0] if t_mol.ndim == 2 else t_mol).detach().cpu().numpy()
            prot_mask = t_pad_np & (t_mol_np == 0)
            if arr.shape[1] == len(prot_mask):
                return arr[:, prot_mask]
        return arr[:, :N_prot]
    return arr


def evaluate_physical_filters(
    coords: Tensor,
    ctx: ProteinContext,
    plddt: Optional[Tensor | np.ndarray] = None,
    ref_plddt: Optional[Tensor | np.ndarray] = None,
    config: Optional[FilterConfig] = None,
) -> dict[str, Any]:
    """Evaluate chain continuity, peptide bonds, steric clashes, and sliding-window pLDDT.

    Parameters
    ----------
    coords : Tensor
        Sampled coordinates of shape ``[P, M, 3]`` (or ``[M, 3]``).
    ctx : ProteinContext
        Target structural context providing backbone indices, masks, and residue IDs.
    plddt : Tensor or ndarray, optional
        Per-sample token/residue pLDDT of shape ``[P, N_tok]`` or ``[P, N_prot]``.
    ref_plddt : Tensor or ndarray, optional
        Reference structure token/residue pLDDT of shape ``[N_tok]`` or ``[N_prot]``.
    config : FilterConfig, optional
        Threshold configuration.

    Returns
    -------
    dict[str, Any]
        Structured report with ``per_sample`` metrics, ``pass_mask``, and ``pass_rate``.
    """
    cfg = config if config is not None else FilterConfig()
    if coords.ndim == 2:
        coords_b = coords.unsqueeze(0)
    elif coords.ndim == 3:
        coords_b = coords
    else:
        msg = f"coords must have shape [P, M, 3] or [M, 3], got {tuple(coords.shape)}"
        raise ValueError(msg)

    P = int(coords_b.shape[0])
    coords_np = coords_b.detach().cpu().numpy().astype(np.float32)

    # Precompute protein consecutive residue pairs (same chain and res_id[i+1] == res_id[i] + 1)
    N_prot = ctx.num_protein_residues
    ca_idx_np = ctx.ca_idx.detach().cpu().numpy().astype(np.int64)
    ncaco_np = ctx.backbone_ncaco_idx.detach().cpu().numpy().astype(np.int64)
    prot_ch_np = (
        ctx.prot_res_chain_id.detach().cpu().numpy().astype(np.int64)
        if ctx.prot_res_chain_id is not None
        else ctx.atom_chain_id[ctx.ca_idx].detach().cpu().numpy().astype(np.int64)
    )
    prot_res_np = (
        ctx.prot_res_id.detach().cpu().numpy().astype(np.int64)
        if ctx.prot_res_id is not None
        else ctx.atom_res_id[ctx.ca_idx].detach().cpu().numpy().astype(np.int64)
    )
    bb_valid_np = (
        ctx.backbone_valid_mask.detach().cpu().numpy().astype(bool)
        if ctx.backbone_valid_mask is not None
        else np.ones(N_prot, dtype=bool)
    )

    adj_i: list[int] = []
    adj_j: list[int] = []
    for r in range(N_prot - 1):
        if prot_ch_np[r] == prot_ch_np[r + 1] and prot_res_np[r + 1] == prot_res_np[r] + 1:
            adj_i.append(r)
            adj_j.append(r + 1)
    adj_i_arr = np.asarray(adj_i, dtype=np.int64)
    adj_j_arr = np.asarray(adj_j, dtype=np.int64)

    # Precompute non-bonded atom pair mask for steric clash checking
    # Exclude atoms in the same residue, sequentially adjacent protein residues (|res_i - res_j| <= 1),
    # and intra-ligand atom pairs (which share covalent bonds within the ligand).
    valid_atoms = np.where(ctx.atom_pad_mask.detach().cpu().numpy().astype(bool))[0]
    n_valid = len(valid_atoms)
    atom_ch = ctx.atom_chain_id.detach().cpu().numpy()[valid_atoms]
    atom_rid = ctx.atom_res_id.detach().cpu().numpy()[valid_atoms]
    atom_is_lig = ctx.lig_atom_mask.detach().cpu().numpy()[valid_atoms]

    same_ch_mat = atom_ch[:, None] == atom_ch[None, :]
    same_res_mat = same_ch_mat & (atom_rid[:, None] == atom_rid[None, :])
    adj_res_mat = same_ch_mat & (np.abs(atom_rid[:, None] - atom_rid[None, :]) <= 1)
    both_lig_same_ch = same_ch_mat & atom_is_lig[:, None] & atom_is_lig[None, :]
    upper_tri = np.triu(np.ones((n_valid, n_valid), dtype=bool), k=1)
    clash_pair_mask = upper_tri & (~same_res_mat) & (~adj_res_mat) & (~both_lig_same_ch)

    # Prepare pLDDT arrays
    sample_plddt = _to_residue_plddt(plddt, ctx)
    if sample_plddt is not None and sample_plddt.ndim == 1:
        sample_plddt = sample_plddt[None, :]
    ref_plddt_arr = _to_residue_plddt(ref_plddt, ctx)
    if ref_plddt_arr is not None and ref_plddt_arr.ndim == 2:
        ref_plddt_arr = ref_plddt_arr[0]
    ref_win_plddt = (
        _compute_sliding_window_mean(ref_plddt_arr, cfg.plddt_window_size)
        if ref_plddt_arr is not None and len(ref_plddt_arr) > 0
        else None
    )

    per_sample: list[dict[str, Any]] = []
    pass_mask: list[bool] = []

    for s_idx in range(P):
        xyz = coords_np[s_idx]  # [M, 3]

        # 1. CA-CA continuity
        if len(adj_i_arr) > 0:
            ca_a = xyz[ca_idx_np[adj_i_arr]]
            ca_b = xyz[ca_idx_np[adj_j_arr]]
            ca_dists = np.linalg.norm(ca_b - ca_a, axis=-1)
            ca_breaks = int(np.sum((ca_dists > cfg.ca_max_dist) | (ca_dists < cfg.ca_min_dist)))
            max_ca_dist = float(np.max(ca_dists))
            min_ca_dist = float(np.min(ca_dists))
        else:
            ca_breaks = 0
            max_ca_dist = 0.0
            min_ca_dist = 0.0

        # 2. C-N peptide bond length
        if len(adj_i_arr) > 0:
            valid_cn = bb_valid_np[adj_i_arr] & bb_valid_np[adj_j_arr]
            if np.any(valid_cn):
                c_atoms = xyz[ncaco_np[adj_i_arr[valid_cn], 2]]
                n_atoms = xyz[ncaco_np[adj_j_arr[valid_cn], 0]]
                cn_dists = np.linalg.norm(n_atoms - c_atoms, axis=-1)
                cn_violations = int(
                    np.sum((cn_dists > cfg.cn_max_dist) | (cn_dists < cfg.cn_min_dist))
                )
                max_cn_dist = float(np.max(cn_dists))
            else:
                cn_violations = 0
                max_cn_dist = 0.0
        else:
            cn_violations = 0
            max_cn_dist = 0.0

        # 3. Steric clash check (chunked if large to keep RAM low)
        n_clashes = 0
        min_nonbonded_dist = float("inf")
        if n_valid > 1:
            v_xyz = torch.from_numpy(xyz[valid_atoms])  # [V, 3]
            dmat = torch.cdist(v_xyz, v_xyz).numpy()
            valid_dists = dmat[clash_pair_mask]
            if valid_dists.size > 0:
                min_nonbonded_dist = float(np.min(valid_dists))
                n_clashes = int(np.sum(valid_dists < cfg.clash_cutoff))
        if not np.isfinite(min_nonbonded_dist):
            min_nonbonded_dist = 0.0

        # 4. Sliding-window pLDDT check
        max_plddt_drop: Optional[float] = None
        min_win_plddt: Optional[float] = None
        plddt_ok = True
        if sample_plddt is not None and s_idx < sample_plddt.shape[0] and sample_plddt.shape[1] > 0:
            win = _compute_sliding_window_mean(sample_plddt[s_idx], cfg.plddt_window_size)
            if len(win) > 0:
                min_win_plddt = float(np.min(win))
                if ref_win_plddt is not None and len(ref_win_plddt) == len(win):
                    max_plddt_drop = float(np.max(ref_win_plddt - win))
                    if max_plddt_drop > cfg.max_plddt_window_drop:
                        plddt_ok = False
                if cfg.min_plddt_window is not None and min_win_plddt < cfg.min_plddt_window:
                    plddt_ok = False

        passed = (
            ca_breaks == 0
            and cn_violations == 0
            and n_clashes <= cfg.max_clashes
            and plddt_ok
        )
        pass_mask.append(passed)
        per_sample.append(
            {
                "sample_idx": s_idx,
                "passed": passed,
                "ca_breaks": ca_breaks,
                "min_ca_dist": min_ca_dist,
                "max_ca_dist": max_ca_dist,
                "cn_violations": cn_violations,
                "max_cn_dist": max_cn_dist,
                "num_clashes": n_clashes,
                "min_nonbonded_dist": min_nonbonded_dist,
                "min_window_plddt": min_win_plddt,
                "max_plddt_window_drop": max_plddt_drop,
                "plddt_ok": plddt_ok,
            }
        )

    pass_rate = float(np.mean(pass_mask)) if pass_mask else 0.0
    return {
        "config": cfg.to_dict(),
        "num_samples": P,
        "num_passed": int(sum(pass_mask)),
        "pass_rate": pass_rate,
        "pass_mask": pass_mask,
        "per_sample": per_sample,
    }
