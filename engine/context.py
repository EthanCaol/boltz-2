"""ProteinContext builder, zero-misalignment CIF loader, and pure-Python DSSP."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import gemmi
import numpy as np
import torch
from torch import Tensor

from boltz.data import const


def _squeeze_batch_dim(t: Tensor, expected_unbatched_ndim: int) -> Tensor:
    """Remove leading batch dimension of size 1 if present."""
    if t.ndim == expected_unbatched_ndim + 1:
        if t.shape[0] != 1:
            msg = f"Expected batch size 1, got shape {tuple(t.shape)}"
            raise ValueError(msg)
        return t[0]
    if t.ndim == expected_unbatched_ndim:
        return t
    msg = f"Expected ndim {expected_unbatched_ndim} or {expected_unbatched_ndim + 1}, got {t.ndim}"
    raise ValueError(msg)


def decode_atom_names_from_feats(ref_atom_name_chars: Tensor) -> list[str]:
    """Decode Boltz-2 ``ref_atom_name_chars`` (``[M, 4, 64]`` or ``[M, 4]``) into strings."""
    if ref_atom_name_chars.ndim == 3:
        char_ids = ref_atom_name_chars.argmax(dim=-1).detach().cpu().numpy()
    elif ref_atom_name_chars.ndim == 2:
        char_ids = ref_atom_name_chars.detach().cpu().numpy()
    else:
        msg = f"Unexpected ref_atom_name_chars shape: {tuple(ref_atom_name_chars.shape)}"
        raise ValueError(msg)

    names: list[str] = []
    for row in char_ids:
        chars = [chr(int(c) + 32) for c in row if int(c) > 0]
        names.append("".join(chars).strip())
    return names


def compute_dssp_ss_mask(
    ncaco_coords: Tensor | np.ndarray,
    chain_ids: Optional[Tensor | np.ndarray] = None,
    valid_mask: Optional[Tensor | np.ndarray] = None,
    hbond_cutoff: float = -0.5,
) -> tuple[Tensor, list[str]]:
    """Pure-PyTorch/NumPy Kabsch-Sander DSSP secondary structure assignment.

    Identifies alpha-helices (``H``) and beta-sheets (``E``) solely from protein
    backbone ``(N, CA, C, O)`` coordinates without external PyMOL or ``mkdssp``.

    Parameters
    ----------
    ncaco_coords : Tensor or ndarray
        Backbone atom coordinates of shape ``[N_prot, 4, 3]`` in order ``(N, CA, C, O)``.
    chain_ids : Tensor or ndarray, optional
        Integer chain IDs of shape ``[N_prot]``. Prevents cross-chain amide H
        placement and cross-chain helical turns while permitting inter-chain
        beta-sheet bridges.
    valid_mask : Tensor or ndarray, optional
        Boolean mask of shape ``[N_prot]`` indicating residues with all 4
        backbone atoms present.
    hbond_cutoff : float
        Kabsch-Sander electrostatic H-bond energy threshold in kcal/mol (default ``-0.5``).

    Returns
    -------
    tuple[Tensor, list[str]]
        ``(ss_res_mask, ss_codes)`` where ``ss_res_mask`` is ``Bool[N_prot]``
        (True for ``H`` or ``E``) and ``ss_codes`` is a list of ``'H'``/``'E'``/``'C'``.
    """
    is_tensor = isinstance(ncaco_coords, Tensor)
    device = ncaco_coords.device if is_tensor else torch.device("cpu")
    coords = (
        ncaco_coords.detach().cpu().numpy().astype(np.float64)
        if is_tensor
        else np.asarray(ncaco_coords, dtype=np.float64)
    )
    N_res = coords.shape[0]
    if N_res == 0:
        return torch.zeros(0, dtype=torch.bool, device=device), []

    if chain_ids is None:
        chains = np.zeros(N_res, dtype=np.int64)
    elif isinstance(chain_ids, Tensor):
        chains = chain_ids.detach().cpu().numpy().astype(np.int64)
    else:
        chains = np.asarray(chain_ids, dtype=np.int64)

    if valid_mask is None:
        valid = np.ones(N_res, dtype=bool)
    elif isinstance(valid_mask, Tensor):
        valid = valid_mask.detach().cpu().numpy().astype(bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool)

    N_xyz = coords[:, 0, :]
    C_xyz = coords[:, 2, :]
    O_xyz = coords[:, 3, :]

    # Reconstruct amide H_i along the anti-parallel C_{i-1}=O_{i-1} direction:
    # u = unit(C_{i-1} - O_{i-1}), H_i = N_i + 1.01 * u
    H_xyz = np.zeros_like(N_xyz)
    has_H = np.zeros(N_res, dtype=bool)
    for i in range(1, N_res):
        if valid[i] and valid[i - 1] and chains[i] == chains[i - 1]:
            # Check peptide bond continuity (C_{i-1} to N_i < 2.5 A)
            if np.linalg.norm(N_xyz[i] - C_xyz[i - 1]) < 2.5:
                co_vec = C_xyz[i - 1] - O_xyz[i - 1]
                co_norm = np.linalg.norm(co_vec)
                if co_norm > 1e-6:
                    H_xyz[i] = N_xyz[i] + 1.01 * (co_vec / co_norm)
                    has_H[i] = True

    # Pairwise distances between donor i (N_i, H_i) and acceptor j (C_j, O_j)
    # Shapes: [N_res, N_res]
    def _pair_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        diff = a[:, None, :] - b[None, :, :]
        return np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12)

    r_ON = _pair_dist(N_xyz, O_xyz)
    r_CH = _pair_dist(H_xyz, C_xyz)
    r_OH = _pair_dist(H_xyz, O_xyz)
    r_CN = _pair_dist(N_xyz, C_xyz)

    # Kabsch-Sander electrostatic energy E(donor=i, acceptor=j) in kcal/mol
    # q1 * q2 * f = 0.42 * 0.20 * 332 = 27.888
    E_hb = 27.888 * (1.0 / r_ON + 1.0 / r_CH - 1.0 / r_OH - 1.0 / r_CN)

    # Valid donor i and acceptor j, with sequence separation >= 2 on same chain
    idx = np.arange(N_res)
    same_chain = chains[:, None] == chains[None, :]
    seq_sep = np.abs(idx[:, None] - idx[None, :])
    pair_allowed = (
        has_H[:, None]
        & valid[None, :]
        & (~same_chain | (seq_sep >= 2))
        & (r_ON > 0.5)
        & (r_OH > 0.5)
        & (r_CH > 0.5)
        & (r_CN > 0.5)
    )
    hb = pair_allowed & (E_hb < hbond_cutoff)

    # For each donor i, keep at most the 2 strongest H-bonds (standard DSSP)
    hb_filtered = np.zeros_like(hb)
    for i in range(N_res):
        cand = np.where(hb[i])[0]
        if len(cand) <= 2:
            hb_filtered[i, cand] = True
        else:
            best2 = cand[np.argsort(E_hb[i, cand])[:2]]
            hb_filtered[i, best2] = True
    hb = hb_filtered

    ss = ["C"] * N_res

    # 1. Alpha-helix (H): consecutive 4-turns where donor (i+4) -> acceptor i
    turn4 = np.zeros(N_res, dtype=bool)
    for i in range(N_res - 4):
        if chains[i] == chains[i + 4] and hb[i + 4, i]:
            turn4[i] = True
    for i in range(1, N_res - 4):
        if turn4[i - 1] and turn4[i]:
            for k in range(i, min(i + 4, N_res)):
                ss[k] = "H"

    # 2. Beta-sheets (E): parallel and antiparallel bridges (Kabsch & Sander 1983)
    # Note: hb[donor, acceptor] == True means donor -> acceptor H-bond.
    def _is_hb(d: int, a: int) -> bool:
        if 0 <= d < N_res and 0 <= a < N_res:
            return bool(hb[d, a])
        return False

    bridge_pairs: list[tuple[int, int]] = []
    for i in range(1, N_res - 1):
        if not valid[i]:
            continue
        for j in range(i + 1, N_res - 1):
            if not valid[j]:
                continue
            if chains[i] == chains[j] and abs(i - j) < 3:
                continue
            # Parallel bridge: (HB(i-1->j) & HB(j->i+1)) or (HB(j-1->i) & HB(i->j+1))
            # Wait: in Kabsch-Sander Hbond(x, y) denotes C=O of x to N-H of y (acceptor x, donor y).
            # Writing in terms of hb[donor, acceptor]:
            # Hbond(x, y) <=> hb[y, x]
            para = (
                (_is_hb(j, i - 1) and _is_hb(i + 1, j))
                or (_is_hb(i, j - 1) and _is_hb(j + 1, i))
            )
            antipara = (
                (_is_hb(j, i) and _is_hb(i, j))
                or (_is_hb(j + 1, i - 1) and _is_hb(i + 1, j - 1))
            )
            if para or antipara:
                bridge_pairs.append((i, j))

    # Build beta-sheet mask from bridges (mark ladder residues >= 2 consecutive bridges,
    # or any bridge residue when part of a strand)
    bridge_set = set(bridge_pairs)
    for i, j in bridge_pairs:
        # Check if part of a ladder of length >= 2 (adjacent bridge)
        in_ladder = (
            (i - 1, j - 1) in bridge_set
            or (i + 1, j + 1) in bridge_set
            or (i - 1, j + 1) in bridge_set
            or (i + 1, j - 1) in bridge_set
        )
        if in_ladder:
            if ss[i] != "H":
                ss[i] = "E"
            if ss[j] != "H":
                ss[j] = "E"

    ss_mask_np = np.array([code in ("H", "E") for code in ss], dtype=bool)
    return torch.from_numpy(ss_mask_np).to(device=device), ss


def load_ref_coords_from_cif(
    cif_path: str | Path,
    ctx_chain_names: Sequence[str],
    atom_chain_id: Tensor,
    atom_res_id: Tensor,
    atom_names: Sequence[str],
    atom_pad_mask: Tensor,
    device: Optional[torch.device] = None,
) -> tuple[Tensor, Tensor]:
    """Load reference coordinates from an mmCIF/PDB file with zero index misalignment.

    Matches every valid atom strictly by ``(chain_name, 1-based res_id, atom_name)``.
    Unmatched or padded atoms receive zeros and ``matched_mask = False``.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``(ref_coords [M, 3], matched_mask [M])``.
    """
    cif_path = Path(cif_path)
    st = gemmi.read_structure(str(cif_path))
    if len(st) == 0:
        msg = f"No models found in structure file: {cif_path}"
        raise ValueError(msg)
    model = st[0]

    # Build lookup by both (chain.name, seqid, atom_name) and (subchain, label_seq, atom_name)
    coord_lookup: dict[tuple[str, int, str], tuple[float, float, float]] = {}
    for chain in model:
        c_name = chain.name.strip()
        for res in chain:
            res_num = int(res.seqid.num)
            label_seq = int(res.label_seq) if res.label_seq is not None else res_num
            for atom in res:
                a_name = atom.name.strip()
                pos = (float(atom.pos.x), float(atom.pos.y), float(atom.pos.z))
                coord_lookup[(c_name, res_num, a_name)] = pos
                coord_lookup[(c_name, label_seq, a_name)] = pos
                if res.subchain:
                    sub = res.subchain.strip()
                    coord_lookup[(sub, res_num, a_name)] = pos
                    coord_lookup[(sub, label_seq, a_name)] = pos

    M = int(atom_pad_mask.shape[0])
    target_device = device if device is not None else atom_pad_mask.device
    coords_np = np.zeros((M, 3), dtype=np.float32)
    matched_np = np.zeros(M, dtype=bool)

    pad_np = atom_pad_mask.detach().cpu().numpy().astype(bool)
    chain_id_np = atom_chain_id.detach().cpu().numpy().astype(np.int64)
    res_id_np = atom_res_id.detach().cpu().numpy().astype(np.int64)

    for idx in range(M):
        if not pad_np[idx]:
            continue
        cid = int(chain_id_np[idx])
        rid = int(res_id_np[idx])
        aname = atom_names[idx]
        c_name = ctx_chain_names[cid] if cid < len(ctx_chain_names) else str(cid)
        key = (c_name, rid, aname)
        if key in coord_lookup:
            coords_np[idx] = coord_lookup[key]
            matched_np[idx] = True

    return (
        torch.from_numpy(coords_np).to(device=target_device),
        torch.from_numpy(matched_np).to(device=target_device),
    )


@dataclass
class ProteinContext:
    """Structured index and metadata context for Boltz-2 guided sampling and custom CVs."""

    atom_pad_mask: Tensor  # Bool[M]
    protein_atom_mask: Tensor  # Bool[M]
    lig_atom_mask: Tensor  # Bool[M]
    ca_idx: Tensor  # Long[N_prot]
    cb_idx: Tensor  # Long[N_prot]
    backbone_ncaco_idx: Tensor  # Long[N_prot, 4]
    lig_idx: Tensor  # Long[N_lig]
    atom_chain_id: Tensor  # Long[M]
    atom_res_id: Tensor  # Long[M], 1-based within chain (0 for padding)
    ss_atom_mask: Tensor  # Bool[M]
    ss_res_mask: Tensor  # Bool[N_prot]
    lining_idx: Optional[Tensor]  # Long[N_lining] or None
    ref_coords: Optional[Tensor]  # Float[M, 3] or None
    feats: dict[str, Any] = field(default_factory=dict)
    # Auxiliary metadata for precise filtering, residue selection, and CIF matching
    prot_res_chain_id: Optional[Tensor] = None  # Long[N_prot]
    prot_res_id: Optional[Tensor] = None  # Long[N_prot], 1-based
    backbone_valid_mask: Optional[Tensor] = None  # Bool[N_prot]
    ss_codes: list[str] = field(default_factory=list)
    atom_names: list[str] = field(default_factory=list)
    chain_names: list[str] = field(default_factory=list)
    ref_matched_mask: Optional[Tensor] = None  # Bool[M]
    # Perception-enriched dynamic cues (populated by perception/ for custom_cv)
    pae_blocks: Optional[list[dict[str, Any]]] = None
    anm_modes: Optional[Tensor] = None  # Float[K, N_prot, 3]
    geometric_lobes: Optional[dict[str, Any]] = None

    @property
    def ss_mask(self) -> Tensor:
        """Alias for ``ss_atom_mask`` matching AGENT_DESIGN.md custom_cv conventions."""
        return self.ss_atom_mask

    @property
    def n_idx(self) -> Tensor:
        """Backbone amide N atom indices ``Long[N_prot]`` (ordered by protein residue)."""
        return self.backbone_ncaco_idx[:, 0]

    @property
    def c_idx(self) -> Tensor:
        """Backbone carbonyl C atom indices ``Long[N_prot]`` (ordered by protein residue)."""
        return self.backbone_ncaco_idx[:, 2]

    @property
    def o_idx(self) -> Tensor:
        """Backbone carbonyl O atom indices ``Long[N_prot]`` (ordered by protein residue)."""
        return self.backbone_ncaco_idx[:, 3]

    @property
    def num_atoms(self) -> int:
        return int(self.atom_pad_mask.shape[0])

    @property
    def num_protein_residues(self) -> int:
        return int(self.ca_idx.shape[0])

    @property
    def device(self) -> torch.device:
        return self.atom_pad_mask.device

    def to(self, device: torch.device | str) -> ProteinContext:
        """Return a copy of this context with all index/mask tensors moved to ``device``."""
        dev = torch.device(device)

        def _mv(t: Optional[Tensor]) -> Optional[Tensor]:
            return t.to(dev) if t is not None else None

        return ProteinContext(
            atom_pad_mask=self.atom_pad_mask.to(dev),
            protein_atom_mask=self.protein_atom_mask.to(dev),
            lig_atom_mask=self.lig_atom_mask.to(dev),
            ca_idx=self.ca_idx.to(dev),
            cb_idx=self.cb_idx.to(dev),
            backbone_ncaco_idx=self.backbone_ncaco_idx.to(dev),
            lig_idx=self.lig_idx.to(dev),
            atom_chain_id=self.atom_chain_id.to(dev),
            atom_res_id=self.atom_res_id.to(dev),
            ss_atom_mask=self.ss_atom_mask.to(dev),
            ss_res_mask=self.ss_res_mask.to(dev),
            lining_idx=_mv(self.lining_idx),
            ref_coords=_mv(self.ref_coords),
            feats=self.feats,
            prot_res_chain_id=_mv(self.prot_res_chain_id),
            prot_res_id=_mv(self.prot_res_id),
            backbone_valid_mask=_mv(self.backbone_valid_mask),
            ss_codes=list(self.ss_codes),
            atom_names=list(self.atom_names),
            chain_names=list(self.chain_names),
            ref_matched_mask=_mv(self.ref_matched_mask),
            pae_blocks=self.pae_blocks,
            anm_modes=_mv(self.anm_modes),
            geometric_lobes=self.geometric_lobes,
        )

    def residue_atom_mask(
        self,
        residues: Sequence[int],
        chain_id: Optional[int] = None,
    ) -> Tensor:
        """Build a ``Bool[M]`` mask selecting protein atoms in the given 1-based residue IDs."""
        res_set = torch.tensor(list(residues), dtype=torch.long, device=self.device)
        mask = self.protein_atom_mask & torch.isin(self.atom_res_id, res_set)
        if chain_id is not None:
            mask = mask & (self.atom_chain_id == int(chain_id))
        return mask

    def residue_ca_indices(
        self,
        residues: Sequence[int],
        chain_id: Optional[int] = None,
    ) -> Tensor:
        """Return atom indices of CA atoms for the requested 1-based residue IDs."""
        if self.prot_res_id is None:
            prot_res_ids = self.atom_res_id[self.ca_idx]
        else:
            prot_res_ids = self.prot_res_id
        res_set = torch.tensor(list(residues), dtype=torch.long, device=self.device)
        sel = torch.isin(prot_res_ids, res_set)
        if chain_id is not None:
            prot_chains = (
                self.prot_res_chain_id
                if self.prot_res_chain_id is not None
                else self.atom_chain_id[self.ca_idx]
            )
            sel = sel & (prot_chains == int(chain_id))
        return self.ca_idx[sel]

    def residue_cb_indices(
        self,
        residues: Sequence[int],
        chain_id: Optional[int] = None,
    ) -> Tensor:
        """Return atom indices of CB (Gly -> CA) atoms for the requested 1-based residue IDs."""
        if self.prot_res_id is None:
            prot_res_ids = self.atom_res_id[self.ca_idx]
        else:
            prot_res_ids = self.prot_res_id
        res_set = torch.tensor(list(residues), dtype=torch.long, device=self.device)
        sel = torch.isin(prot_res_ids, res_set)
        if chain_id is not None:
            prot_chains = (
                self.prot_res_chain_id
                if self.prot_res_chain_id is not None
                else self.atom_chain_id[self.ca_idx]
            )
            sel = sel & (prot_chains == int(chain_id))
        return self.cb_idx[sel]

    def residue_backbone_indices(
        self,
        residues: Sequence[int],
        atom: str = "CA",
        chain_id: Optional[int] = None,
    ) -> Tensor:
        """Return backbone atom indices (``'N'``, ``'CA'``, ``'C'``, or ``'O'``) for requested 1-based residue IDs."""
        col_map = {"N": 0, "CA": 1, "C": 2, "O": 3}
        key = atom.strip().upper()
        if key not in col_map:
            msg = f"Unsupported backbone atom '{atom}'; expected one of {tuple(col_map.keys())}."
            raise ValueError(msg)
        if self.prot_res_id is None:
            prot_res_ids = self.atom_res_id[self.ca_idx]
        else:
            prot_res_ids = self.prot_res_id
        res_set = torch.tensor(list(residues), dtype=torch.long, device=self.device)
        sel = torch.isin(prot_res_ids, res_set)
        if chain_id is not None:
            prot_chains = (
                self.prot_res_chain_id
                if self.prot_res_chain_id is not None
                else self.atom_chain_id[self.ca_idx]
            )
            sel = sel & (prot_chains == int(chain_id))
        return self.backbone_ncaco_idx[sel, col_map[key]]


def build_protein_context(
    feats: dict[str, Any],
    ref_coords: Optional[Tensor] = None,
    structure: Optional[Any] = None,
    ref_cif_path: Optional[str | Path] = None,
    lining_cutoff: float = 5.0,
) -> ProteinContext:
    """Build a ``ProteinContext`` directly from Boltz-2 ``feats`` and optional reference structure.

    Parameters
    ----------
    feats : dict[str, Any]
        Boltz-2 feature dictionary (batched ``[1, ...]`` or unbatched ``[...]``).
    ref_coords : Tensor, optional
        Reference coordinates ``[M, 3]`` or ``[1, M, 3]`` aligned to ``atom_pad_mask``.
    structure : StructureV2, optional
        Optional Boltz-2 ``StructureV2`` object for exact chain name lookup.
    ref_cif_path : str or Path, optional
        Optional external mmCIF/PDB reference path (loaded with strict name matching).
    lining_cutoff : float
        Distance cutoff in Angstroms around ligand atoms to define ``lining_idx``.
    """
    atom_pad_mask = _squeeze_batch_dim(feats["atom_pad_mask"], 1).bool()
    device = atom_pad_mask.device
    M = int(atom_pad_mask.shape[0])

    token_pad_mask = _squeeze_batch_dim(feats["token_pad_mask"], 1).bool()
    atom_to_token_oh = _squeeze_batch_dim(feats["atom_to_token"], 2)  # [M, N_tok]
    atom_token_idx = atom_to_token_oh.argmax(dim=-1).long()  # [M]

    mol_type = _squeeze_batch_dim(feats["mol_type"], 1).long()  # [N_tok]
    asym_id = _squeeze_batch_dim(feats["asym_id"], 1).long()  # [N_tok]
    residue_index = _squeeze_batch_dim(feats["residue_index"], 1).long()  # [N_tok]

    atom_mol_type = mol_type[atom_token_idx]
    protein_atom_mask = atom_pad_mask & (atom_mol_type == const.chain_type_ids["PROTEIN"])
    lig_atom_mask = atom_pad_mask & (atom_mol_type == const.chain_type_ids["NONPOLYMER"])

    atom_chain_id = torch.where(
        atom_pad_mask, asym_id[atom_token_idx], torch.full((M,), -1, device=device, dtype=torch.long)
    )
    # Boltz-2 residue_index is 0-based within chain; convert to 1-based for ProteinContext
    atom_res_id = torch.where(
        atom_pad_mask,
        residue_index[atom_token_idx] + 1,
        torch.zeros(M, device=device, dtype=torch.long),
    )

    # Decode atom names
    if "ref_atom_name_chars" in feats:
        ref_chars = _squeeze_batch_dim(feats["ref_atom_name_chars"], 3)
        atom_names = decode_atom_names_from_feats(ref_chars)
    elif structure is not None:
        valid_names = [str(a["name"]).strip() for a in structure.atoms]
        atom_names = valid_names + [""] * max(0, M - len(valid_names))
    else:
        atom_names = [""] * M

    # Chain names for CIF matching
    if structure is not None:
        max_cid = int(asym_id[token_pad_mask].max().item()) if token_pad_mask.any() else 0
        chain_names = [chr(65 + i) if i < 26 else f"C{i}" for i in range(max_cid + 1)]
        for ch in structure.chains:
            cid = int(ch["asym_id"])
            if 0 <= cid < len(chain_names):
                chain_names[cid] = str(ch["name"]).strip()
    else:
        max_cid = int(asym_id[token_pad_mask].max().item()) if token_pad_mask.any() else 0
        chain_names = [chr(65 + i) if i < 26 else f"C{i}" for i in range(max_cid + 1)]

    # Identify protein tokens (each standard protein residue is 1 token)
    prot_token_mask = token_pad_mask & (mol_type == const.chain_type_ids["PROTEIN"])
    prot_token_indices = torch.where(prot_token_mask)[0]
    N_prot = int(prot_token_indices.numel())

    # Extract CA (center) and CB/Gly-CA (rep) atom indices per protein token
    if "token_to_center_atom" in feats:
        t2c = _squeeze_batch_dim(feats["token_to_center_atom"], 2)  # [N_tok, M]
        ca_idx = t2c[prot_token_indices].argmax(dim=-1).long()
    else:
        ca_idx = torch.zeros(N_prot, device=device, dtype=torch.long)

    if "token_to_rep_atom" in feats:
        t2r = _squeeze_batch_dim(feats["token_to_rep_atom"], 2)  # [N_tok, M]
        cb_idx = t2r[prot_token_indices].argmax(dim=-1).long()
    else:
        cb_idx = ca_idx.clone()

    # Extract backbone (N, CA, C, O) atom indices per protein residue
    # Boltz-2 atom_backbone_feat encodes: 0=other, 1=N, 2=CA, 3=C, 4=O
    backbone_ncaco_idx = torch.full((N_prot, 4), -1, device=device, dtype=torch.long)
    backbone_valid_mask = torch.zeros(N_prot, device=device, dtype=torch.bool)

    bb_codes: Optional[np.ndarray] = None
    if "atom_backbone_feat" in feats:
        bb_oh = _squeeze_batch_dim(feats["atom_backbone_feat"], 2)  # [M, C]
        bb_codes = bb_oh.argmax(dim=-1).detach().cpu().numpy()

    atom_tok_np = atom_token_idx.detach().cpu().numpy()
    pad_np = atom_pad_mask.detach().cpu().numpy()
    prot_tok_np = prot_token_indices.detach().cpu().numpy()

    # Group valid atom indices by token for O(M) lookup
    tok_to_atoms: dict[int, list[int]] = {}
    for a_i in range(M):
        if pad_np[a_i]:
            t_i = int(atom_tok_np[a_i])
            tok_to_atoms.setdefault(t_i, []).append(a_i)

    bb_name_to_slot = {"N": 0, "CA": 1, "C": 2, "O": 3}
    ncaco_np = np.full((N_prot, 4), -1, dtype=np.int64)
    valid_bb_np = np.zeros(N_prot, dtype=bool)
    ca_fallback_np = ca_idx.detach().cpu().numpy()

    for r_i, t_i in enumerate(prot_tok_np):
        atoms_in_tok = tok_to_atoms.get(int(t_i), [])
        for a_i in atoms_in_tok:
            slot = -1
            if bb_codes is not None and 1 <= bb_codes[a_i] <= 4:
                slot = int(bb_codes[a_i]) - 1
            elif a_i < len(atom_names) and atom_names[a_i] in bb_name_to_slot:
                slot = bb_name_to_slot[atom_names[a_i]]
            if slot >= 0 and ncaco_np[r_i, slot] == -1:
                ncaco_np[r_i, slot] = a_i
        if np.all(ncaco_np[r_i] >= 0):
            valid_bb_np[r_i] = True
        else:
            # Fill missing entries safely with CA index to avoid invalid indexing,
            # while marking backbone_valid_mask[r_i] = False
            fallback = int(ca_fallback_np[r_i]) if r_i < len(ca_fallback_np) else 0
            ncaco_np[r_i] = np.where(ncaco_np[r_i] >= 0, ncaco_np[r_i], fallback)

    backbone_ncaco_idx = torch.from_numpy(ncaco_np).to(device=device)
    backbone_valid_mask = torch.from_numpy(valid_bb_np).to(device=device)

    # If token_to_center_atom wasn't provided, populate ca_idx from backbone CA
    if "token_to_center_atom" not in feats and N_prot > 0:
        ca_idx = backbone_ncaco_idx[:, 1].clone()
        if "token_to_rep_atom" not in feats:
            cb_idx = ca_idx.clone()

    prot_res_chain_id = asym_id[prot_token_indices]
    prot_res_id = residue_index[prot_token_indices] + 1
    lig_idx = torch.where(lig_atom_mask)[0].long()

    # Load or normalize ref_coords
    ref_matched_mask: Optional[Tensor] = None
    resolved_ref: Optional[Tensor] = None
    if ref_coords is not None:
        resolved_ref = _squeeze_batch_dim(ref_coords, 2).to(device=device, dtype=torch.float32)
        ref_matched_mask = atom_pad_mask.clone()
    elif ref_cif_path is not None:
        resolved_ref, ref_matched_mask = load_ref_coords_from_cif(
            cif_path=ref_cif_path,
            ctx_chain_names=chain_names,
            atom_chain_id=atom_chain_id,
            atom_res_id=atom_res_id,
            atom_names=atom_names,
            atom_pad_mask=atom_pad_mask,
            device=device,
        )

    # Compute DSSP secondary structure mask if reference coords are available
    ss_res_mask = torch.zeros(N_prot, device=device, dtype=torch.bool)
    ss_atom_mask = torch.zeros(M, device=device, dtype=torch.bool)
    ss_codes: list[str] = ["C"] * N_prot

    if resolved_ref is not None and N_prot > 0:
        ncaco_coords = resolved_ref[backbone_ncaco_idx]  # [N_prot, 4, 3]
        eff_valid = backbone_valid_mask
        if ref_matched_mask is not None:
            eff_valid = eff_valid & ref_matched_mask[backbone_ncaco_idx].all(dim=-1)
        ss_res_mask, ss_codes = compute_dssp_ss_mask(
            ncaco_coords=ncaco_coords,
            chain_ids=prot_res_chain_id,
            valid_mask=eff_valid,
        )
        # Map residue-level SS mask back to all atoms belonging to structured protein tokens
        tok_is_ss = torch.zeros(int(token_pad_mask.shape[0]), device=device, dtype=torch.bool)
        tok_is_ss[prot_token_indices] = ss_res_mask
        ss_atom_mask = protein_atom_mask & tok_is_ss[atom_token_idx]

    # Compute pocket lining CB indices (protein residues within lining_cutoff of ligand)
    lining_idx: Optional[Tensor] = None
    if resolved_ref is not None and lig_idx.numel() > 0 and N_prot > 0:
        lig_xyz = resolved_ref[lig_idx]  # [N_lig, 3]
        prot_atom_indices = torch.where(protein_atom_mask)[0]
        if prot_atom_indices.numel() > 0:
            prot_xyz = resolved_ref[prot_atom_indices]  # [N_prot_atoms, 3]
            dists = torch.cdist(prot_xyz, lig_xyz)  # [N_prot_atoms, N_lig]
            min_dists = dists.min(dim=-1).values
            near_atoms = prot_atom_indices[min_dists <= float(lining_cutoff)]
            if near_atoms.numel() > 0:
                near_tokens = torch.unique(atom_token_idx[near_atoms])
                prot_near_mask = torch.isin(prot_token_indices, near_tokens)
                lining_cb = cb_idx[prot_near_mask]
                if lining_cb.numel() > 0:
                    lining_idx = lining_cb.long()

    return ProteinContext(
        atom_pad_mask=atom_pad_mask,
        protein_atom_mask=protein_atom_mask,
        lig_atom_mask=lig_atom_mask,
        ca_idx=ca_idx,
        cb_idx=cb_idx,
        backbone_ncaco_idx=backbone_ncaco_idx,
        lig_idx=lig_idx,
        atom_chain_id=atom_chain_id,
        atom_res_id=atom_res_id,
        ss_atom_mask=ss_atom_mask,
        ss_res_mask=ss_res_mask,
        lining_idx=lining_idx,
        ref_coords=resolved_ref,
        feats=feats,
        prot_res_chain_id=prot_res_chain_id,
        prot_res_id=prot_res_id,
        backbone_valid_mask=backbone_valid_mask,
        ss_codes=ss_codes,
        atom_names=atom_names,
        chain_names=chain_names,
        ref_matched_mask=ref_matched_mask,
    )
