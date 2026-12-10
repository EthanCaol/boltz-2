"""Unit tests for ProteinContext, pure-Python DSSP, built-in CVs, and CustomCVWrapper."""

from __future__ import annotations

import math
from pathlib import Path

import gemmi
import numpy as np
import pytest
import torch

from boltz.data import const
from engine.config import CVSpec, PotentialFormSpec, ScheduleSpec
from engine.context import (
    ProteinContext,
    build_protein_context,
    compute_dssp_ss_mask,
)
from engine.cv import (
    CompositePotential,
    CustomCVWrapper,
    DomainDistanceCV,
    LiningSoftContactCV,
    PocketVolumeProxyCV,
    RMSDCollectiveVariable,
    WeightedCVTerm,
    build_potential_from_specs,
)
from engine.schedules import build_schedule


def _nerf_place(a: np.ndarray, b: np.ndarray, c: np.ndarray, bond_len: float, angle_deg: float, dihedral_deg: float) -> np.ndarray:
    """Place atom D given A, B, C using Natural Extension Reference Frame (NeRF)."""
    bc = c - b
    bc_u = bc / np.linalg.norm(bc)
    ab = b - a
    n = np.cross(ab, bc_u)
    n_u = n / np.linalg.norm(n)
    m = np.cross(n_u, bc_u)

    theta = math.radians(180.0 - angle_deg)
    phi = math.radians(dihedral_deg)
    d_local = bond_len * np.array(
        [
            math.cos(theta),
            math.sin(theta) * math.cos(phi),
            math.sin(theta) * math.sin(phi),
        ]
    )
    return c + d_local[0] * bc_u + d_local[1] * m + d_local[2] * n_u


def _build_ideal_backbone(phi_list: list[float], psi_list: list[float]) -> np.ndarray:
    """Generate ideal protein backbone (N, CA, C, O) coordinates [L, 4, 3] from (phi, psi)."""
    L = len(phi_list)
    N = np.zeros((L, 3), dtype=np.float64)
    CA = np.zeros((L, 3), dtype=np.float64)
    C = np.zeros((L, 3), dtype=np.float64)
    O = np.zeros((L, 3), dtype=np.float64)

    # Standard peptide bond geometry
    b_N_CA = 1.458
    b_CA_C = 1.525
    b_C_N = 1.329
    b_C_O = 1.231
    ang_N_CA_C = 111.2
    ang_CA_C_N = 116.2
    ang_C_N_CA = 121.7
    ang_CA_C_O = 120.8

    N[0] = np.array([0.0, 0.0, 0.0])
    CA[0] = np.array([b_N_CA, 0.0, 0.0])
    ang0 = math.radians(180.0 - ang_N_CA_C)
    C[0] = CA[0] + b_CA_C * np.array([math.cos(ang0), math.sin(ang0), 0.0])

    for i in range(L):
        if i > 0:
            N[i] = _nerf_place(N[i - 1], CA[i - 1], C[i - 1], b_C_N, ang_CA_C_N, psi_list[i - 1])
            CA[i] = _nerf_place(CA[i - 1], C[i - 1], N[i], b_N_CA, ang_C_N_CA, 180.0)
            C[i] = _nerf_place(C[i - 1], N[i], CA[i], b_CA_C, ang_N_CA_C, phi_list[i])
        # Place carbonyl O trans to N_{i+1} (dihedral ~ psi + 180 deg)
        O[i] = _nerf_place(N[i], CA[i], C[i], b_C_O, ang_CA_C_O, psi_list[i] + 180.0)

    return np.stack([N, CA, C, O], axis=1)


def _encode_atom_name(name: str) -> list[int]:
    chars = [ord(c) - 32 for c in name.strip()]
    chars = chars[:4] + [0] * max(0, 4 - len(chars))
    return chars


def _make_synthetic_protein_ligand_feats(
    n_prot: int = 16,
    n_lig_atoms: int = 4,
    pad_atoms: int = 6,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Create synthetic Boltz-2-like feats for an alpha-helical protein + ligand + padding."""
    bb = _build_ideal_backbone([-57.0] * n_prot, [-47.0] * n_prot)  # [n_prot, 4, 3]
    # Add CB atom slightly off CA for each residue (5 atoms per residue: N, CA, C, O, CB)
    atoms_per_res = 5
    atom_coords_list = []
    atom_names = []
    atom_to_token = []
    bb_feat_idx = []
    token_to_center = []
    token_to_rep = []

    atom_cursor = 0
    for r in range(n_prot):
        n_xyz, ca_xyz, c_xyz, o_xyz = bb[r]
        bisec = (n_xyz - ca_xyz) + (c_xyz - ca_xyz)
        bisec = bisec / (np.linalg.norm(bisec) + 1e-8)
        cb_xyz = ca_xyz - 1.53 * bisec
        res_xyz = [n_xyz, ca_xyz, c_xyz, o_xyz, cb_xyz]
        res_names = ["N", "CA", "C", "O", "CB"]
        res_bb = [1, 2, 3, 4, 0]
        atom_coords_list.extend(res_xyz)
        atom_names.extend(res_names)
        atom_to_token.extend([r] * atoms_per_res)
        bb_feat_idx.extend(res_bb)
        token_to_center.append(atom_cursor + 1)  # CA
        token_to_rep.append(atom_cursor + 4)  # CB
        atom_cursor += atoms_per_res

    # Place ligand near the center of the helix so lining_idx is non-empty
    helix_center = bb[:, 1, :].mean(axis=0) + np.array([3.5, 0.0, 0.0])
    lig_offsets = np.array(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.7, 1.2, 0.0], [0.7, 0.4, 1.2]]
    )[:n_lig_atoms]
    for l_i in range(n_lig_atoms):
        atom_coords_list.append(helix_center + lig_offsets[l_i])
        atom_names.append(f"C{l_i + 1}")
        tok_id = n_prot + l_i
        atom_to_token.append(tok_id)
        bb_feat_idx.append(0)
        token_to_center.append(atom_cursor)
        token_to_rep.append(atom_cursor)
        atom_cursor += 1

    n_real_atoms = atom_cursor
    M = n_real_atoms + pad_atoms
    N_tok = n_prot + n_lig_atoms

    coords = np.zeros((M, 3), dtype=np.float32)
    coords[:n_real_atoms] = np.asarray(atom_coords_list, dtype=np.float32)
    atom_names_full = atom_names + [""] * pad_atoms

    atom_pad_mask = torch.zeros(M, dtype=torch.float32)
    atom_pad_mask[:n_real_atoms] = 1.0

    token_pad_mask = torch.ones(N_tok, dtype=torch.float32)
    mol_type = torch.tensor(
        [const.chain_type_ids["PROTEIN"]] * n_prot
        + [const.chain_type_ids["NONPOLYMER"]] * n_lig_atoms,
        dtype=torch.long,
    )
    asym_id = torch.tensor([0] * n_prot + [1] * n_lig_atoms, dtype=torch.long)
    residue_index = torch.tensor(list(range(n_prot)) + [0] * n_lig_atoms, dtype=torch.long)

    a2t = torch.zeros((M, N_tok), dtype=torch.float32)
    for i, t in enumerate(atom_to_token):
        a2t[i, t] = 1.0

    t2c = torch.zeros((N_tok, M), dtype=torch.float32)
    t2r = torch.zeros((N_tok, M), dtype=torch.float32)
    for t, (ci, ri) in enumerate(zip(token_to_center, token_to_rep)):
        t2c[t, ci] = 1.0
        t2r[t, ri] = 1.0

    bb_oh = torch.zeros((M, 1 + len(const.protein_backbone_atom_index) + len(const.nucleic_backbone_atom_index)))
    for i, code in enumerate(bb_feat_idx):
        bb_oh[i, code] = 1.0

    char_ids = torch.tensor([_encode_atom_name(nm) for nm in atom_names_full], dtype=torch.long)
    ref_atom_name_chars = torch.nn.functional.one_hot(char_ids, num_classes=64).float()

    feats = {
        "atom_pad_mask": atom_pad_mask.unsqueeze(0),
        "token_pad_mask": token_pad_mask.unsqueeze(0),
        "atom_to_token": a2t.unsqueeze(0),
        "mol_type": mol_type.unsqueeze(0),
        "asym_id": asym_id.unsqueeze(0),
        "residue_index": residue_index.unsqueeze(0),
        "token_to_center_atom": t2c.unsqueeze(0),
        "token_to_rep_atom": t2r.unsqueeze(0),
        "atom_backbone_feat": bb_oh.unsqueeze(0),
        "ref_atom_name_chars": ref_atom_name_chars.unsqueeze(0),
    }
    return feats, torch.from_numpy(coords)


def test_dssp_detects_ideal_alpha_helix():
    bb = _build_ideal_backbone([-57.0] * 14, [-47.0] * 14)
    ss_mask, ss_codes = compute_dssp_ss_mask(bb)
    n_helix = sum(c == "H" for c in ss_codes)
    assert n_helix >= 8, f"Expected alpha-helix detection, got codes: {ss_codes}"
    assert ss_mask.sum().item() == n_helix


def test_dssp_detects_antiparallel_beta_sheet():
    # Two extended beta strands placed antiparallel at ideal H-bonding distance (~4.8 A)
    strand1 = _build_ideal_backbone([-139.0] * 7, [135.0] * 7)
    # Construct antiparallel partner strand by rotating 180 deg around z (in-plane) + translating
    # Align strand1 principal axis along x first for clean placement
    axis = strand1[-1, 1] - strand1[0, 1]
    axis = axis / np.linalg.norm(axis)
    # Use C=O direction of middle residue to determine inter-strand H-bond normal
    co_dir = strand1[3, 3] - strand1[3, 2]
    co_perp = co_dir - np.dot(co_dir, axis) * axis
    co_perp = co_perp / np.linalg.norm(co_perp)
    normal = np.cross(axis, co_perp)
    normal = normal / np.linalg.norm(normal)

    # Rotate 180 deg around `normal` to make antiparallel strand with opposing C=O / N-H directions
    center = strand1[:, 1, :].mean(axis=0)
    R_180 = 2.0 * np.outer(normal, normal) - np.eye(3)
    strand2 = np.einsum("ij,rkj->rki", R_180, strand1 - center) + center + 4.8 * co_perp

    both = np.concatenate([strand1, strand2], axis=0)
    chains = np.array([0] * 7 + [1] * 7, dtype=np.int64)
    ss_mask, ss_codes = compute_dssp_ss_mask(both, chain_ids=chains)
    n_sheet = sum(c == "E" for c in ss_codes)
    assert n_sheet >= 4, f"Expected beta-sheet detection, got codes: {ss_codes}"
    assert ss_mask.sum().item() == n_sheet


def test_context_and_all_builtin_cvs_differentiable():
    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=16, n_lig_atoms=4, pad_atoms=6)
    ctx = build_protein_context(feats, ref_coords=ref_coords, lining_cutoff=6.0)

    assert ctx.num_atoms == 16 * 5 + 4 + 6
    assert ctx.num_protein_residues == 16
    assert ctx.lig_idx.numel() == 4
    assert ctx.ss_res_mask.sum().item() >= 8
    assert ctx.ss_atom_mask.sum().item() >= 8 * 5
    assert ctx.lining_idx is not None and ctx.lining_idx.numel() >= 2

    g = torch.Generator().manual_seed(0)
    B = 3
    coords = ref_coords.unsqueeze(0).repeat(B, 1, 1) + 0.3 * torch.randn(
        (B, ctx.num_atoms, 3), generator=g
    )
    coords.requires_grad_(True)

    cvs = [
        RMSDCollectiveVariable(name="rmsd_ss", structured_only=True),
        RMSDCollectiveVariable(
            name="rmsd_coreshell",
            subset_residues=[10, 11, 12, 13],
            align_residues=[2, 3, 4, 5, 6],
            include_ligand=True,
            ligand_weight=2.0,
        ),
        DomainDistanceCV(
            name="dom_dist",
            group_a_residues=[2, 3, 4, 5],
            group_b_residues=[11, 12, 13, 14],
        ),
        PocketVolumeProxyCV(name="pocket_rg", metric="rg", center_mode="ligand"),
        PocketVolumeProxyCV(name="pocket_rad", metric="mean_radius", center_mode="lining"),
        LiningSoftContactCV(name="lining_contacts", r0=8.0, sigma=1.0),
    ]

    for cv in cvs:
        val = cv.compute(coords, ref_coords, ctx)
        assert val.shape == (B,), f"{cv.name} wrong shape {val.shape}"
        assert torch.isfinite(val).all(), f"{cv.name} produced non-finite values"
        grad = torch.autograd.grad(val.sum(), coords, retain_graph=True)[0]
        assert torch.isfinite(grad).all(), f"{cv.name} produced non-finite grad"
        assert grad.abs().sum().item() > 0.0, f"{cv.name} produced zero grad"


def test_custom_cv_wrapper_and_composite_potential():
    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=12, n_lig_atoms=3, pad_atoms=4)
    ctx = build_protein_context(feats, ref_coords=ref_coords, lining_cutoff=6.0)

    def end_to_end_ca_dist(coords: torch.Tensor, _ref: torch.Tensor, c: ProteinContext) -> torch.Tensor:
        p0 = coords[:, c.ca_idx[0], :]
        p1 = coords[:, c.ca_idx[-1], :]
        return torch.sqrt(((p1 - p0) ** 2).sum(dim=-1) + 1e-8)

    custom_cv = CustomCVWrapper(name="end_to_end", fn=end_to_end_ca_dist)
    B = 2
    coords = ref_coords.unsqueeze(0).repeat(B, 1, 1) + 0.1 * torch.randn(B, ctx.num_atoms, 3)
    report = custom_cv.validate(coords, ref_coords, ctx)
    assert report["shape"] == (B,)
    assert report["grad_norm"] > 0.0

    # Bad custom CV (detached) must fail validation
    bad_cv = CustomCVWrapper(
        name="bad_detached",
        fn=lambda x, _r, _c: torch.zeros(x.shape[0], device=x.device),
    )
    with pytest.raises(ValueError, match="detached"):
        bad_cv.validate(coords, ref_coords, ctx)

    # CompositePotential combining built-in + custom + schedule
    specs = [
        CVSpec(
            name="rmsd_ss",
            cv_type="rmsd",
            params={"structured_only": True},
            potential=PotentialFormSpec(kind="harmonic", beta=3.0),
            weight=1.0,
            weight_schedule=ScheduleSpec(kind="linear", start=1.0, end=0.2),
        ),
        CVSpec(
            name="pocket_push",
            cv_type="pocket_volume_proxy",
            params={"metric": "rg"},
            potential=PotentialFormSpec(kind="linear_push", sign=1.0),
            weight=0.5,
        ),
    ]
    pot = build_potential_from_specs(specs)
    pot.terms.append(
        WeightedCVTerm(
            cv=custom_cv,
            potential_form=PotentialFormSpec(kind="flat_bottom", low=10.0, high=20.0),
            weight_schedule=build_schedule("constant", scale=0.3),
        )
    )
    coords_req = coords.clone().requires_grad_(True)
    energy, cv_vals = pot.evaluate(coords_req, ctx, steering_t=0.8)
    assert energy.shape == (B,)
    assert set(cv_vals.keys()) == {"rmsd_ss", "pocket_push", "end_to_end"}
    grad = torch.autograd.grad(energy.sum(), coords_req)[0]
    assert torch.isfinite(grad).all()


def test_zero_misalignment_cif_loading(tmp_path: Path):
    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=8, n_lig_atoms=2, pad_atoms=4)
    ctx_mem = build_protein_context(feats, ref_coords=ref_coords)

    # Write a gemmi mmCIF with reversed residue order and one missing atom to verify exact name matching
    st = gemmi.Structure()
    st.name = "test"
    model = gemmi.Model("1")
    chain_a = gemmi.Chain("A")
    for r in reversed(range(8)):
        res = gemmi.Residue()
        res.name = "ALA"
        res.seqid = gemmi.SeqId(str(r + 1))
        for a_offset, aname in enumerate(["N", "CA", "C", "O", "CB"]):
            if r == 3 and aname == "CB":
                continue  # intentionally omit one atom
            atom = gemmi.Atom()
            atom.name = aname
            atom.element = gemmi.Element(aname[0])
            xyz = ref_coords[r * 5 + a_offset].numpy()
            atom.pos = gemmi.Position(float(xyz[0]), float(xyz[1]), float(xyz[2]))
            res.add_atom(atom)
        chain_a.add_residue(res)
    model.add_chain(chain_a)

    chain_b = gemmi.Chain("B")
    lig_res = gemmi.Residue()
    lig_res.name = "LIG"
    lig_res.seqid = gemmi.SeqId("1")
    for l_i in range(2):
        atom = gemmi.Atom()
        atom.name = f"C{l_i + 1}"
        atom.element = gemmi.Element("C")
        xyz = ref_coords[8 * 5 + l_i].numpy()
        atom.pos = gemmi.Position(float(xyz[0]), float(xyz[1]), float(xyz[2]))
        lig_res.add_atom(atom)
    chain_b.add_residue(lig_res)
    model.add_chain(chain_b)
    st.add_model(model)

    cif_path = tmp_path / "ref.cif"
    st.make_mmcif_document().write_file(str(cif_path))

    ctx_cif = build_protein_context(feats, ref_cif_path=cif_path)
    assert ctx_cif.ref_coords is not None
    assert ctx_cif.ref_matched_mask is not None
    missing_idx = 3 * 5 + 4  # res 4 CB
    assert not ctx_cif.ref_matched_mask[missing_idx].item()
    assert not ctx_cif.ref_matched_mask[-4:].any().item()  # padded atoms unmatched

    matched = ctx_cif.ref_matched_mask
    assert matched.sum().item() == 8 * 5 + 2 - 1
    max_err = (ctx_cif.ref_coords[matched] - ctx_mem.ref_coords[matched]).abs().max().item()
    assert max_err < 1e-3
