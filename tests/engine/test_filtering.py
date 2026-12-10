"""Unit tests for pure-PyTorch/NumPy physical quality and pLDDT filtering."""

from __future__ import annotations

import torch

from engine.context import build_protein_context
from engine.filtering import FilterConfig, evaluate_physical_filters
from tests.engine.test_cv_and_context import _make_synthetic_protein_ligand_feats


def test_healthy_structure_passes_filters():
    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=14, n_lig_atoms=3, pad_atoms=4)
    # Move ligand slightly further so it doesn't clash with helix atoms
    ref_coords[14 * 5 : 14 * 5 + 3] += torch.tensor([4.0, 0.0, 0.0])
    ctx = build_protein_context(feats, ref_coords=ref_coords)

    plddt = torch.full((2, 14), 0.90)
    ref_plddt = torch.full((14,), 0.92)
    coords = ref_coords.unsqueeze(0).repeat(2, 1, 1)

    report = evaluate_physical_filters(coords, ctx, plddt=plddt, ref_plddt=ref_plddt)
    assert report["pass_rate"] == 1.0
    assert report["num_passed"] == 2
    for item in report["per_sample"]:
        assert item["passed"]
        assert item["ca_breaks"] == 0
        assert item["cn_violations"] == 0
        assert item["num_clashes"] == 0
        assert item["plddt_ok"]


def test_detects_chain_break_cn_violation_clash_and_plddt_drop():
    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=14, n_lig_atoms=3, pad_atoms=4)
    ref_coords[14 * 5 : 14 * 5 + 3] += torch.tensor([4.0, 0.0, 0.0])
    ctx = build_protein_context(feats, ref_coords=ref_coords)

    # Sample 0: healthy
    s0 = ref_coords.clone()

    # Sample 1: CA-CA chain break + C-N break between residue 5 and 6
    s1 = ref_coords.clone()
    s1[6 * 5 : 14 * 5] += torch.tensor([6.0, 0.0, 0.0])

    # Sample 2: severe steric clash (move ligand atom on top of residue 2 CB)
    s2 = ref_coords.clone()
    s2[14 * 5] = s2[2 * 5 + 4] + torch.tensor([0.3, 0.0, 0.0])

    # Sample 3: healthy geometry, but local 10-residue pLDDT collapse
    s3 = ref_coords.clone()

    coords = torch.stack([s0, s1, s2, s3], dim=0)
    ref_plddt = torch.full((14,), 0.92)
    plddt = torch.full((4, 14), 0.90)
    plddt[3, 2:12] = 0.60  # drop of 0.32 > max_plddt_window_drop=0.15

    report = evaluate_physical_filters(
        coords,
        ctx,
        plddt=plddt,
        ref_plddt=ref_plddt,
        config=FilterConfig(max_plddt_window_drop=0.15),
    )

    assert report["pass_mask"] == [True, False, False, False]
    assert report["num_passed"] == 1
    assert report["per_sample"][1]["ca_breaks"] >= 1
    assert report["per_sample"][1]["cn_violations"] >= 1
    assert report["per_sample"][2]["num_clashes"] >= 1
    assert not report["per_sample"][3]["plddt_ok"]
    assert report["per_sample"][3]["max_plddt_window_drop"] > 0.25
