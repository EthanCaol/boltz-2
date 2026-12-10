"""Unit tests for benchmarks/plotting.py (RMSD and distance-matrix PCA plotting)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from benchmarks.plotting import (
    ReferenceStructure,
    load_ensemble_from_npz,
    plot_rmsd_and_pca,
)


def test_plot_rmsd_and_pca_on_synthetic_linear_pathway(tmp_path: Path):
    rng = np.random.default_rng(42)
    L = 30
    seq = "A" * L

    # Build two distinct reference states separated by ~4.0 A along a hinge bend
    t = np.linspace(0, 3 * np.pi, L)
    apo_ca = np.stack([3.0 * np.cos(t), 3.0 * np.sin(t), np.linspace(0, 40.0, L)], axis=-1)
    holo_ca = apo_ca.copy()
    holo_ca[15:, 0] += 8.0  # hinge displacement on C-terminal half

    ref_apo = ReferenceStructure(name="apo_ref", ca_coords=apo_ca, sequence=seq, chain_id="A")
    ref_holo = ReferenceStructure(name="holo_ref", ca_coords=holo_ca, sequence=seq, chain_id="A")

    # Synthesize smooth transition across beta = [0.0, 2.0, 4.0]
    samples, betas = [], []
    for beta, frac in [(0.0, 0.05), (2.0, 0.50), (4.0, 0.95)]:
        for _ in range(5):
            coord = (1.0 - frac) * apo_ca + frac * holo_ca + rng.normal(0, 0.15, size=apo_ca.shape)
            samples.append(coord)
            betas.append(beta)

    sample_ca = np.stack(samples, axis=0).astype(np.float32)
    sample_betas = np.asarray(betas, dtype=np.float32)

    # Verify NPZ round-trip
    npz_path = tmp_path / "ens.npz"
    np.savez_compressed(npz_path, sample_ca=sample_ca, sample_betas=sample_betas, ref_ca=apo_ca)
    loaded_ca, loaded_betas, loaded_ref = load_ensemble_from_npz(npz_path)
    assert loaded_ca.shape == (15, L, 3)
    assert loaded_ref is not None

    summary = plot_rmsd_and_pca(
        sample_ca=loaded_ca,
        sample_betas=loaded_betas,
        sample_seq=seq,
        refs=[ref_apo, ref_holo],
        out_dir=tmp_path / "plots",
        system_id="SYNTH",
        default_ref_ca=loaded_ref,
    )

    rmsd_png = Path(summary["rmsd"]["plot_path"])
    pca_png = Path(summary["pca"]["plot_path"])
    assert rmsd_png.exists() and rmsd_png.stat().st_size > 1000
    assert pca_png.exists() and pca_png.stat().st_size > 1000
    # Verify monotonic progression from apo toward holo
    assert summary["rmsd"]["by_beta"]["4"]["rmsd_y_mean"] < summary["rmsd"]["by_beta"]["0"]["rmsd_y_mean"]
    assert summary["pca"]["pc1_var_pct"] > 70.0


def _write_minimal_ca_cif(path: Path, ca_coords: np.ndarray, chain_id: str = "A") -> None:
    lines = [
        "data_test",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    for i, (x, y, z) in enumerate(ca_coords, start=1):
        lines.append(
            f"ATOM {i} C CA . ALA {chain_id} 1 {i} ? {x:.3f} {y:.3f} {z:.3f} 1.00 20.00 {i} ALA {chain_id} CA 1"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_evaluate_two_state_ensembles_synthetic(tmp_path: Path):
    from benchmarks.evaluate_conformations import evaluate_two_state_ensembles

    rng = np.random.default_rng(7)
    L = 24
    seq = "A" * L
    t = np.linspace(0, 2 * np.pi, L)
    s1 = np.stack([3.0 * np.cos(t), 3.0 * np.sin(t), np.linspace(0, 32.0, L)], axis=-1)
    s2 = s1.copy()
    s2[12:, 0] += 7.0

    c1 = tmp_path / "state1.cif"
    c2 = tmp_path / "state2.cif"
    _write_minimal_ca_cif(c1, s1, chain_id="A")
    _write_minimal_ca_cif(c2, s2, chain_id="A")

    samples = np.stack(
        [0.9 * s1 + 0.1 * s2 + rng.normal(0, 0.1, s1.shape) for _ in range(3)]
        + [0.1 * s1 + 0.9 * s2 + rng.normal(0, 0.1, s1.shape) for _ in range(3)],
        axis=0,
    ).astype(np.float32)
    betas = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)

    summary = evaluate_two_state_ensembles(
        ensembles=[("LLM R1: rocker_cv", samples, betas, 1.0)],
        ref_ca=s1.astype(np.float32),
        sample_seq=seq,
        state1_cif=c1,
        state1_chain="A",
        state1_label="IF",
        state2_cif=c2,
        state2_chain="A",
        state2_label="OF",
        out_dir=tmp_path / "out_two_state",
        title_prefix="SYNTH_MFS",
    )
    assert summary["alt_state"] == "OF"
    assert summary["exp_rmsd"] > 1.5
    assert summary["methods"][0]["alt_min"] < 0.5
    assert Path(summary["plot_path"]).exists()


def test_aggregate_leaderboard_extract_standard_record():
    from benchmarks.aggregate_leaderboard import _extract_standard_record

    dummy_summary = {
        "exp_global_rmsd": 2.0,
        "exp_pocket_rmsd": 2.5,
        "alt_state": "Apo (1abc_A)",
        "methods": [
            {"method": "Unguided Boltz-2", "global_alt_min": 1.2, "pocket_alt_min": 1.5, "pass_rate": 0.9},
            {"method": "Default RMSD (SS)", "global_alt_min": 1.1, "pocket_alt_min": 1.3, "pass_rate": 0.85},
            {"method": "Ref lining_contact", "global_alt_min": 1.0, "pocket_alt_min": 1.2, "pass_rate": 0.95},
            {"method": "LLM R1: good_cv", "global_alt_min": 0.6, "pocket_alt_min": 0.5, "pass_rate": 0.95},
            {"method": "LLM R2: collapsed_cv", "global_alt_min": 0.3, "pocket_alt_min": 0.2, "pass_rate": 0.20},
        ],
    }
    rec = _extract_standard_record("MOCK_SYS", dummy_summary)
    # Must prefer physically valid LLM R1 (pass_rate >= 0.70) over collapsed R2
    assert rec["llm_agent"]["name"] == "LLM R1: good_cv"
    assert rec["llm_agent"]["global_alt_min"] == 0.6
    assert rec["llm_agent"]["pocket_alt_min"] == 0.5
