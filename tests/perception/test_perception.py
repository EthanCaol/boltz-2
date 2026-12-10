"""Unit tests for perception/ ([Input]): ANM, pocket geometry, static anatomy, and ensemble diagnostics."""

from __future__ import annotations

import numpy as np
import torch

from engine.config import SamplingResult
from engine.context import build_protein_context
from perception.anatomy import analyze_static_anatomy
from perception.anm import compute_anm_modes
from perception.ensemble import diagnose_ensemble
from perception.pocket import analyze_pocket_environment, compute_shrake_rupley_sasa, ray_cast_pocket
from tests.engine.test_cv_and_context import _make_synthetic_protein_ligand_feats


def _make_two_domain_dumbbell_ca(n_per_dom: int = 25, gap: float = 16.0) -> np.ndarray:
    """Create two compact globular domains connected by a flexible linker."""
    rng = np.random.default_rng(7)
    # Domain 1 centered near (0, 0, 0)
    t1 = np.linspace(0, 4 * np.pi, n_per_dom)
    dom1 = np.stack([4.5 * np.cos(t1), 4.5 * np.sin(t1), np.linspace(-6.0, 6.0, n_per_dom)], axis=-1)
    dom1 += rng.normal(0, 0.3, size=dom1.shape)

    # Linker of 4 residues bridging along +x
    linker = np.stack([np.linspace(4.5, gap - 4.5, 4), np.zeros(4), np.zeros(4)], axis=-1)

    # Domain 2 centered near (gap, 0, 0)
    t2 = np.linspace(0, 4 * np.pi, n_per_dom)
    dom2 = np.stack([gap + 4.5 * np.cos(t2), 4.5 * np.sin(t2), np.linspace(-6.0, 6.0, n_per_dom)], axis=-1)
    dom2 += rng.normal(0, 0.3, size=dom2.shape)
    return np.concatenate([dom1, linker, dom2], axis=0)


def test_anm_detects_collective_hinge_motion():
    ca = _make_two_domain_dumbbell_ca(n_per_dom=25, gap=14.0)
    res = compute_anm_modes(ca, n_modes=5, cutoff=15.0)
    assert res.modes.shape == (5, len(ca), 3)
    assert len(res.eigenvalues) == 5
    assert np.all(res.eigenvalues > 1e-5)
    assert len(res.mode_summaries) == 5
    # Slowest mode of a two-domain dumbbell should have substantial collectivity
    assert res.mode_summaries[0].collectivity > 0.30
    assert res.dominant_motion_class in ("domain_hinge", "cavity_breathing")


def test_ray_cast_buried_vs_open_pocket_and_sasa():
    # Buried shell: sphere of 80 atoms surrounding origin at radius 4.5 A
    idx = np.arange(80, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / 80.0)
    theta = np.pi * (1.0 + 5.0**0.5) * idx
    shell = 4.5 * np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=-1)
    res_ids = np.arange(1, 81, dtype=np.int64)

    rc_buried = ray_cast_pocket(np.zeros(3), shell, res_ids, n_rays=128, max_ray_distance=15.0)
    assert rc_buried["burial_fraction"] > 0.85
    assert rc_buried["openness_score"] < 0.15

    # Open half-shell: keep only z > 0 hemisphere
    hemi = shell[shell[:, 2] > 0.5]
    hemi_ids = res_ids[shell[:, 2] > 0.5]
    rc_open = ray_cast_pocket(np.zeros(3), hemi, hemi_ids, n_rays=128, max_ray_distance=15.0)
    assert rc_open["burial_fraction"] < rc_buried["burial_fraction"] - 0.30

    # Shrake-Rupley SASA is strictly positive and smaller for buried atom than isolated atom
    sasa_iso = compute_shrake_rupley_sasa(np.array([[0.0, 0.0, 0.0]]), np.array([0]))
    pts_with_center = np.vstack([np.zeros((1, 3)), shell * 0.65])
    sasa_crowded = compute_shrake_rupley_sasa(pts_with_center, np.array([0]))
    assert sasa_iso > 100.0
    assert sasa_crowded < sasa_iso


def test_static_anatomy_domains_pae_pocket_and_ctx_enrichment():
    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=50, n_lig_atoms=4, pad_atoms=4)
    ctx = build_protein_context(feats, ref_coords=ref_coords, lining_cutoff=8.0)

    # Synthetic PAE matrix with 2 clear rigid domains (1..25 and 26..50) and high inter-domain PAE=18 A
    N_tok = 54
    pae = np.full((N_tok, N_tok), 18.0, dtype=np.float32)
    pae[:25, :25] = 2.0
    pae[25:50, 25:50] = 2.0
    np.fill_diagonal(pae, 0.0)

    plddt = np.full(N_tok, 0.92, dtype=np.float32)
    plddt[22:28] = 0.55  # flexible hinge linker

    conf = {
        "plddt": torch.from_numpy(plddt).unsqueeze(0),
        "pae": torch.from_numpy(pae).unsqueeze(0),
        "complex_plddt": torch.tensor([0.89]),
        "iptm": torch.tensor([0.81]),
    }
    affinity = {"affinity_pred_value": 1.25, "affinity_probability_binary": 0.78}

    report, anm_res = analyze_static_anatomy(
        ctx=ctx,
        target_id="SYNTH_2DOM",
        confidence=conf,
        affinity=affinity,
        enrich_ctx=True,
    )

    assert len(report.domains) == 2
    assert len(report.pae_blocks) == 1
    assert report.pae_blocks[0]["mean_pae"] > 15.0
    assert len(report.flexible_loop_regions) >= 1
    assert report.affinity_baseline == affinity
    assert ctx.pae_blocks is not None and len(ctx.pae_blocks) == 1
    assert ctx.anm_modes is not None and ctx.anm_modes.shape[1] == 50
    assert ctx.ss_mask.shape == ctx.ss_atom_mask.shape
    md = report.to_markdown()
    assert "SYNTH_2DOM" in md and "ANM Collective Dynamics" in md


def test_ensemble_diagnostics_rmsf_pca_and_flags():
    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=20, n_lig_atoms=4, pad_atoms=4)
    ctx = build_protein_context(feats, ref_coords=ref_coords, lining_cutoff=8.0)
    _, anm_res = analyze_static_anatomy(ctx, target_id="SYNTH_ENS", enrich_ctx=True)

    # Synthesize monotonic beta sweep [0.0, 2.0, 4.0] moving C-terminal half progressively along +x
    results_by_beta: dict[float, SamplingResult] = {}
    g = torch.Generator().manual_seed(10)
    for beta in (0.0, 2.0, 4.0):
        P = 4
        coords = ref_coords.unsqueeze(0).repeat(P, 1, 1)
        # Displace residues 12..20 smoothly by beta along +x
        shift = torch.zeros_like(coords)
        shift[:, 11 * 5 : 20 * 5, 0] = beta * 1.1
        coords = coords + shift + 0.05 * torch.randn(coords.shape, generator=g)
        results_by_beta[beta] = SamplingResult(
            coords=coords,
            cv_values={"rmsd_ss": np.full(P, beta * 0.95, dtype=np.float32)},
            confidence={"complex_plddt": torch.full((P,), 0.88 - 0.02 * beta)},
            traces={"ess_trace": np.array([3.8, 3.5]), "resample_steps": np.array([], dtype=np.int64)},
            metadata={"beta": beta},
        )

    diag = diagnose_ensemble(
        ctx=ctx,
        results_by_beta=results_by_beta,
        target_id="SYNTH_ENS",
        primary_cv_name="rmsd_ss",
        anm_result=anm_res,
    )
    assert diag.num_samples == 12
    assert diag.rmsf_global_mean > 0.5
    assert len(diag.rmsf_hotspots) >= 1
    assert diag.pca_summary["pc1_beta_spearman"] is not None
    assert diag.pca_summary["pc1_beta_spearman"] > 0.9
    assert diag.anm_overlap["max_cosine_overlap"] > 0.0
    assert "0" in diag.target_achievement and "4" in diag.target_achievement
    md = diag.to_markdown()
    assert "Ensemble Diagnostic Report" in md and "Target Achievement" in md

    # Inject 1 exploded outlier particle (2000 A) at beta=2.0 -> RMSF & PCA should stay uncorrupted
    corrupted = results_by_beta[2.0].coords.clone()
    corrupted[0] = corrupted[0] + 2000.0 * torch.randn_like(corrupted[0])
    results_corrupt = dict(results_by_beta)
    results_corrupt[2.0] = SamplingResult(
        coords=corrupted,
        cv_values=results_by_beta[2.0].cv_values,
        confidence=results_by_beta[2.0].confidence,
        traces=results_by_beta[2.0].traces,
        metadata={"beta": 2.0},
    )
    diag_clean = diagnose_ensemble(
        ctx=ctx,
        results_by_beta=results_corrupt,
        target_id="SYNTH_ENS",
        primary_cv_name="rmsd_ss",
        anm_result=anm_res,
    )
    assert diag_clean.physical_health["exploded_outliers_excluded"] == 1
    assert diag_clean.rmsf_global_mean < 10.0
    assert diag_clean.pca_summary["pc1_beta_spearman"] is not None
    assert diag_clean.pca_summary["pc1_beta_spearman"] > 0.8


def test_detect_geometric_lobes_bilobal_vs_single_globule():
    from perception.anatomy import detect_geometric_lobes

    rng = np.random.default_rng(7)
    # 1. Bilobal clamshell: two 35-residue clusters separated by 18 A, connected by a 2-residue hinge, ligand in cleft
    lobe_a = rng.normal(loc=[-9.0, 0.0, 0.0], scale=3.2, size=(35, 3))
    hinge = np.array([[-3.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    lobe_b = rng.normal(loc=[9.0, 0.0, 0.0], scale=3.2, size=(35, 3))
    ca_bi = np.vstack([lobe_a, hinge, lobe_b])
    res_bi = np.arange(1, len(ca_bi) + 1)
    lig_cleft = np.array([[0.0, 0.0, 0.0], [-2.5, 0.5, 0.0], [2.5, -0.5, 0.0]])

    res_lobes = detect_geometric_lobes(ca_bi, res_bi, lig_coords=lig_cleft)
    assert res_lobes["is_bilobal"] is True
    assert res_lobes["lambda2"] < 0.03
    assert res_lobes["ncut"] < 0.12

    # 2. Single compact globule (60 residues) should NOT be flagged as bilobal
    ca_single = rng.normal(loc=[0.0, 0.0, 0.0], scale=4.2, size=(60, 3))
    res_single = np.arange(1, 61)
    res_glob = detect_geometric_lobes(ca_single, res_single)
    assert res_glob["is_bilobal"] is False


def test_detect_apo_cavities_on_hollow_shell():
    from perception.pocket import _fibonacci_sphere, detect_apo_cavities

    # Construct a hollow protein sphere of radius 7.5 A around origin -> guaranteed buried interior cavity
    u = _fibonacci_sphere(90)
    shell_atoms = u * 7.5
    res_ids = np.arange(1, len(shell_atoms) + 1, dtype=np.int64)
    cavs = detect_apo_cavities(shell_atoms, res_ids, grid_spacing=2.0)
    assert len(cavs) >= 1
    top = cavs[0]
    assert np.linalg.norm(np.array(top["center"])) < 2.5
    assert top["mean_burial"] >= 0.70
    assert len(top["lining_residues"]) >= 5
