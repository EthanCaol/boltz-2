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
