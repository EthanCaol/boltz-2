"""LLM-designed protein-specific Collective Variable.

Target ID   : P0A8V6
Round       : 2
CV Name     : four_helix_pocket_gape_signed_A
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T10:45:28Z
Description : Signed (Angstrom) quaternary gape of the intra-lobe four-helix ligand pocket: mean pairwise inter-centroid distance among the four wall helices (C-alpha of res 100-115, 145-158, 168-186, 212-230) minus the same value in the reference. Pure internal distances -> strictly SE(3) invariant; equals 0.0 at the Boltz-2 default prediction; positive = cavity expansion/opening, negative = closing.

Rationale:
  - Diagnosis      : Round 1 (custom pocket_wall_gape_ratio, alpha=30, [40,4]) failed to move the CV itself: actual ratio was 1.00+/-0.01 at EVERY beta (achievement 0.83-1.12), lining_Rg only drifted 7.812->7.866/7.928 A (<=0.12 A), openness stayed 0.016-0.034, ligand COM displacement <=1.3 A. Meanwhile global RMSF (1.83 A) was almost entirely dissipated into the two intrinsically disordered tails (res 1-9: 13.0 A peak 25.8 A; res 235-243: 9.1 A peak 16.3 A, both 11-20 A from the ligand), giving the flagged off_pocket_rmsf_dilution (pocket RMSF share=0.10, i.e. barely above the 0.08 uniform baseline). PC1 (48.8%) has max_cos=0.206 with any ANM mode, so the motion explored was not the collective fold motion. Note the geometry: the buried ligand pocket is INTRA-LOBE (Lobe-2 lining_8A=35, Lobe-1 lining_8A=1), so the inter-lobe hinge ANM modes are not the pocket-opening coordinate; the pocket is a 4-helix bundle (lining residues fall on helices 102-110, 149-153, 172-184, 219-227). Root cause of failure: the composite 0.55/0.45 dimensionless ratio CV mixed two oppositely-signed sub-terms (wall gape vs shell radius) and normalized by ref, so per-atom gradients were O(0.01)/A and mutually cancelling - the harmonic potential never generated a directed quaternary force.
  - Hypothesis     : The biologically relevant alternative conformation of P0A8V6 is a quaternary GAPE (breathing/opening) of the four-helix bundle that encapsulates the buried ligand, not isotropic drift and not the inter-lobe hinge. I therefore replace the ratio CV with a signed, A-scale collective coordinate: the mean inter-centroid distance among the four pocket wall helices (full helix extents 100-115, 145-158, 168-186, 212-230, C-alpha), minus the same quantity in the reference. This is exactly SE(3)-invariant (pure internal distances), starts at 0.0 so beta values are in A, has O(1) gradient per A of CV error (no cancellation, no normalization dilution), and mechanically couples all four helices so the cavity expands cooperatively instead of straining one loop. A loose flat-bottom anchor (0-3 A) on the structured non-pocket core (11-99, 116-144, 159-167, 187-211, 231-234), decoupled from the CV subset, absorbs the wasted isotropic force that previously leaked into the disordered tails, while leaving the pocket helices free to move. Hybrid mode with native physical potentials protects the helical register and chirality during the expansion.
  - Expected Effect: CV separation should track beta monotonically (gape 0 -> -2.0 A at beta=-2.0, up to +3.5-4.5 A at beta=4.5) instead of the round-1 flat 1.00; lining_Rg should rise by >=0.5-1.0 A and ray-cast openness from 0.02 to >=0.05-0.10 at the opening betas; pocket RMSF share should increase from 0.10 to >=0.25 with terminal-tail RMSF dropping well below 13 A (global RMSF down ~30-50% while pocket-local RMSF rises); PC1 should reach >=60% variance with PC1_beta_spearman >=0.85; physical pass_rate held >=0.80 with clash_rate <=0.13 thanks to native potentials and grad_clip 10.

Potential   : {"kind": "harmonic", "beta": 0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-2.0, -0.5, 1.5, 3.0, 4.5]
Steering    : {"mode": "hybrid", "alpha": 35, "num_sampling_steps": 45, "num_particles": 6, "gamma_mode": "always_nonzero", "tstart": 45, "tstop": 4}
Validation  : {"name": "four_helix_pocket_gape_signed_A", "shape": [2], "elapsed_ms": 7.3058159978245385, "grad_norm": 0.2795599699020386, "ref_cv_value": 0.0, "se3_max_diff": 0.0}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    ref = ref_coords.to(dev)

    segs = [
        list(range(100, 116)),
        list(range(145, 159)),
        list(range(168, 187)),
        list(range(212, 231)),
    ]
    idxs = [ctx.residue_ca_indices(s).to(dev) for s in segs]
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]

    def gape(x):
        cents = [x[:, i, :].mean(dim=1) for i in idxs]
        vals = []
        for a, b in pairs:
            d = cents[a] - cents[b]
            vals.append(torch.sqrt((d * d).sum(dim=-1) + 1e-8))
        return torch.stack(vals, dim=0).mean(dim=0)

    with torch.no_grad():
        ref_val = gape(ref.unsqueeze(0)).detach()

    cur = gape(coords)
    return cur - ref_val.to(cur.device)
