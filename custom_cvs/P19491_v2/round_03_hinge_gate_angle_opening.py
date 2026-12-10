"""LLM-designed protein-specific Collective Variable.

Target ID   : P19491_v2
Round       : 3
CV Name     : hinge_gate_angle_opening
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T06:57:22Z
Description : Hinge-angle opening coordinate of the buried intra-domain ligand pocket. Vertex = centroid of pocket-lining Cbeta atoms (residues 61, 90, 91, 96, 138, 174); arms = Calpha centroids of the two mobile flanking segments (56-70 lid and 160-175 helix-loop edge, both RMSF hotspots 5-8 A from the ligand). CV = |A_hat - B_hat|^2 = 2 - 2cos(theta), i.e. the squared chord between the two unit hinge vectors. Smooth, bounded in [0,4], SE(3)-invariant and dimensionless; reference-subtracted so it starts at 0.0. Increasing it rotates the two lid segments apart about the pocket centre (true gate opening) instead of stretching anchored beta-sheet H-bonds, while the core RMSD flat-bottom guard protects the scaffold.

Rationale:
  - Diagnosis      : Round 2 (gate_aperture_ratio, CB-CB bridge-pair mean distance) under-delivered: target achievement 0.95/0.90/0.86 with actual CV only 1.00-1.01 vs beta 1.06-1.18, i.e. the gate pairs barely widened (<0.01 ratio) because those specific trans-strand CB pairs (61-90, 91-220, 138-174) are hydrogen-bond-anchored to the structured core that the core_rmsd_guard + SS network holds fixed. Consequently pocket opening was marginal (lining_Rg 7.74->8.13, openness still 0.13, state closed_buried) and ligand_com_disp was non-monotonic in beta (1.60 / 0.62 / 1.46). PC1 monotonicity is only 0.50 (85.5% variance) and min_ess=1.233 triggers smc_particle_degeneracy. RMSF is spread over terminal/surface loops (1-5, 263, 56-83, 160-173) rather than committed to a coherent pocket motion, and PC1/ANM overlap is only 0.45.
  - Hypothesis     : A rigid-pair-distance CV saturates because it directly fights the beta-sheet registry. The pocket's real soft degrees of freedom are the two flanking mobile segments identified by RMSF and ANM: the 56-70 lid (RMSF hotspot 56-83, 5.2 A from ligand) and the 160-175 helix-loop edge (hotspot 160-173, 7.7 A), which hinge about the buried lining residues (61, 90, 91, 96, 138, 174). I therefore replace the distance ratio with a hinge-angle coordinate around the pocket: after normalizing the vectors from the lining-CB centroid to each flank-centroid, CV = |A_hat - B_hat|^2 = 2 - 2cos(theta). This is smooth, bounded, SE(3)-invariant, dimensionless, starts at exactly 0.0 with ref subtraction, and has maximal sensitivity in the 50-90 deg regime; it can only change by rotating the two flank segments about the pocket (a true gating motion), not by stretching H-bonds, so the force is delivered to the soft loops while a flat_bottom core-Ca RMSD guard (<=1.2 A, structured only) keeps the scaffold, beta-sheet registry and chirality intact. Graded betas over a single smooth coordinate should restore monotonic PC1 progression.
  - Expected Effect: Round 3 should give CV target achievement >0.7 for all betas with strictly monotonic mean CV (0.15 < 0.35 < 0.55) and PC1_beta_monotonicity rising toward ~0.85-1.0; lining_Rg should increase well beyond the 8.13 A seen at round-2 beta_max (target ~8.4-8.8 A) with ray-cast openness >0.13 and ligand_com_disp monotonic in beta at 1.0-2.0 A; RMSF should stay localized to 56-70 and 160-175 (pocket RMSF share >0.25) while core Ca RMSD stays <1.0 A; pass_rate >=0.95, clash_rate <=0.05, and with fk_ll_weight=0.0, fk_lambda=1.5 and 6 particles min_ess should rise above 1.25 removing the smc_particle_degeneracy flag.

Potential   : {"kind": "harmonic", "beta": 0.35, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [0.15, 0.35, 0.55]
Steering    : {"mode": "hybrid", "alpha": 18, "num_sampling_steps": 40, "num_particles": 6, "gamma_mode": "boltz2_default", "tstart": 40, "tstop": 8}
Validation  : {"name": "hinge_gate_angle_opening", "shape": [2], "elapsed_ms": 4.910391999146668, "grad_norm": 0.14307305216789246, "ref_cv_value": 0.0, "se3_max_diff": 0.0}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device

    v_res = [61, 90, 91, 96, 138, 174]
    a_res = [56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70]
    b_res = [160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175]

    v_idx = ctx.residue_cb_indices(v_res).to(dev)
    a_idx = ctx.residue_ca_indices(a_res).to(dev)
    b_idx = ctx.residue_ca_indices(b_res).to(dev)

    def _hinge(x):
        V = x[:, v_idx, :].mean(dim=1)
        A = x[:, a_idx, :].mean(dim=1)
        B = x[:, b_idx, :].mean(dim=1)
        uA = A - V
        uB = B - V
        nA = torch.sqrt((uA * uA).sum(dim=-1) + 1e-8)
        nB = torch.sqrt((uB * uB).sum(dim=-1) + 1e-8)
        hA = uA / nA.unsqueeze(-1)
        hB = uB / nB.unsqueeze(-1)
        d = hA - hB
        return (d * d).sum(dim=-1)

    val = _hinge(coords)
    with torch.no_grad():
        ref_val = _hinge(ref_coords.unsqueeze(0).to(dev)).mean()
    return val - ref_val
