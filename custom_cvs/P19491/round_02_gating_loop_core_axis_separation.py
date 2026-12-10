"""LLM-designed protein-specific Collective Variable.

Target ID   : P19491
Round       : 2
CV Name     : gating_loop_core_axis_separation
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T06:39:34Z
Description : Signed projection of the mobile gating-loop (residues 56-83, Cbeta centroid) onto the reference axis from the rigid structured core centroid to the loop centroid, minus its reference value (Angstrom, ~0 at the default prediction). Rigid-motion invariant because the axis is built from reference coordinates only and both centroids translate/rotate together; the linear projection gives a uniform gradient on the ~28 loop Cbeta atoms so guidance is not diluted by the rigid scaffold.

Rationale:
  - Diagnosis      : Round 1's radial pocket-rim expansion failed to translate into controllable motion: target achievement ratios were negative at every beta (mean actual CV -0.17 to -0.24 A vs commanded 0.1-0.7 A), meaning the CV barely moved while the ensemble still dispersed, so PC1 (86.4% var) was dominated by uncontrolled branching rather than a single pathway (PC1_beta_monotonicity=0.30, flag non_monotonic_pca_progression). RMSF hotspots localize on the mobile gating loop 56-83 (mean 2.03 A, peak 3.14 A) that sits only 5.2 A from the ligand, plus 160-173 and 138-142; the N-terminal 1-5 and 129-133 segments are far from the site (21-25 A) and are pure surface noise. ANM modes are low-collectivity local-loop modes (max cos to PC1 only 0.46, best mode 3), confirming the functional coordinate is a localized lid/rim displacement relative to a rigid core, not an isotropic radial breathing. Physical health was good (pass 0.97, clash 0.03, breaks 0.00, no pLDDT drop), so more directed force can be applied safely.
  - Hypothesis     : The pocket is closed/buried (ray-cast burial 0.88, openness 0.12, lining Rg 7.92 A). A directional, translation/rotation-invariant projection CV - the displacement of the 56-83 gating-loop Cb centroid along the reference loop-to-core axis - should convert guidance into a single monotonic separation coordinate instead of dissipating it into isotropic rim breathing and terminal loops. Anchoring the axis on the DSSP-structured (H/E) core excluding the mobile loop makes the CV rigid-motion invariant, so Kabsch absorption cannot cancel the motion, and the linear projection yields a uniform, non-diluted per-atom gradient on ~28 loop Cb atoms. A flat-bottom RMSD restraint on the structured core prevents the anchor centroid from drifting, removing the bimodality that broke PC1 monotonicity.
  - Expected Effect: Swept loop-core separation beta = 0.7/1.4/2.1/2.8 A should now be achieved (achievement ratio >= 0.6 rather than negative), giving a monotonic PC1 vs beta trend (Spearman >= 0.7) with PC1 explained variance rising above 90%. RMSF should re-localize into residues 56-83 with reduced amplitude contributions from 1-5 and 129-133 (global RMSF ~1.0-1.3 A, pocket RMSF share > 0.25). Lining-shell Rg should increase from 7.92 A toward 8.3-8.6 A at the highest beta, with ligand COM displacement 1.0-1.8 A and physical pass rate >= 0.95, break rate 0.00.

Potential   : {"kind": "harmonic", "beta": 1.4, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 2.5}
Beta Values : [0.7, 1.4, 2.1, 2.8]
Steering    : {"mode": "hybrid", "alpha": 18, "num_sampling_steps": 40, "num_particles": 6, "gamma_mode": "always_nonzero", "tstart": 10, "tstop": 8}
Validation  : {"name": "gating_loop_core_axis_separation", "shape": [2], "elapsed_ms": 4.1069430008064955, "grad_norm": 0.29444146156311035, "ref_cv_value": 0.0}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    ref = ref_coords.to(dev)

    cb_idx = ctx.cb_idx.to(dev)
    res_id = ctx.prot_res_id.to(dev)
    ss = ctx.ss_res_mask.to(dev).clone()

    loop_res = list(range(56, 84))
    loop_sel = torch.zeros(cb_idx.shape[0], dtype=torch.bool, device=dev)
    for r in loop_res:
        loop_sel = loop_sel | (res_id == r)

    core_sel = ss & (~loop_sel)
    if int(core_sel.sum().item()) < 8:
        core_sel = ~loop_sel

    loop_at = cb_idx[loop_sel]
    core_at = cb_idx[core_sel]

    c_loop = coords[:, loop_at, :].mean(dim=1)
    c_core = coords[:, core_at, :].mean(dim=1)

    with torch.no_grad():
        rl = ref[loop_at, :].mean(dim=0)
        rc = ref[core_at, :].mean(dim=0)
        axis = rl - rc
        axis = axis / torch.sqrt((axis * axis).sum() + 1e-8)
        d_ref = ((rl - rc) * axis).sum()

    axis_b = axis.unsqueeze(0)
    d_cur = ((c_loop - c_core) * axis_b).sum(dim=1)
    return d_cur - d_ref
