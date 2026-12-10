"""LLM-designed protein-specific Collective Variable.

Target ID   : P19491
Round       : 3
CV Name     : lid_core_radial_opening
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T06:44:34Z
Description : Signed change (A, starts at 0.0) in the mean Cbeta distance from the mobile RMSF-hotspot gating lid (residues 56-84) to the centroid of the rigid structured core (H/E residues, lid excluded). Rigid-motion invariant, monotone positive on lid opening, so the harmonic gradient cannot flip sign and force is localized on the lid rather than the rigid scaffold.

Rationale:
  - Diagnosis      : Round 2's custom CV (projection of the mobile 56-83 lid onto the core->loop axis) UNDER-achieved with a systematic SIGN INVERSION: measured per-beta means were -8.6, -16.2, -19.7, -23.0 A while betas were +0.7..+2.8, i.e. the signed projection is sign-ambiguous and guidance drove the lid back INTO the core and collapsed it. This co-occurred with physical degradation (pass 0.75 vs 0.97 in R1, clash 0.25, break 0.25), SMC collapse (min_ess=1.0), and PC1-vs-ANM overlap of only 0.223 — confirming the forced coordinate was geometrically unnatural. Round 1's radial CV had the right idea (rigid-motion-invariant, Rg on the lining shell) but non-monotonic PC1 (rho=0.30). The RMSF hotspot remains residues 56-84 (peak 8 A, 5.2 A from ligand) — a real gating lid over the closed_buried pocket.
  - Hypothesis     : Replace the ambiguous axis projection with a MONOTONE, rigid-motion-invariant radial coordinate: the mean Cbeta distance from the mobile lid (residues 56-84) to the centroid of the rigid structured core (H/E residues excluding the lid), expressed as a signed CHANGE from the reference (starts at exactly 0.0 A). Opening the lid away from the buried pocket always increases this scalar, so the harmonic gradient direction is unambiguous and cannot flip sign, while being invariant to rigid-body Kabsch absorption. Localizing the distance on ~28 lid atoms plus the invariant core centroid avoids the per-atom gradient dilution that caused under-achievement.
  - Expected Effect: Achievement ratio should move from ~-8..-12 to ~0.6-1.0 with all positive CV changes tracking beta monotonically (PC1_beta_monotonicity >0.85); pocket lining_Rg and ligand_com disp should increase coherently with beta (opening); pass_rate should recover toward >0.9 with clash/break <0.1; min_ess should rise above 1.0 now that fk_ll_weight=0 and 8 particles/beta are used.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 2}
Beta Values : [1.0, 2.0, 3.5]
Steering    : {"mode": "hybrid", "alpha": 25, "num_sampling_steps": 40, "num_particles": 8, "gamma_mode": "always_nonzero", "tstart": 12, "tstop": 10}
Validation  : {"name": "lid_core_radial_opening", "shape": [2], "elapsed_ms": 8.090835999610135, "grad_norm": 0.2902286946773529, "ref_cv_value": 0.0}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    ref = ref_coords.to(dev)
    if ref.dim() == 2:
        ref = ref.unsqueeze(0)

    prot_res_id = ctx.prot_res_id.to(dev)
    cb_idx = ctx.cb_idx.to(dev)
    ss_res = ctx.ss_res_mask.to(dev)

    loop_res = (prot_res_id >= 56) & (prot_res_id <= 84)
    core_mask = ss_res & (~loop_res)
    if int(core_mask.sum().item()) < 5:
        core_mask = ~loop_res

    loop_atoms = cb_idx[loop_res]
    core_atoms = cb_idx[core_mask]

    loop_cur = coords[:, loop_atoms, :].mean(dim=1)
    core_cur = coords[:, core_atoms, :].mean(dim=1)
    with torch.no_grad():
        loop_ref = ref[:, loop_atoms, :].mean(dim=1)
        core_ref = ref[:, core_atoms, :].mean(dim=1)

    d_cur = torch.sqrt(((loop_cur - core_cur) ** 2).sum(dim=-1) + 1e-8)
    d_ref = torch.sqrt(((loop_ref - core_ref) ** 2).sum(dim=-1) + 1e-8)
    return d_cur - d_ref.expand_as(d_cur)
