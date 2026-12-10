"""LLM-designed protein-specific Collective Variable.

Target ID   : mdfA_transporter
Round       : 1
CV Name     : anm_hinge_projection
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T09:45:05Z
Description : Signed per-atom RMS displacement (A) along the ANM Mode-1 domain-hinge eigenvector, computed after differentiable CA Kabsch alignment to remove global rigid-body motion. Captures the MFS rocker-switch bundle rotation that breathes the buried cavity; starts at 0.0 so beta is a signed hinge amplitude.

Rationale:
  - Diagnosis      : 387-aa single-domain all-alpha (H=322,E=0) MFS transporter; pLDDT 0.928, mean PAE 5.38 A. Apo pocket is closed_buried (burial=0.85, openness=0.15; Cavity-1 ~2064 A^3 lined by N-terminal helices 13-60). ANM Mode-1 = domain_hinge (w=0.29, hotspots 183-194 & 267-270) with Mode-2 cavity_breathing (191-198); flagged inter-bundle CB-CB contacts (141-226:6.02A, 255-314:6.02A, 262-319/315:~6.05A, 60-334:6.09A) mark the cross-cleft gate. Default Boltz-2 sits in one trapped conformational state.
  - Hypothesis     : This is the classic MFS rocker-switch: the N-terminal (~1-180) and C-terminal (~185-387) 6-TM bundles rotate about a hinge at residues ~183-198/267-270 to cycle between inward- and outward-facing states, opening/closing the central cavity. A global RMSD would dissipate motion into surface loops; instead a differentiable projection of internally-aligned CA displacement onto the ANM Mode-1 hinge eigenvector yields a signed, alignment-free collective coordinate that concentrates the drive on the bundle interface and directly breathes the buried cavity. Bidirectional beta sweep probes both closing and opening basins to find the low-energy alternate state.
  - Expected Effect: Bidirectional sweep should split into a closing branch and an opening branch; the opening branch should raise Cavity-1 volume and widen gate contacts (141-226, 255-314, 262-319) by ~2-6 A, localize RMSF on hinge hotspots 183-198/267-270, keep pLDDT high (>=0.90) and physical pass rate >=0.80, with PC1 explaining a large fraction of ensemble variance.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-4.0, -2.5, -1.0, 1.0, 2.5, 4.0]
Steering    : {"mode": "hybrid", "alpha": 60, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "anm_hinge_projection", "shape": [2], "elapsed_ms": 7.285511001100531, "grad_norm": 0.07188854366540909, "ref_cv_value": 2.202542646045913e-07, "se3_max_diff": 4.1548628360033035e-07}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    B = coords.shape[0]
    M = coords.shape[1]
    ca = ctx.ca_idx.to(dev)
    ref = ref_coords.to(dev)
    N = int(ca.shape[0])
    align_mask = torch.zeros(M, dtype=torch.bool, device=dev)
    align_mask[ca] = True
    ref_b = ref.unsqueeze(0).expand(B, -1, -1)
    aligned = differentiable_rigid_align(coords, ref_b, align_mask=align_mask)
    disp = aligned[:, ca, :] - ref[ca, :].unsqueeze(0)  # [B,N,3]
    modes = ctx.anm_modes
    if modes is not None:
        mode = modes[0].to(dev)  # [N,3]
        mnorm = torch.sqrt((mode * mode).sum() + 1e-8)
        proj = (disp * mode.unsqueeze(0)).sum(dim=-1).sum(dim=-1)  # [B]
        amp = proj / (mnorm * math.sqrt(float(N)))
        return amp
    else:
        rid = ctx.prot_res_id.to(dev)
        mN = rid <= 180
        mC = rid >= 185
        cN = aligned[:, ca[mN], :].mean(dim=1)
        cC = aligned[:, ca[mC], :].mean(dim=1)
        d = torch.sqrt(((cN - cC) * (cN - cC)).sum(dim=-1) + 1e-8)
        rN = ref[ca[mN], :].mean(dim=0)
        rC = ref[ca[mC], :].mean(dim=0)
        rd = torch.sqrt(((rN - rC) * (rN - rC)).sum() + 1e-8)
        return d - rd
