"""LLM-designed protein-specific Collective Variable.

Target ID   : P02787
Round       : 2
CV Name     : hinge_rotation_frame
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T10:19:38Z
Description : SE(3)-invariant signed inter-lobe hinge ROTATION angle for the bilobal transferrin-type fold. coords are rigidly aligned onto ref using lobe1 core Ca (res 1-88, 252-312); the lever arm from the hinge pivot (res 89-99, 240-251) to the lobe2 core centroid (res 105-140, 180-235) is decomposed in the orthonormal ref frame (e1 = hinge->lobe2 arm, e2 = orthogonalized hinge->lobe1-axis component) and its signed angle is returned as tens of degrees (0 = Boltz-2 default; + = lobe2 rotation one way, - = the other). Purely rotational: no centroid-separation (translational) blow-up of the cleft.

Rationale:
  - Diagnosis      : Round 1 (custom hinge_cleft_aperture = 0.6*inter-lobe centroid separation + 0.4*Gaussian cross-lobe Ca-Ca distance, alpha=50) achieved excellent pathway monotonicity (PC1=92.7%, rho=1.00, PC1/ANM cos=0.646) and high physical pass (0.92), but the pocket itself was destroyed rather than remodeled: lining_Rg exploded from 6.35 A to 16.9-28.5 A and ligand COMs were displaced 16-30 A at nearly every beta, while pocket RMSF share stayed at 0.08 (flag off_pocket_rmsf_dilution) with the largest hot spots in lobe-1 termini (res 1-2, 7.65 A; 286-291, 4.38 A). The isotropic separation term pushed the two transferrin-type lobes apart translationally, dissipating force into terminal loops and inflating the cleft instead of executing the physiological hinge rotation. Only beta=-2.5 stayed native-like (lining_Rg=7.3, ligand disp=3.0, pass=1.00).
  - Hypothesis     : P02787 is the bilobal transferrin-type N-lobe fold (lobe1 = 1-94/247-315, lobe2 = 95-246/316-327) whose functional transition is a rigid-body ROTATION of lobe2 about the inter-subdomain hinge axis (ANM mode 1, weight 0.39, domain_hinge with hotspots 140-146/213-222 in lobe2), not a centroid translation. Replacing the separation-based CV with a pure signed hinge-rotation coordinate - measured in the reference frame of lobe1 (differentiable Kabsch on lobe1 Ca, then atan2 of the lobe2-core lever arm in the ref e1/e2 plane, i.e. 0 at the Boltz-2 default and signed in tens of degrees) - should preserve local pocket and backbone geometry while still moving the entire 164-residue lobe2 (including the 140-175 pocket-proximal region) as one coherent body. Anchoring the frame on lobe1 also removes the arbitrary terminal flapping that diluted pocket RMSF.
  - Expected Effect: A monotonic, bidirectional hinge-rotation pathway (+/-15, +/-30, +/-45 deg) in which pocket RMSF share rises from 0.08 to >=0.30, pocket lining_Rg stays in a physical 6-12 A band (no 20-28 A blow-up), ligand COM displacement stays <8 A, pass_rate >=0.85 with clash_rate <=0.10, pLDDT >=0.93, and PC1 remains >=85% with monotonic target/beta progression.

Potential   : {"kind": "harmonic", "beta": 0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-4.5, -3.0, -1.5, 1.5, 3.0, 4.5]
Steering    : {"mode": "hybrid", "alpha": 40, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "hinge_rotation_frame", "shape": [2], "elapsed_ms": 30.776824001804926, "grad_norm": 0.1402362734079361, "ref_cv_value": -1.4138514643491362e-06, "se3_max_diff": 4.022382199764252e-06}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    B = coords.shape[0]
    M = coords.shape[1]
    ref = ref_coords.to(dev)

    lobe1_res = list(range(1, 89)) + list(range(252, 313))
    hinge_res = list(range(89, 100)) + list(range(240, 252))
    lobe2_res = list(range(105, 141)) + list(range(180, 236))

    idx1 = ctx.residue_ca_indices(lobe1_res).to(dev)
    idxh = ctx.residue_ca_indices(hinge_res).to(dev)
    idx2 = ctx.residue_ca_indices(lobe2_res).to(dev)

    mask = torch.zeros(M, dtype=torch.bool, device=dev)
    mask.index_fill_(0, idx1, True)

    ref_b = ref.unsqueeze(0).expand(B, M, 3).contiguous()
    aligned = differentiable_rigid_align(coords, ref_b, align_mask=mask)

    ref1 = ref.index_select(0, idx1).mean(0)
    refh = ref.index_select(0, idxh).mean(0)
    ref2 = ref.index_select(0, idx2).mean(0)

    v_ref = ref2 - refh
    u_ref = ref1 - refh

    e1 = v_ref / torch.sqrt((v_ref * v_ref).sum() + 1e-8)
    u_perp = u_ref - (u_ref * e1).sum() * e1
    e2 = u_perp / torch.sqrt((u_perp * u_perp).sum() + 1e-8)

    c2 = aligned.index_select(1, idx2).mean(1)
    ch = aligned.index_select(1, idxh).mean(1)
    v = c2 - ch

    x = (v * e1.unsqueeze(0)).sum(-1)
    y = (v * e2.unsqueeze(0)).sum(-1)
    ang = torch.atan2(y, x)
    return ang * 5.729577951308232
