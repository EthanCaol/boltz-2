"""LLM-designed protein-specific Collective Variable.

Target ID   : P62593
Round       : 1
CV Name     : pocket_width_interwall_CB_dist
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T07:31:51Z
Description : Mean Cbeta-Cbeta cross-distance between the two pocket-lining walls (cluster X ~191-220 vs cluster Y ~236-253). Reports signed change from the Boltz-2 reference so beta=0 == reference state; larger = pocket open, smaller = pocket closed.

Rationale:
  - Diagnosis      : Single 263-aa enzyme with high-confidence default prediction (plddt=0.973, ptm=0.969) but a buried/closed ligand pocket (burial=0.81, openness=0.19, SASA=517.7 A2). ANM shows genuine internal mobility: Mode 1 domain_hinge (hotspots 13-16, 82-91, 242-251) plus Mode 2/3 cavity_breathing (71-91, 201-203), all overlapping the pocket neighbourhood. The 0-5 A pocket shell splits into two spatial walls: cluster X=[191,192,195,196,210,211,218,219,220] and cluster Y=[236,237,249,252,253], joined by a ~6-9 A CB-CB gap (211-218=6.57, 211-220=6.83, 192-220=6.09, 218-252=6.94, 220-252=7.29, 236-252=6.49, 249-253=6.26). This cross-wall gap is the functional pocket-width coordinate.
  - Hypothesis     : The biologically relevant alternate basin is pocket/cleft remodelling (cavity breathing / opening), not isotropic global motion. A differentiable CV equal to the mean CB-CB distance BETWEEN the two pocket walls (cluster X vs cluster Y) directly measures this degree of freedom and is naturally SE(3)-invariant (pure internal distances), so it avoids wasting gradient on surface loops. Returning the signed change from reference (starting at 0) lets me sweep both directions: mild closing (negative beta) and progressive opening (positive beta) to discover which basin the default prediction can reach while hybrid native potentials preserve secondary structure and stereochemistry.
  - Expected Effect: At positive beta the mean inter-wall CB distance should increase by ~0.75-2.5 A, raising pocket openness/SASA and lowering burial fraction; at negative beta the pocket compacts by ~0.75-1.5 A. Expect a well-resolved bimodal/expanded pocket geometry, localized RMSF on pocket-lining residues (191-253) rather than termini, and a high physical pass rate from tstop=4 unguided refinement + native VDW/chiral potentials (fk_ll_weight=0 to avoid SMC reverting particles on this 263-aa/785-atom system).

Potential   : {"kind": "harmonic", "beta": 1.5, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-1.5, -0.75, 0.75, 1.5, 2.5]
Steering    : {"mode": "hybrid", "alpha": 25, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "pocket_width_interwall_CB_dist", "shape": [2], "elapsed_ms": 14.35360300092725, "grad_norm": 0.6626840829849243, "ref_cv_value": 0.0, "se3_max_diff": 0.0}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    ref = ref_coords.to(dev)
    wallA = [191, 192, 195, 196, 210, 211, 218, 219, 220]
    wallB = [236, 237, 249, 252, 253]
    idxA = ctx.residue_cb_indices(wallA).to(dev)
    idxB = ctx.residue_cb_indices(wallB).to(dev)
    cbA = coords[:, idxA, :]            # [B, nA, 3]
    cbB = coords[:, idxB, :]            # [B, nB, 3]
    diff = cbA.unsqueeze(2) - cbB.unsqueeze(1)   # [B, nA, nB, 3]
    d = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)  # [B, nA, nB]
    val = d.mean(dim=1).mean(dim=1)     # [B]
    with torch.no_grad():
        rcbA = ref[idxA, :]
        rcbB = ref[idxB, :]
        rdiff = rcbA.unsqueeze(1) - rcbB.unsqueeze(0)  # [nA, nB, 3]
        rd = torch.sqrt((rdiff * rdiff).sum(dim=-1) + 1e-8)
        ref_val = rd.mean()
    return val - ref_val.to(val.dtype)
