"""LLM-designed protein-specific Collective Variable.

Target ID   : P62593_aff
Round       : 2
CV Name     : pocket_lid_wall_caliper
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T08:46:21Z
Description : Signed change (Angstrom) in the centroid-centroid distance between the mobile 191-203 pocket lid (13 CB atoms) and the rigid 210-253 active-site wall (10 CB atoms). Measures the cavity-breathing / mouth-opening caliper of the buried P62593 pocket; SE(3)-invariant (internal distance only), starts at 0.0 for the default Boltz-2 prediction.

Rationale:
  - Diagnosis      : Round 1 (custom `pocket_rim_gate_distance`, α=20, always_nonzero, [40,6]) was physically clean (pass 1.00, clash 0.00, pLDDT 0.95-0.96) and produced a perfectly monotonic PC1 (ρ=1.00, 41.8% variance), so the steering machinery works. However the action was flagged `under_achieved_beta`: targets ±1.8 Å were only reached at 0.55 and 0.29 of nominal, and the pocket response was non-monotonic (lining_Rg 7.45→7.48→9.10→8.00; openness 0.16→0.15→0.23→0.15; ligand COM displacement 3.0/2.6/5.3/3.1 Å). Root cause: the round-1 CV averaged CB-CB distances over eight specific rim pairs (192-220, 211-218, 249-253, 236-252...), which the anatomy report shows are 6.1-7.3 Å cross-strand/cross-helix contacts inside the beta-sheet wall that scaffolds this buried pocket (burial 0.81, SASA 516 Å²). Those pairs are effectively rigid, so the CV had almost no lever arm and its gradient was absorbed by local side-chain wobble instead of a coherent mouth-opening motion. Meanwhile the mobile elements identified by both ANM (modes 2-3, `cavity_breathing`, hotspots 201-203, 71-77, 85-91) and RMSF (191-203, peak 3.41 Å, only 4.0 Å from ligand; 243-254, 0.91 Å, 3.9 Å from ligand) were not directly coupled into the CV.
  - Hypothesis     : P62593 is a single alpha/beta domain whose buried active-site cavity is capped by the flexible 191-203 lid (coil/helix, 4.0 Å from the ligand) opposite the rigid strand/helix wall formed by 210-211, 218-220, 236-237, 249-253 (the 6-7 Å cross-strand pairs that resisted round-1 steering). The functionally relevant collective coordinate is therefore not individual wall-pair separations but the CLAPPER/cantilever opening of the lid relative to that wall, i.e. the centroid-centroid caliper between the 191-203 lid and the 210-253 wall. Because it is a lever arm across the full lid rather than a sum of already-locked contacts, the same putative hinge motion produces a much larger metric change per unit conformational strain, so the CV should track the target beta far better while keeping the beta-sheet wall intact. This is the cavity-breathing/domain-hinge direction that round 1 failed to engage, and it should remodel the pocket mouth without global unfolding.
  - Expected Effect: With α raised to 35 (PB04: overcome per-atom gradient dilution on a 263-residue protein), γ=always_nonzero, tstop=4 and hybrid native physical/contact potentials, CV achievement ratio should climb from 0.29-0.55 to >=0.70 for targets of magnitude 0.75-1.5 Å. Expect pocket lining_Rg to increase monotonically with positive beta (>=8.2-8.8 Å at β=+1.5 vs 7.39 Å reference) and to decrease for negative beta, openness to reach 0.25-0.32 in the opening branch (vs 0.19 reference) with ligand COM staying in the mouth (displacement 1-4 Å, no ejection), RMSF to concentrate on 191-203 and 236-254 while core beta-sheet RMSF stays <=0.5 Å, pLDDT >=0.94 and physical pass_rate 1.00, PC1 fraction >=50% with beta-monotonicity 1.0, and Aff Prob maintained >=0.24-0.27 (no loss of binding competence) in the opened states.

Potential   : {"kind": "harmonic", "beta": 0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-1.5, -0.75, 0.75, 1.5]
Steering    : {"mode": "hybrid", "alpha": 35, "num_sampling_steps": 40, "num_particles": 4, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "pocket_lid_wall_caliper", "shape": [2], "elapsed_ms": 16.43615899956785, "grad_norm": 0.594849705696106, "ref_cv_value": 0.0, "se3_max_diff": 9.5367431640625e-07}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    B = coords.shape[0]
    lid_res = [191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203]
    wall_res = [210, 211, 218, 219, 220, 236, 237, 249, 252, 253]
    lid_idx = ctx.residue_cb_indices(lid_res).to(dev)
    wall_idx = ctx.residue_cb_indices(wall_res).to(dev)

    lid_c = coords[:, lid_idx, :].mean(dim=1)
    wall_c = coords[:, wall_idx, :].mean(dim=1)
    diff = lid_c - wall_c
    val = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)

    with torch.no_grad():
        r_lid = ref_coords.to(dev)[lid_idx].mean(dim=0)
        r_wall = ref_coords.to(dev)[wall_idx].mean(dim=0)
        rd = r_lid - r_wall
        ref_val = torch.sqrt((rd * rd).sum() + 1e-8)

    return val - ref_val.to(val.dtype)
