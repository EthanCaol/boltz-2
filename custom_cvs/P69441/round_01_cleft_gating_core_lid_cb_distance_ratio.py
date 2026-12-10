"""LLM-designed protein-specific Collective Variable.

Target ID   : P69441
Round       : 1
CV Name     : cleft_gating_core_lid_cb_distance_ratio
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T07:50:30Z
Description : SE(3)-invariant ratio of the mean Cbeta-Cbeta separation between the CORE-face pocket lining residues (8-15, 198-205) and the LID/hinge-face lining residues (119-138, 156, 167) relative to the Boltz-2 default state (dimensionless, =1.0 at reference). Directly measures opening/closing of the buried adenylate-kinase nucleotide cleft without spending force on surface loops or secondary-structure distortion.

Rationale:
  - Diagnosis      : P69441 is the 214-aa E. coli adenylate kinase fold: a compact CORE (1-29, 60-118, 165-214) plus the mobile NMP (30-59) and LID (119-159) modules that close over the nucleotide site. The default Boltz-2 prediction is a fully liganded, CLOSED state (ligand_spans none, burial=0.91, openness=0.09, SASA=938 Å², median ray-cast hit 4.62 Å), and every 0-5 Å lining residue belongs to either the CORE face (8-15, 198-205) or the LID/hinge face (119-138, 156, 167) — i.e. the buried pocket is the CORE-LID interface itself. ANM mode 1 (w=0.33, 'cavity_breathing', hotspots 50-57 / 157-166 / 40-44) and mode 3 (w=0.15, 'domain_hinge', hotspots 38-45 / 140-154) both point to concerted CORE-vs-LID/NMP hinge breathing rather than local loop flicker. pLDDT 0.92 with a single PAE domain means no domain-level uncertainty to exploit; the actionable degree of freedom is cleft gating.
  - Hypothesis     : The unseen alternative basin is the open (apo-like) ADK state in which LID and NMP rotate away from the CORE, exposing the buried nucleotide site. A global isotropic RMSD CV would waste force on surface loops and termini; instead I define a differentiable, SE(3)-invariant CLEFT-GATING CV: the mean pairwise Cβ–Cβ distance between the 14 CORE-face lining residues and the 12 LID/hinge-face lining residues, normalized by the same quantity computed on ref_coords (ratio = 1.0 at the default state). Because it is a mean of 168 inter-lobe distances restricted to the pocket microenvironment, its gradient is distributed over both lobes and drives a rigid-body-like lid/cleft opening without distorting helices; contraction (beta<1) is the physical-closing control. A very loose flat_bottom core RMSD guard (core residues only, high=2.5 Å) prevents global swelling while leaving the lid free.
  - Expected Effect: Opening targets (beta 1.04-1.13) should raise the CORE–LID mean Cβ separation by ~0.5-1.5 Å (ratio +4% to +13%), drop ray-cast burial from 0.91 toward 0.70-0.82, raise pocket SASA from 938 Å² toward 1100-1400 Å², and produce RMSF concentrated on 119-159 (LID) and 30-60 (NMP) with core RMSD < 0.5 Å. Closing controls (0.95-0.97) should be rejected/sterically penalized. Physical pass rate should stay >80% and mean complex pLDDT > 0.85 thanks to hybrid native potentials and 4 unguided refinement steps.

Potential   : {"kind": "harmonic", "beta": 1, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 25}
Beta Values : [0.95, 0.97, 1.04, 1.07, 1.1, 1.13]
Steering    : {"mode": "hybrid", "alpha": 30, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "cleft_gating_core_lid_cb_distance_ratio", "shape": [2], "elapsed_ms": 11.165167998115066, "grad_norm": 0.03558589518070221, "ref_cv_value": 0.9999999403953552, "se3_max_diff": 0.0}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    core_res = [8, 9, 10, 11, 12, 13, 14, 15, 198, 199, 200, 201, 202, 205]
    lid_res = [119, 120, 122, 123, 124, 132, 133, 134, 137, 138, 156, 167]

    ia = ctx.residue_cb_indices(core_res).to(dev)
    ib = ctx.residue_cb_indices(lid_res).to(dev)

    def _score(x):
        A = x[:, ia, :]
        B = x[:, ib, :]
        diff = A.unsqueeze(2) - B.unsqueeze(1)
        d = torch.sqrt((diff * diff).sum(dim=-1) + 1e-6)
        return d.mean(dim=(1, 2))

    val = _score(coords)
    with torch.no_grad():
        ref = _score(ref_coords.unsqueeze(0).to(dev))
    ref = ref.detach().reshape(())
    return val / (ref + 1e-6)
