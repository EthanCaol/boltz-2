"""LLM-designed protein-specific Collective Variable.

Target ID   : P69441_relay
Round       : 1
CV Name     : lid_floor_cleft_width
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T09:21:15Z
Description : Signed change (Angstrom) of the mean C-alpha-C-alpha distance between the LID/gating wall (residues 120-167) and the pocket floor (P-loop 8-16, NMP lobe 30-60, CORE 196-205). Pure internal-distance formulation => exactly SE(3)-invariant; collective and monotonic in adenylate-kinase cleft/lid opening.

Rationale:
  - Diagnosis      : 214-aa single-domain enzyme with a 31-atom ligand sitting in a closed_buried pocket (burial=0.91, openness=0.09, median_hit=4.44 A, SASA=920 A^2), i.e. Boltz-2's default is a ligand-stabilized CLOSED state. ANM mode 1 (cavity_breathing, w=0.33) hotspots are 42-44/50-57 (NMP lobe) and 160-166 (LID C-term); mode 3 (domain_hinge, w=0.16) hotspots 38-45/139-153/55-57. The 0-5 A pocket shell cleanly partitions into a LID-side wall (119-124,132-138,156,167) and a pocket floor (8-16 P-loop, 30-60 NMP, 198-205). Mean PAE=3.17 with a single detected domain means no rigid inter-domain clamp exists; the functional degree of freedom is LID/NMP gate rotation over the P-loop floor. A global isotropic RMSD would dissipate force into surface loops (e.g. 50-57).
  - Hypothesis     : The accessible alternative conformation is a lid-lifted / cleft-widened (open, apo-like) state reached by rigid-body rotation of the LID (120-167) and NMP (30-60) lobes away from the CORE P-loop floor. The optimal collective variable is therefore the mean C-alpha-C-alpha separation between the LID wall and the pocket floor: it is intrinsically SE(3)-invariant (internal distances only, no alignment needed), collective over ~49x48 pairs so no single side chain absorbs the strain, monotonic in true cleft opening, and exactly 0.0 at the reference so beta values are direct Angstrom widenings.
  - Expected Effect: Positive betas (1.5-6.0 A) should progressively lift the LID and swing the NMP lobe, increasing inter-lobe C-alpha separation by 2-6 A, lowering pocket burial/openness ratio and raising pocket SASA, while RMSF localizes to 38-60 and 119-167. Core/P-loop RMSD should stay <1.5 A and physical pass rate >=0.80 (hybrid native physical potentials). The small negative control (-1.0 A) should be rejected/clash, confirming the closed state is a real minimum rather than an artifact.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-1.0, 1.5, 3.0, 4.5, 6.0]
Steering    : {"mode": "hybrid", "alpha": 20, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "lid_floor_cleft_width", "shape": [2], "elapsed_ms": 13.342583002668107, "grad_norm": 0.2367502897977829, "ref_cv_value": 0.0, "se3_max_diff": 3.814697265625e-06}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    lid_res = list(range(120, 168))
    floor_res = list(range(8, 17)) + list(range(30, 61)) + list(range(196, 206))
    idx_a = ctx.residue_ca_indices(lid_res).to(dev)
    idx_b = ctx.residue_ca_indices(floor_res).to(dev)
    xa = coords[:, idx_a, :]
    xb = coords[:, idx_b, :]
    diff = xa.unsqueeze(2) - xb.unsqueeze(1)
    d = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)
    val = d.mean(dim=1).mean(dim=1)
    with torch.no_grad():
        r = ref_coords.to(dev)
        ra = r[idx_a, :]
        rb = r[idx_b, :]
        rdiff = ra.unsqueeze(1) - rb.unsqueeze(0)
        rd = torch.sqrt((rdiff * rdiff).sum(dim=-1) + 1e-8)
        ref_val = rd.mean()
    return val - ref_val
