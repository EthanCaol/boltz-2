"""LLM-designed protein-specific Collective Variable.

Target ID   : mdfA_transporter
Round       : 2
CV Name     : cavity_gate_cbcb_distance
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T09:47:40Z
Description : Signed mean change (A) in the 8 tightest inter-helical CB-CB gating contacts (6-9 A) that close the buried MFS transport cavity. Pure pairwise distances -> SE(3)-invariant, alignment-free, gradient concentrated on ~16 gating atoms. Starts at 0.0; +beta opens the gate, -beta compacts it.

Rationale:
  - Diagnosis      : Round 1 (anm_hinge_projection, alpha=60) confirmed the correct mechanism but under-delivered: pocket openness rose monotonically 0.10->0.24 with beta (PC1 rho=1.00, pass 0.97), yet every beta target was only 33-55% achieved (under_achieved_beta) because a 387-atom global hinge projection dilutes per-atom gradient (~1/N) and Kabsch partially absorbs the motion. SMC also collapsed (min_ess=1.004, only 5 particles). The default reference is a closed_buried cavity (burial=0.85), so the biologically novel alternative is the OPEN rocker-switch state.
  - Hypothesis     : A localized CB-CB cavity-gate distance CV averaged over the 8 tightest inter-helical close-contacts (6-9 A, the stitches holding the buried MFS cavity shut) will directly measure pocket gating with far higher per-atom gradient than a global RMSD/hinge projection. Pure pairwise distances are SE(3)-invariant and require no Kabsch, so no displacement is absorbed by alignment; beta becomes a signed A opening amplitude starting at 0. Positive beta pushes the gate contacts apart (outward/inward-facing open state); mild negative beta compacts further. Increasing num_particles to 8 and moderating fk_lambda fixes the SMC degeneracy.
  - Expected Effect: Achievement ratio should rise above 0.6 (vs 0.33-0.55), with high-beta states reaching pocket openness >0.30 and lining_Rg >15.5 A while preserving pass_rate >=0.90 (native physical potentials guard stereochemistry). PC1 remains monotonic; SMC min_ess should increase toward >1.25 with 8 particles and fk_lambda=1.5.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-1.0, 1.0, 2.0, 3.0]
Steering    : {"mode": "hybrid", "alpha": 35, "num_sampling_steps": 40, "num_particles": 8, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 3}
Validation  : {"name": "cavity_gate_cbcb_distance", "shape": [2], "elapsed_ms": 21.317897000699304, "grad_norm": 0.7168753147125244, "ref_cv_value": 0.0, "se3_max_diff": 0.0}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    pairs = [(141, 226), (255, 314), (60, 64), (262, 319), (262, 315), (60, 334), (17, 21), (215, 219)]
    ref = ref_coords.to(dev)
    dv = []
    rv = []
    for (a, b) in pairs:
        ia = ctx.residue_cb_indices([a]).to(dev)
        ib = ctx.residue_cb_indices([b]).to(dev)
        ca = coords[:, ia, :].squeeze(1)
        cb = coords[:, ib, :].squeeze(1)
        d = torch.sqrt(((ca - cb) ** 2).sum(dim=-1) + 1e-8)
        dv.append(d)
        ra = ref[ia, :].squeeze(0)
        rb = ref[ib, :].squeeze(0)
        rd = torch.sqrt(((ra - rb) ** 2).sum(dim=-1) + 1e-8)
        rv.append(rd)
    cur = torch.stack(dv, dim=-1).mean(dim=-1)
    refv = torch.stack(rv).mean()
    return cur - refv
