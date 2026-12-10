"""LLM-designed protein-specific Collective Variable.

Target ID   : P79345
Round       : 1
CV Name     : cleft_aperture_cb_pairmean
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T08:55:47Z
Description : Mean Cbeta-Cbeta distance across the 8 tight pocket-mouth lining pairs (20-36, 36-96, 96-100, 96-128, 101-128, 56-64, 56-66, 105-126) that span the domain_hinge cleft of P79345; returned as a signed angstrom change relative to the Boltz-2 reference so harmonic beta targets are directly in Angstroms of cleft opening (+) or closure (-).

Rationale:
  - Diagnosis      : P79345 is a compact 130-residue, beta-rich single-domain protein (E=66, 0 helices) whose ligand sits in a `closed_buried` intra-domain pocket (burial=0.79, openness=0.21, SASA=695 Å^2). All three ANM modes are classified `domain_hinge` with modest collectivity (0.51-0.61) and hotspots clustered at 97-103, 84-86, 59-64, 32-34 — i.e. two beta-sheet-rich lobes hinging about a cleft that constitutes the pocket mouth. The report explicitly lists 8 short 'critical CB-CB pairs' at 6.0-6.7 Å spanning exactly this cleft (20-36, 36-96, 96-100, 96-128, 101-128, 56-64, 56-66, 105-126), confirming a tense, tightly packed pocket mouth. Since the default prediction is closed/buried, the unseen alternative state could lie either toward opening (+) or further compaction/closure (-), so the beta sweep must be bidirectional.
  - Hypothesis     : The functional degree of freedom is the inter-lobe cleft aperture: a rigid-body hinge rotation of lobe B (beta-sheet block ~ residues 84-130) relative to lobe A (~residues 20-66) about the 56-66/96-100 pivot. Isotropic global RMSD would dissipate energy into the 64 unstructured/loop residues; instead, a direct differentiable cleft-aperture CV — the mean Cβ-Cβ distance over the 8 tight lining pairs that span the pocket mouth — cleanly couples to the hinge coordinate. Because keypairs are sub-7 Å, an increase is pocket opening (ligand release/entry competent) and a decrease is a deeper closed basin.
  - Expected Effect: Beta = +1.0/+2.0 Å should open the cleft by ~1-2 Å mean pair distance (pocket SASA up, burial fraction down toward 0.55-0.65) via rigid hinge swing of the 84-130 sheet block, while beta = -1.0/-2.0 Å compacts the mouth and tests a deeper closed basin. Expect PCA to show a single dominant inter-lobe hinge mode (PC1 > 60% variance), RMSF concentrated at hotspots 59-64, 84-86, 97-103 rather than termini, physical pass rate >= 0.80 (hybrid mode + native VDW/chiral potentials), and ipTM/affinity not collapsing at moderate +1.0 Å.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-2.0, -1.0, 1.0, 2.0]
Steering    : {"mode": "hybrid", "alpha": 25, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "cleft_aperture_cb_pairmean", "shape": [2], "elapsed_ms": 23.118121000152314, "grad_norm": 0.6464990377426147, "ref_cv_value": 0.0, "se3_max_diff": 0.0}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    cb = ctx.cb_idx.to(dev).long()
    res_ids = ctx.prot_res_id.to(dev).long()
    ref = ref_coords.to(dev)

    pairs = [(20, 36), (36, 96), (96, 100), (96, 128),
             (101, 128), (56, 64), (56, 66), (105, 126)]

    ii = []
    jj = []
    for a, b in pairs:
        ma = (res_ids == a)
        mb = (res_ids == b)
        if bool(ma.any()) and bool(mb.any()):
            ii.append(int(torch.nonzero(ma, as_tuple=False).flatten()[0]))
            jj.append(int(torch.nonzero(mb, as_tuple=False).flatten()[0]))
    if len(ii) == 0:
        return torch.zeros(coords.shape[0], device=dev, dtype=coords.dtype)

    ai = cb[torch.tensor(ii, device=dev, dtype=torch.long)]
    aj = cb[torch.tensor(jj, device=dev, dtype=torch.long)]

    cur = coords[:, ai, :] - coords[:, aj, :]
    d_cur = torch.sqrt((cur * cur).sum(dim=-1) + 1e-8)
    val = d_cur.mean(dim=-1)

    with torch.no_grad():
        rcur = ref[ai, :] - ref[aj, :]
        d_ref = torch.sqrt((rcur * rcur).sum(dim=-1) + 1e-8)
        ref_val = d_ref.mean()

    return val - ref_val
