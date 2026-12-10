"""LLM-designed protein-specific Collective Variable.

Target ID   : P62593_aff
Round       : 1
CV Name     : pocket_rim_gate_distance
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T08:38:44Z
Description : Signed mean CB-CB separation (Angstrom) over the eight 6-9 A active-site rim contacts of P62593 that delimit the buried pocket mouth; measures the pocket-gate opening/closing coordinate directly, starting at 0.0 for the default prediction. SE(3)-invariant (internal distances only) and localized to the 16 gate CB atoms.

Rationale:
  - Diagnosis      : P62593 (263 aa, 57% structured, single PAE domain) has a deeply buried, closed active-site pocket: ray-cast burial=0.81, openness=0.19, median_hit=4.74 A, lining_Rg=7.39 A, SASA=516 A^2, with 14 residues in the 0-5 A shell (191/192/195/196/210/211/218/219/220/236/237/249/252/253). The critical CB-CB pairs spanning this rim all sit in a narrow 6.1-7.3 A band ((192,220)=6.09, (249,253)=6.25, (236,252)=6.50, (211,218)=6.58, (211,220)=6.82, (218,252)=6.93, (220,252)=7.29, (218,237)=7.33 A), i.e. the cleft mouth is pinched shut around the ligand. ANM top modes are domain_hinge (w=0.29) and two cavity_breathing modes (w=0.27, 0.19) whose hotspots (62-91, 201-203, 242-251) coincide exactly with these pocket-rim segments. Affinity is weak/marginal (affinity_pred_value=1.684 ~ 48 uM, affinity_probability_binary=0.254) despite high confidence (pLDDT=0.954, ipTM=0.884), consistent with the default prediction sitting in a mis-complementary gate state.
  - Hypothesis     : Because the protein is a single PAE domain, isotropic global RMSD would dissipate motion into surface loops (C=112 of 263 residues are coil) and clamp the two rim sub-lobes together. Instead the physically correct collective coordinate is the active-site rim gating coordinate: the mean CB-CB separation across the eight 6-9 A rim contacts that delimit the pocket mouth. Widening those contacts corresponds to the ANM cavity_breathing/domain_hinge opening of the Omega-loop / 237-250 rim arm away from the 191-220 wall; narrowing them corresponds to a tighter, more complementary closed gate. A signed mean-distance CV in Angstroms, referenced to the default prediction (starts exactly at 0.0), is SE(3)-invariant, concentrates force only on the 16 CB atoms of the gate, and leaves secondary structure and the rest of the scaffold free under Boltz-2 native physical potentials.
  - Expected Effect: Bidirectional beta sweep [-1.8, -0.9, +0.9, +1.8] A will separate particles into an opening branch and a closing branch. Success expected as: (1) at least one branch shifts the mean rim CB-CB distance by >0.7 A with an accompanying increase in pocket SASA (>516 A^2 for the open branch) and ray-cast openness >0.19; (2) RMSF localizes to the 62-91 and 236-253 hotspots rather than to terminal/surface coils; (3) complex pLDDT stays >0.90 with physical pass rate >80% (hybrid VDW/chiral terms + tstop=6 unguided refinement steps); (4) at least one beta state should preserve or improve affinity_probability_binary (>=0.25) and ipTM (>=0.88) relative to the 0.254/0.884 baseline, identifying the productive gate direction for Round 2.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-1.8, -0.9, 0.9, 1.8]
Steering    : {"mode": "hybrid", "alpha": 20, "num_sampling_steps": 40, "num_particles": 4, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 6}
Validation  : {"name": "pocket_rim_gate_distance", "shape": [2], "elapsed_ms": 3.898163999110693, "grad_norm": 0.7692399024963379, "ref_cv_value": 0.0, "se3_max_diff": 4.76837158203125e-07}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    rid = ctx.prot_res_id.to(dev)
    cbi = ctx.cb_idx.to(dev)
    nres = int(rid.shape[0])
    maxr = int(rid.max().item()) + 2
    table = torch.zeros(maxr, dtype=torch.long, device=dev)
    table[rid] = torch.arange(nres, device=dev)
    pri = [192, 220, 249, 253, 236, 252, 211, 218, 211, 220, 218, 252, 220, 252, 218, 237]
    aidx = torch.tensor(pri[0::2], dtype=torch.long, device=dev)
    bidx = torch.tensor(pri[1::2], dtype=torch.long, device=dev)
    a_atom = cbi[table[aidx]]
    b_atom = cbi[table[bidx]]
    def _gate(x):
        A = x.index_select(1, a_atom)
        B = x.index_select(1, b_atom)
        d = A - B
        dd = torch.sqrt((d * d).sum(dim=-1) + 1e-8)
        return dd.mean(dim=-1)
    val = _gate(coords)
    with torch.no_grad():
        ref_val = _gate(ref_coords.unsqueeze(0).to(dev))
    return val - ref_val
