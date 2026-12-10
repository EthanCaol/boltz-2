"""LLM-designed protein-specific Collective Variable.

Target ID   : P62593_apo
Round       : 1
CV Name     : rim_gate_aperture
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T08:26:34Z
Description : Signed change (in Angstrom) of the mean Cbeta-Cbeta distance across the apo-cavity mouth of P62593: 7 residues of the N-terminal/100s rim (45,48,79,80,104,105,107) versus 14 residues of the C-terminal rim (191,192,194,210-214,241,242,243,245,248,249). Measures the hinge/breathing gate aperture of the 376 A^3 apo cavity; starts at 0.0 on the Boltz-2 reference so beta values are literal Angstrom openings (+) or closings (-).

Rationale:
  - Diagnosis      : P62593_apo is a single-domain 263-aa protein (mean PAE 1.84 A, pLDDT 0.981, pTM 0.976) with NO inter-domain PAE blocks, so the accessible alternative state is not a domain swap but an intra-domain hinge/cavity-breathing motion. ANM corroborates: mode 1 (w=0.28, 'cavity_breathing', hotspots 71-76, 85-91, 201-203) and mode 2 (w=0.27, collectivity 0.54, 'domain_hinge', hotspots 9-16, 82-91, 242-247) both act on the same distal rim that borders the apo pocket. The pocket ray-cast is burial=0.65 / openness=0.35 with SASA=1324 A^2 and a 376 A^3 cavity whose lining is split between an N-terminal/100s rim (45, 48, 79, 80, 104, 105, 107, 141-146) and a C-terminal rim (191-194, 210-218, 241-249), with critical CB-CB contacts across the mouth at 6.20-6.71 A (104-191 6.21, 191-210 6.31, 79-107 6.40, 45-210 6.71, 216-248 6.69, 211-218 6.56). These short cross-mouth Cbeta contacts mark the two rims of a closable gate, and the 242-247 ANM hotspot overlaps the C-terminal rim exactly. Isotropic global RMSD would waste force on 117 coil/surface residues and average out the cleft direction, so a bespoke rim-rim gap CV is required.
  - Hypothesis     : The native functional transition of this apo enzyme is a hinge/breathing motion in which the C-terminal rim (191-249) rotates/separates away from the N-terminal+100s rim (45-107) about a pivot near the 82-91 ANM hotspot, opening (or closing) the 376 A^3 partially-open cavity. A differentiably computable, SE(3)-invariant collective variable is the mean Cbeta-Cbeta distance over all cross-rim pairs between the two rim sets (98 pairs): it is a pure internal-coordinate measure of the gate aperture, its gradient is distributed over both full rigid rims (so the motion is a coherent hinge rather than a single-loop distortion), and it starts exactly at 0.0 when referenced to Boltz-2's default prediction, making signed Angstrom beta targets directly interpretable. Because we cannot know a priori whether the unseen alternative state is more open or more closed than the default apo prediction (the default may already be partially open at openness=0.35), we sweep bidirectionally at +/-1 and +/-2 A.
  - Expected Effect: Particles at beta=+1.0/+2.0 should widen the rim-rim Cbeta gap by 1-2 A (cavity 1 volume up toward 450-550 A^3, SASA +100-250 A^2), while beta=-1.0/-2.0 should narrow the gate toward closure (burial up, openness down toward 0.2). RMSF should localize to the rim segments 79-107, 191-194 and 210-249 with hotspots matching ANM modes 1-2; core H/E residues should move <1.0 A (secondary structure preserved). Expect PCA of the 4x5=20 samples to separate into at least two discrete clusters along PC1 (>=60% variance) with >=80% geometric/physical pass rate in hybrid mode, and mean pLDDT retained above ~0.95.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-2.0, -1.0, 1.0, 2.0]
Steering    : {"mode": "hybrid", "alpha": 20, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "rim_gate_aperture", "shape": [2], "elapsed_ms": 49.74205599864945, "grad_norm": 0.5839080214500427, "ref_cv_value": 2.86102294921875e-06, "se3_max_diff": 9.5367431640625e-07}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    sideA = [45, 48, 79, 80, 104, 105, 107]
    sideB = [191, 192, 194, 210, 211, 212, 213, 214, 241, 242, 243, 245, 248, 249]
    ia = ctx.residue_cb_indices(sideA).to(dev)
    ib = ctx.residue_cb_indices(sideB).to(dev)
    ca = coords[:, ia, :]
    cb = coords[:, ib, :]
    diff = ca.unsqueeze(2) - cb.unsqueeze(1)
    dmat = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)
    val = dmat.mean(dim=2).mean(dim=1)
    rc = ref_coords.to(dev)
    with torch.no_grad():
        rca = rc[ia, :].unsqueeze(0)
        rcb = rc[ib, :].unsqueeze(0)
        rdiff = rca.unsqueeze(2) - rcb.unsqueeze(1)
        rdmat = torch.sqrt((rdiff * rdiff).sum(dim=-1) + 1e-8)
        ref_val = rdmat.mean().detach()
    return val - ref_val
