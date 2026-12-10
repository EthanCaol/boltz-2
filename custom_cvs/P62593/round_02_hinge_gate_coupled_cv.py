"""LLM-designed protein-specific Collective Variable.

Target ID   : P62593
Round       : 2
CV Name     : hinge_gate_coupled_cv
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T07:34:43Z
Description : Signed change (A) of a coupled pocket-gate / ANM-hinge coordinate: 0.6 * mean CB-CB cross-distance between pocket wall X (191,192,195,196,210,211,218,219,220) and wall Y (236,237,249,252,253) plus 0.4 * mean CB-CB cross-distance between the ANM mode-1 hinge segment (82-91) and the C-terminal wall helix (240,243,246,249,252,253). Purely internal distances, so SE(3) invariant; reference-subtracted so beta=0 equals the Boltz-2 default state.

Rationale:
  - Diagnosis      : Round 1 gate-width CV gave a clean monotonic PC1 (78.6%, rho=1.00), pocket-localized RMSF (share 0.37, hotspots 190-203 and 243-257) and graded opening (lining_Rg 7.42 -> 9.13 A), but (i) min_ess=1.022 with 36 resamples flags severe SMC particle degeneracy, (ii) clash_rate=0.12 and achievement ratios only 0.81-0.89 show gradient loss/over-steep selection, and (iii) the CV is purely pocket-local while ANM mode 1 (domain_hinge, hotspots 82-91 and 242-251) only overlaps PC1 at max_cos=0.36, so ligand COM was pushed 3.5-5 A (near-ejection) instead of a coordinated hinge remodel.
  - Hypothesis     : The pocket is a closed, buried intra-domain cleft whose opening is mechanically coupled to the dominant ANM hinge: the 82-91 hinge segment swings relative to the C-terminal helix block 240-253 that forms the distal pocket wall. A single CV combining the validated inter-wall gate distance with the ANM-mode-1 hinge arm (82-91 centroid to 240-253 centroid) should drive a physiological hinge-breathing opening, distribute strain between the gate walls and the hinge instead of only shearing the walls, and keep the ligand seated by moving the distal wall as a rigid body rather than diluting motion into loop flips. Repairing SMC (6 particles, fk_lambda=1.2, ESS 0.35, fk_ll_weight=0.0) and tightening grad_clip should recover the lost 10-19% of target displacement while lowering clashes.
  - Expected Effect: Achievement ratios above 0.95 on the new combined A-scale CV; clash_rate below 0.06 and pass_rate above 0.92 (native physical potentials plus tstop=6 unguided refinement); min_ess above 1.5 with fewer resamples; PC1 stays above 70% and monotonic (rho approx 1.0); RMSF mass redistributes so that residues 82-91 gain RMSF (about 0.6-1.2 A) alongside 190-203/243-257 hotspots; ligand COM displacement kept below 3.5 A at positive beta while pocket lining_Rg spans roughly 7.0-9.0 A, giving an open and a compact branch with distinct pocket geometries.

Potential   : {"kind": "harmonic", "beta": 0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-1.2, -0.6, 0.8, 1.6, 2.4]
Steering    : {"mode": "hybrid", "alpha": 30, "num_sampling_steps": 40, "num_particles": 6, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 6}
Validation  : {"name": "hinge_gate_coupled_cv", "shape": [2], "elapsed_ms": 4.890232001343975, "grad_norm": 0.556803822517395, "ref_cv_value": 0.0, "se3_max_diff": 1.9073486328125e-06}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device

    wallX = [191, 192, 195, 196, 210, 211, 218, 219, 220]
    wallY = [236, 237, 249, 252, 253]
    hingeN = [82, 83, 84, 85, 86, 87, 88, 89, 90, 91]
    cterm = [240, 243, 246, 249, 252, 253]

    ix = ctx.residue_cb_indices(wallX).to(dev)
    iy = ctx.residue_cb_indices(wallY).to(dev)
    ih = ctx.residue_cb_indices(hingeN).to(dev)
    ic = ctx.residue_cb_indices(cterm).to(dev)

    def mean_cross(c, a_idx, b_idx):
        A = c[:, a_idx, :]
        Bg = c[:, b_idx, :]
        d = A.unsqueeze(2) - Bg.unsqueeze(1)
        dist = torch.sqrt((d * d).sum(dim=-1) + 1e-8)
        return dist.mean(dim=1).mean(dim=1)

    gate = mean_cross(coords, ix, iy)
    arm = mean_cross(coords, ih, ic)

    with torch.no_grad():
        r = ref_coords.to(dev).unsqueeze(0)
        gate_ref = mean_cross(r, ix, iy)
        arm_ref = mean_cross(r, ih, ic)
        ref_val = (0.6 * gate_ref + 0.4 * arm_ref).reshape(())

    val = 0.6 * gate + 0.4 * arm
    return val - ref_val.detach()
