"""LLM-designed protein-specific Collective Variable.

Target ID   : P62593_apo
Round       : 2
CV Name     : hinge_gate_aperture_v2
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T08:28:56Z
Description : Signed change (Angstrom, starts at 0.0 on the Boltz-2 reference) of a blended hinge-gate aperture for the 376 A^3 apo cavity of P62593: 0.5 * mean Ca/Cb-Cb distance over all cross-mouth pairs between the N-side rim (45,48,79,80,104,105,107) and the C-side rim (191,192,194,210,211,212,213,214,241,242,243,245,248,249), plus 0.5 * the centroid-to-centroid distance between the two rim groups. The centroid term gives a coherent lever-arm that moves each rim as a rigid unit, reducing cancellation and gradient dilution seen with the pure 98-pair mean in round 1. Strictly SE(3)-invariant (internal distances only).

Rationale:
  - Diagnosis      : Round 1: rim_gate_aperture was directionally correct (PC1=72.1%, PC1_beta_monotonicity=1.00, lining_Rg 9.471/9.622/9.954/10.176 across beta -2/-1/+1/+2, openness 0.012-0.059 monotonic, PC1-ANM max_cos=0.655 vs mode 2 domain_hinge) and physically clean (pass=1.00, clash=0.00, break=0.00, pLDDT>=0.975), BUT achievement ratios were only 0.47/0.45/0.45/0.52 (actual -0.93,-0.45,+0.45,+1.04 A for beta -2,-1,+1,+2) -> flag under_achieved_beta. Global Ca RMSF is just 0.28 A with 61% of the signal in the coil-rich segment 67-92 (mean 0.61 A, peak 1.12 A), i.e. hinge motion is partially dissipating into one flexible rim loop instead of separating the two gate rims coherently. Physical headroom is essentially untouched (zero clashes), so stronger steering is safe.
  - Hypothesis     : The dominant collective motion (ANM mode 2, domain_hinge, hotspots 82-91/242-247/9-16; mode 1 cavity_breathing at 85-91/201-203) is a genuine two-rim breathing/hinge of the 376 A^3 apo cavity, and the CB-CB gate aperture is the correct collective coordinate. The amplitude shortfall is a gradient-strength problem on a 263-aa protein: alpha=20 with boltz2_default gamma and 98-pair averaging leaves per-atom gradients too weak once the denoiser reasserts the reference basin in the final low-noise steps. Fix: (1) reformulate the CV as 0.5*mean cross-rim CB-CB distance + 0.5*rim-centroid separation (Ka=7 vs Kb=14 atoms) so the 'lever arm' term drives the whole rim rigidly and is less cancelation-prone than a pure 98-pair mean; (2) raise alpha to 45 with cosine_log decay and keep gamma always_nonzero down to tstop=2 so the potential survives the conformational-separation phase; (3) widen beta to +/-2 and +/-4 A so the boosted gradient converts into genuinely larger gate excursions rather than saturating at ~1 A.
  - Expected Effect: Achievement ratio should rise from ~0.45-0.52 to 0.7-0.9 (i.e. actual apertures of roughly +/-1.5 to +/-3.5 A at beta +/-2/+/-4), RMSF should increase from 0.28 A to ~0.6-1.0 A while becoming more evenly distributed between the N-side rim (45-48,104-107) and C-side rim (191-194,210-214,241-249) rather than dominated by loop 67-92; lining_Rg should spread from 9.47-10.18 A to roughly 9.2-10.7 A with openness reaching ~0.08-0.15 at beta=4; PC1 should stay >=70% with monotonicity 1.0 and PC1-ANM cos rising above 0.65; physical pass rate should stay >=0.9 (clash/break 0, pLDDT >=0.96) thanks to hybrid native potentials and grad_clip 1.5.

Potential   : {"kind": "harmonic", "beta": 0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-4.0, -2.0, 2.0, 4.0]
Steering    : {"mode": "hybrid", "alpha": 45, "num_sampling_steps": 40, "num_particles": 6, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 2}
Validation  : {"name": "hinge_gate_aperture_v2", "shape": [2], "elapsed_ms": 7.893078000051901, "grad_norm": 0.6036427617073059, "ref_cv_value": 0.0, "se3_max_diff": 9.5367431640625e-07}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    ref = ref_coords.to(dev)

    res_a = [45, 48, 79, 80, 104, 105, 107]
    res_b = [191, 192, 194, 210, 211, 212, 213, 214, 241, 242, 243, 245, 248, 249]

    idx_a = ctx.residue_cb_indices(res_a).to(dev)
    idx_b = ctx.residue_cb_indices(res_b).to(dev)

    def aperture(x):
        # x: [B, M, 3]
        A = torch.index_select(x, 1, idx_a)
        B = torch.index_select(x, 1, idx_b)
        diff = A.unsqueeze(2) - B.unsqueeze(1)
        d = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)
        mean_pair = d.reshape(d.shape[0], -1).mean(dim=1)
        ca = A.mean(dim=1)
        cb = B.mean(dim=1)
        dc = torch.sqrt(((ca - cb) * (ca - cb)).sum(dim=-1) + 1e-8)
        return 0.5 * mean_pair + 0.5 * dc

    val = aperture(coords)
    with torch.no_grad():
        ref_val = aperture(ref.unsqueeze(0)).reshape(())
    return val - ref_val
