"""LLM-designed protein-specific Collective Variable.

Target ID   : P62593_apo_v2
Round       : 3
CV Name     : pocket_lining_cb_closure
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T10:59:18Z
Description : SE(3)-invariant signed change of the mean CB-CB distance across the 8 critical opposing-jaw pocket-lining pairs (104-191, 245-249, 191-210, 79-107, 211-218, 45-210, 105-211, 212-245). Negative = cavity closure, positive = cavity opening. Encodes active-site cleft volume with a strong, pocket-localized coherent gradient instead of a diluted global hinge.

Rationale:
  - Diagnosis      : Round 2's global ANM mode-2 hinge push produced perfect PC1 monotonicity (rho=1.00, PC1=70.7%) and a clean directional pocket closure (openness 0.303->0.262->0.128->0.041 across beta -2..+2; lining Rg 9.86->7.93 A), confirming the functional coordinate is active-site CLOSURE. But targets under-achieved (0.69-0.88), extremes lost physical health (pass 0.60 at -2, 0.80 at +2, pLDDT ~0.78), and RMSF was diluted into off-pocket loops (61-93, 145-152, 171, 193-194). The +1 state was the cleanest (pass 1.00).
  - Hypothesis     : Because the motion is a genuine pocket-collapse axis, the correct CV is not a global hinge amplitude but the pocket's own geometric closure coordinate: the mean CB-CB distance across the 8 critical opposing-jaw touching pairs listed in the anatomy report (104-191, 245-249, 191-210, 79-107, 211-218, 45-210, 105-211, 212-245, all 6.2-7.0 A). These pairs directly report cavity size and generate a coherent per-atom gradient concentrated on the lining shell, so force is not wasted on surface loops. Relaying from the clean +1 (partially closed) state and pushing further closure with a gentler alpha should reach a well-formed holo-like closed apo state with lower strain than the round-2 +2 endpoint. Note the CV now indexes each residue individually so duplicated jaw residues (210) are not collapsed.
  - Expected Effect: Monotonic continuation of PC1 with mean jaw-pair contraction of ~0.3-0.5 A at the most negative beta; beta achievement > 0.85; pass_rate >= 0.90 and clash_rate < 0.10 (better than round 2's 0.15); pocket openness driven from 0.128 (relay) to < 0.06; and off-pocket RMSF hotspots (145-152, 171, 193-194) reduced relative to round 2 since the gradient is localized on the CAVITY 1 lining residues.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-1.0, -0.5, 0.5, 1.0]
Steering    : {"mode": "hybrid", "alpha": 25, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "pocket_lining_cb_closure", "shape": [2], "elapsed_ms": 4.889215997536667, "grad_norm": 0.6528687477111816, "ref_cv_value": 0.0, "se3_max_diff": 4.76837158203125e-07}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    res_a = [104, 245, 191, 79, 211, 45, 105, 212]
    res_b = [191, 249, 210, 107, 218, 210, 211, 245]
    ia_list = []
    ib_list = []
    for r in res_a:
        ia_list.append(ctx.residue_cb_indices([r]).to(dev).reshape(-1)[0])
    for r in res_b:
        ib_list.append(ctx.residue_cb_indices([r]).to(dev).reshape(-1)[0])
    ia = torch.stack(ia_list)
    ib = torch.stack(ib_list)
    a = coords[:, ia, :]
    b = coords[:, ib, :]
    diff = a - b
    d = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)
    cur = d.mean(dim=1)
    with torch.no_grad():
        r = ref_coords.to(dev)
        ra = r[ia, :]
        rb = r[ib, :]
        rd = torch.sqrt(((ra - rb) * (ra - rb)).sum(dim=-1) + 1e-8)
        ref_val = rd.mean()
    return cur - ref_val
