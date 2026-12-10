"""LLM-designed protein-specific Collective Variable.

Target ID   : mdfA_transporter_v2
Round       : 2
CV Name     : pocket_lining_spread
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T10:11:11Z
Description : Signed change (Angstrom) in the mean pairwise Cbeta-Cbeta distance among the apo-cavity lining residues (union of the three detected cavities, ~36 residues). Purely interatomic, hence exactly SE(3)-invariant. Directly measures radial breathing/opening of the buried MFS pocket lumen: positive = cavity expands toward holo-like outward states, negative = cavity tightly closes.

Rationale:
  - Diagnosis      : Round 1 (global ANM-mode-1 projection, alpha=45) yielded a clean, physically healthy ensemble (pass_rate=0.97, break_rate=0) with a monotonic openness trend (0.094 -> 0.184), but under-achievement was severe (achievement 0.23-0.49) and PC1 decorrelated from ANM1 (max_cos=0.336). Critically, RMSF concentrated in distal surface/terminal elements (24-47 peak 5.22 A, 356-366, 85-97) instead of the buried pocket (ref lining_Rg changed only 14.83 -> 14.94 even at beta=3), i.e. 387-atom gradient dilution wasted force on flexible loops. min_ess=1.0 flags SMC degeneracy as a secondary failure.
  - Hypothesis     : The dominant cavity_breathing mode moves the N/C helical bundles, but a 387-atom projection dilutes per-atom force. I replace it with a pocket-localized, alignment-free CV: the signed change in mean pairwise Cbeta-Cbeta distance over the 36 apo-cavity lining residues (union of Cavities 1-3). Aggregating only ~36 atoms gives ~10x larger per-atom gradients, so the steering energy is spent on the 2000 A^3 closed_buried pocket microenvironment and its coupled helices rather than surface termini. Using ONLY interatomic distances makes it exactly SE(3)-invariant (no Kabsch absorption of displacement). Round 1 showed positive beta monotonically increases openness, so I relay onto the beta=3 (most open) Round-1 state and sweep bidirectionally from there: negative betas pull the lumen closed past the default, positive betas push further into the open holo-like rocker-switch basin, doubling the explored range along the hinge coordinate.
  - Expected Effect: Target achievement should rise well above 0.5 with RMSF redistributed onto the cavity-lining helices (13-21, 45-65, 106-141, 252-274, 314-348) and reduced terminal RMSF; lining_Rg should track beta far more strongly than the 14.43-14.95 plateau of Round 1, and openness should exceed 0.18 at the highest beta. PC1_beta_monotonicity should improve toward >0.8. Physical pass_rate target >=0.85 and min_ess >1.25 via num_particles=6, fk_ll_weight=0.0, fk_lambda=1.0.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-3.0, -2.0, -1.0, 2.0, 3.0, 4.0]
Steering    : {"mode": "hybrid", "alpha": 25, "num_sampling_steps": 40, "num_particles": 6, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 3}
Validation  : {"name": "pocket_lining_spread", "shape": [2], "elapsed_ms": 6.835082000179682, "grad_norm": 0.3087531328201294, "ref_cv_value": 0.0, "se3_max_diff": 1.9073486328125e-06}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    lining_res = torch.tensor([13, 16, 17, 20, 21, 45, 48, 49, 52, 56, 57, 60, 50, 53, 54, 192, 193, 195, 196, 197, 199, 200, 201, 25, 26, 28, 29, 31, 32, 33, 35, 36, 37, 38, 152], dtype=torch.long, device=dev)
    cb_idx = ctx.cb_idx.to(dev)
    prot_res = ctx.prot_res_id.to(dev)
    mask = torch.isin(prot_res, lining_res)
    if mask.sum().item() >= 6:
        sel = cb_idx[mask]
    else:
        sel = cb_idx

    def spread(p):
        p2 = (p * p).sum(dim=-1)
        sq = p2.unsqueeze(2) + p2.unsqueeze(1) - 2.0 * torch.bmm(p, p.transpose(1, 2))
        sq = torch.clamp(sq, min=1e-8)
        d = torch.sqrt(sq)
        k = p.shape[1]
        total = d.sum(dim=(1, 2)) - d.diagonal(dim1=1, dim2=2).sum(dim=-1)
        return total / (k * (k - 1))

    cur = spread(coords[:, sel, :])
    with torch.no_grad():
        ref_pts = ref_coords.to(dev)[sel, :].unsqueeze(0)
        ref_val = spread(ref_pts)[0].detach()
    return cur - ref_val
