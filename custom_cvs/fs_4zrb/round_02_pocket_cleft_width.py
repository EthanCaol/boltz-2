"""LLM-designed protein-specific Collective Variable.

Target ID   : fs_4zrb
Round       : 2
CV Name     : pocket_cleft_width
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T09:41:30Z
Description : Signed Angstrom change of the apo pocket cleft width, computed as the distance between the CB-atom centroids of the two cavity walls (residues 49-65 vs 117-123). Captures the critical cross-wall CB-CB contacts that define the partially-open cavity; 0.0 at the Boltz-2 reference. Positive beta = pocket opening, negative = closing. SE(3)-invariant (pure internal distance), localized to 21 residues to avoid whole-backbone force dilution/disruption.

Rationale:
  - Diagnosis      : Round 1 collapsed: physical pass_rate=0.00, break_rate=1.00, RMSF~2682 A, plddt_collapse. Target betas +-2..3.5 produced actual CV values of -21 to +72 A (6-36x overshoot), proving the all-atom ANM mode-1 field CV was on a tens-of-A scale and alpha=25 with loose clipping saturated per-atom forces and wrecked the backbone. PC1-ANM overlap only 0.093 and PC1 beta monotonicity 0.486 confirm mode-1 was a poor descriptor. Pocket is a partially_open apo cavity lined by walls 49-65 and 117-123 with critical cross-wall CB-CB contacts (49-65:6.02A, 52-117:6.06A, 64-120:6.02A, 62-123:6.35A).
  - Hypothesis     : A localized, directional pocket cleft-width CV = distance between the CB centroids of cavity wall 1 (residues 49-65) and wall 2 (residues 117-123) directly encodes those cross-wall contacts and the true hinge/cavity-breathing coordinate. Because it acts on only 21 residues, is a pure internal distance (automatic SE(3) invariance), and returns a signed A-scale change starting at 0.0, the beta targets stay on the CV's native scale instead of overshooting by 20A. Conservative alpha plus tight gradient clipping, tstop=8 unguided refinement, and hybrid native physical potentials should preserve backbone geometry while opening/closing the pocket.
  - Expected Effect: Break_rate should drop from 1.00 toward ~0, pass_rate rise from 0.00 toward >0.6, RMSF collapse from ~2682 A to <10 A, and cleft width progress monotonically across beta [-1.5 -> +1.5 A]. PC1 beta monotonicity expected to exceed 0.7 with no pLDDT collapse; lining_Rg becomes finite (not thousands of A) and pocket openness varies with beta rather than saturating at 1.0.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-1.5, -0.75, 0.75, 1.5]
Steering    : {"mode": "hybrid", "alpha": 20, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 8}
Validation  : {"name": "pocket_cleft_width", "shape": [2], "elapsed_ms": 50.075095998181496, "grad_norm": 0.6546536684036255, "ref_cv_value": 0.0, "se3_max_diff": 1.9073486328125e-06}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    wall1 = [49, 50, 51, 52, 53, 54, 56, 57, 60, 61, 62, 63, 64, 65]
    wall2 = [117, 118, 119, 120, 121, 122, 123]
    idx1 = ctx.residue_cb_indices(wall1).to(dev)
    idx2 = ctx.residue_cb_indices(wall2).to(dev)

    def width(c):
        c1 = c[:, idx1, :].mean(dim=1)
        c2 = c[:, idx2, :].mean(dim=1)
        d = c1 - c2
        return torch.sqrt((d * d).sum(dim=-1) + 1e-8)

    val = width(coords)
    with torch.no_grad():
        ref_val = width(ref_coords.unsqueeze(0))
    return val - ref_val.squeeze(0)
