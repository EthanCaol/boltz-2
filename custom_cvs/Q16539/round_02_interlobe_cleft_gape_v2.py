"""LLM-designed protein-specific Collective Variable.

Target ID   : Q16539
Round       : 2
CV Name     : interlobe_cleft_gape_v2
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T08:13:29Z
Description : Mean Cbeta-Cbeta distance (Angstrom) across the ligand-lined inter-lobe cleft between the N-lobe pocket-shell (35,38,51,52,53,71,75,84,86,104,105,106,107,108,109) and a now-balanced C-lobe pocket-shell (154,155,167,168,170,173: catalytic segment, DFG motif, gatekeeper-adjacent). Returned as a signed change relative to ref_coords (0.0 at reference), so beta_values are in Angstroms of cleft opening(+)/closing(-). Fully SE(3)-invariant (internal pair distances only); ignores distal C-terminal tail and surface loops to concentrate steering on the functional pocket.

Rationale:
  - Diagnosis      : Round 1 confirmed the interlobe cleft-gape CV drives clean monotonic bidirectional pocket breathing (lining_Rg 7.68→8.88 Å, PC1=40.6%, beta monotonicity ρ=1.00, target achievement 0.75–0.98). Two defects: (1) physical quality collapses on the open side — pass_rate=0.40 and clash/break spike at β=+2.5, indicating the strong harmonic opening over-strains the cleft during low-noise steps; (2) off-pocket RMSF dilution — global RMSF 0.68 Å is dominated by the distal C-terminal tail 354–360 (4.57 Å, 19 Å from ligand) rather than the pocket, and PC1–ANM overlap is only 0.48.
  - Hypothesis     : The +2.5 opening exceeds the physically accessible cleft expansion, forcing inter-shell strain/clashes at late diffusion steps. Capping the open target at +2.0, expanding the C-lobe shell (adding pocket-adjacent 170,173) to better define the gape, leaving more unguided refinement (tstop=8) to relax stereochemistry, and tightening grad clipping should preserve the cavity-breathing pathway while restoring high structural quality and concentrating displacement on the pocket cleft rather than the flexible tail.
  - Expected Effect: pass_rate ≥0.9 at all targets (vs 0.40 at the previous open extreme), clash_rate <0.05, break_rate <0.10; open state β=+2.0 reaching lining_Rg ≈ 8.7–8.9 Å with pass>0.8; closed state β=-2.0 at lining_Rg ≈ 7.7 Å; PC1 monotonicity ρ≥0.9 with higher PC1–ANM overlap as motion localizes to the inter-lobe cleft.

Potential   : {"kind": "harmonic", "beta": 0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-2.0, -1.0, 1.0, 2.0]
Steering    : {"mode": "hybrid", "alpha": 30, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 8}
Validation  : {"name": "interlobe_cleft_gape_v2", "shape": [2], "elapsed_ms": 4.0170399988710415, "grad_norm": 0.6076455116271973, "ref_cv_value": 0.0, "se3_max_diff": 0.0}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    lobe1_res = [35, 38, 51, 52, 53, 71, 75, 84, 86, 104, 105, 106, 107, 108, 109]
    lobe2_res = [154, 155, 167, 168, 170, 173]
    idx1 = ctx.residue_cb_indices(lobe1_res).to(dev)
    idx2 = ctx.residue_cb_indices(lobe2_res).to(dev)

    def gape(c):
        p1 = c[:, idx1, :]
        p2 = c[:, idx2, :]
        diff = p1.unsqueeze(2) - p2.unsqueeze(1)
        dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)
        return dist.mean(dim=(1, 2))

    val = gape(coords)
    with torch.no_grad():
        ref_val = gape(ref_coords.unsqueeze(0)).squeeze(0)
    return val - ref_val
