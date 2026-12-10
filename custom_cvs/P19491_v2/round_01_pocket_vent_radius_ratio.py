"""LLM-designed protein-specific Collective Variable.

Target ID   : P19491_v2
Round       : 1
CV Name     : pocket_vent_radius_ratio
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T06:48:55Z
Description : Ratio of the current mean radial distance of ligand-lining Cbeta atoms to their own centroid versus the same quantity in the Boltz-2 reference. Dimensionless, SE(3)-invariant, starts at 1.0; increasing beta dilates/opens the buried intra-domain pocket shell while the structured core is separately restrained.

Rationale:
  - Diagnosis      : P19491_v2 is a single 263-aa domain (mean_plddt 0.968, mean_pae 2.74) with an intra-domain ligand sitting in a strongly closed, buried pocket (burial=0.87, openness=0.13, SASA=326.6 Å², lining_Rg=7.96 Å over 13 shell residues). The tight CB–CB contacts in the pocket wall (61–90 at 6.05 Å, 91–220 at 6.14 Å, 138–174 at 6.54 Å, 89–195 at 6.89 Å, 195–220 at 8.10 Å) indicate the default x0_hat is packed into a closed/ventilated-inaccessible state. ANM modes are all low-collectivity local_loop (mode1 collectivity 0.14, hotspots 24–26), i.e. no large-scale domain hinge is available, so a global isotropic RMSD push would only dissipate motion into surface loops and distorted secondary structure rather than open the pocket.
  - Hypothesis     : Because there is only one domain and the dynamics are local-loop/local-side-chain, the biologically accessible escape from the closed state is a pocket-remodeling/vent dilation of the 13-residue ligand lining shell (plus relief of the sterically tight CB–CB contacts in the wall). I therefore define a custom collective variable equal to the mean radial distance of the pocket-lining Cβ atoms to their own centroid (a pocket 'vent radius', SE(3)-invariant, ratio-normalized to the reference so it starts at 1.0). Sweeping its harmonic target to 1.03–1.14 dilates the lining shell by 3–14% while a flat-bottom RMSD restraint on the DSSP-structured core (aligned and subset on the same rigid H/E atoms) holds the scaffold and secondary structure fixed. Hybrid mode with native physical potentials preserves VDW/chirality while the pocket opens, and 8 unguided trailing steps re-refine backbone geometry.
  - Expected Effect: Pocket lining mean radial radius should increase by 0.3–1.1 Å (ratio 1.03–1.14), open-vent SASA to rise from ~327 Å² toward 400–500 Å² and ray-cast burial to drop from 0.87 toward 0.75–0.80; core Cα RMSD relative to the reference should remain ≤1.0 Å (flat-bottom satisfied); ligand should stay intra-domain and in contact with most lining residues (ligand_iptm ≳0.9); geometric/physical pass rate should stay >85% at tstop=8 for the lower beta values.

Potential   : {"kind": "harmonic", "beta": 1.03, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 5}
Beta Values : [1.03, 1.06, 1.1, 1.14]
Steering    : {"mode": "hybrid", "alpha": 10, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "boltz2_default", "tstart": 40, "tstop": 8}
Validation  : {"name": "pocket_vent_radius_ratio", "shape": [2], "elapsed_ms": 14.592038001865149, "grad_norm": 0.05287730321288109, "ref_cv_value": 1.0, "se3_max_diff": 0.0}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    B = coords.shape[0]
    cb = ctx.cb_idx.to(dev)
    if ctx.lining_idx is not None and ctx.lining_idx.numel() >= 6:
        idx = ctx.lining_idx.to(dev)
    else:
        ss_mask = ctx.ss_res_mask.to(dev)
        idx = cb[ss_mask]
    n = idx.numel()
    if n > 40:
        step = n // 40 + 1
        idx = idx[::step]
    pts = coords[:, idx, :]
    cen = pts.mean(dim=1, keepdim=True)
    diff = pts - cen
    r = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)
    val = r.mean(dim=-1)
    with torch.no_grad():
        ref_pts = ref_coords.to(dev)[idx].unsqueeze(0)
        ref_cen = ref_pts.mean(dim=1, keepdim=True)
        ref_diff = ref_pts - ref_cen
        ref_r = torch.sqrt((ref_diff * ref_diff).sum(dim=-1) + 1e-8)
        ref_val = ref_r.mean(dim=-1)
    out = val / (ref_val + 1e-8)
    return out
