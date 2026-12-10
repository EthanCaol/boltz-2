"""LLM-designed protein-specific Collective Variable.

Target ID   : P19491
Round       : 1
CV Name     : pocket_rim_radial_expansion
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T06:35:34Z
Description : Mean Cbeta-to-pocket-centre radius of the ligand-lining shell minus its reference value, in Angstrom. Rigid-motion invariant (radial distances about the ligand centroid), so gradients act only on the ~14 pocket-rim atoms and directly open the closed/buried ligand site without Kabsch absorption.

Rationale:
  - Diagnosis      : P19491 is a single compact 263-residue domain (structured fraction 0.52; H=91, E=47) whose default Boltz-2 prediction places the 18-atom ligand in a tightly closed, deeply buried site: ray-cast burial=0.88, openness=0.12, median_hit=4.75 Å, ligand-facing SASA only 371 Å², with a dense 14-residue 0–5 Å Cβ shell (lining_Rg=7.92 Å). All three ANM modes are 'local_loop' with very low collectivity (0.02–0.21), so there is no evidence for a large domain hinge — the accessible mechanics are local gate/loop-lid motions around the pocket mouth. Critically, the short Cβ–Cβ gate contacts cluster on residue 91 (91-220:6.15 Å, 91-142:6.19 Å, 61-91:7.35 Å, 91-96:7.70 Å) plus the 61/90, 138/174, 89/195, 174/196 pairs, i.e. a network of sub-6.5 Å lid–wall contacts that physically seals the pocket. Global all-atom RMSD would be diluted by the 263-residue rigid scaffold and would leak force into surface loops.
  - Hypothesis     : The closed/buried pocket state is maintained by a compact lid-helix/loop cluster (residues ~61, 89–96, 138–142, 174, 195–196, 220) whose Cβ–Cβ distances are at van-der-Waals contact range. The biologically plausible alternative conformation is a modest outward radial expansion of this Cβ shell relative to the ligand/pocket centroid — a 'pocket-rim opening' that increases the mean Cβ-to-pocket-centre radius by a few tenths of an Å per residue, progressively breaking the 61-90/91-96/91-142/91-220 gate contacts while leaving the structured core (91 H + 47 E residues) internally invariant. Because this CV is a radial shell-mean around the ligand centroid it is exactly rigid-motion invariant (no Kabsch absorption of the opening motion, no wasted force on translation/rotation) and its gradient is concentrated on the ~14 pocket-lining atoms rather than diluted over 2600+ atoms.
  - Expected Effect: Across beta = 0.10→0.70 Å expansion: pocket openness should rise from 0.12 toward 0.25–0.40, ligand-facing SASA from 371 Å² to ~450–550 Å², and median ray-cast hit distance from 4.75 Å to >5.5 Å (rim opening), with the buried→semi-open transition most likely at beta ≈ 0.25–0.45 Å. The 61-90/91-96/91-142/91-220 contact distances should increase by 0.5–1.5 Å while core Cα RMSD stays below the 1.5 Å flat-bottom bound and complex pLDDT remains >0.90; RMSF should localize to the lid residues rather than the terminal/surface loops.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 5}
Beta Values : [0.1, 0.25, 0.4, 0.55, 0.7]
Steering    : {"mode": "hybrid", "alpha": 20, "num_sampling_steps": 40, "num_particles": 6, "gamma_mode": "boltz2_default", "tstart": 10, "tstop": 8}
Validation  : {"name": "pocket_rim_radial_expansion", "shape": [2], "elapsed_ms": 35.747172998526366, "grad_norm": 0.3855134844779968, "ref_cv_value": 0.0}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    ref = ref_coords.to(dev)

    # pocket rim atoms: Cbeta of ligand-lining residues (fallback: all Cbeta)
    if ctx.lining_idx is not None and ctx.lining_idx.numel() >= 4:
        idx = ctx.lining_idx.to(dev)
    else:
        idx = ctx.cb_idx.to(dev)

    # pocket centre: ligand heavy-atom centroid if present, else rim centroid
    if ctx.lig_idx is not None and ctx.lig_idx.numel() > 0:
        lig = ctx.lig_idx.to(dev)
        center = coords[:, lig, :].mean(dim=1, keepdim=True)
        ref_center = ref.index_select(0, lig).mean(dim=0, keepdim=True).unsqueeze(0)
    else:
        center = coords[:, idx, :].mean(dim=1, keepdim=True)
        ref_center = ref.index_select(0, idx).mean(dim=0, keepdim=True).unsqueeze(0)

    P = coords[:, idx, :]
    d = P - center
    dist = torch.sqrt((d * d).sum(dim=-1) + 1e-8)
    val = dist.mean(dim=1)

    with torch.no_grad():
        R = ref.index_select(0, idx).unsqueeze(0)
        dr = R - ref_center
        ref_dist = torch.sqrt((dr * dr).sum(dim=-1) + 1e-8)
        ref_val = ref_dist.mean()

    return val - ref_val
