"""LLM-designed protein-specific Collective Variable.

Target ID   : P26281
Round       : 2
CV Name     : pocket_shell_radial_expansion_A
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T09:07:14Z
Description : Signed Angstrom change in the mean CB distance of the 10 tight pocket-lining residues (8,42,43,44,45,53,55,95,121,123) from their collective centroid. 0.0 at reference; positive = radial pocket-shell expansion (opening), negative = compaction. Uses only internal-centroid distances, hence SE(3)-invariant.

Rationale:
  - Diagnosis      : Round 1 pocket CV (Cb-Cb ratio, beta 0.95-1.2) produced actual CV ~1.01 for ALL betas (target achievement 0.84-1.06) = negligible pocket displacement. Because harmonic force scales as (beta - CV) and the ratio CV sits at ~1.0, initial |beta-CV| <= 0.2 gave essentially zero guidance force. Pocket geometry was unchanged (lining_rg 7.00-7.06, openness 0.22-0.25 constant across beta). Global RMSF 0.49 A with pocket share only 0.13; the only mobility was the distal flexible loop 82-92 (peak 6.76 A, 11 A from ligand), and PC1 was non-monotonic with beta (rho=0.5). The pocket was simply never driven.
  - Hypothesis     : Default state is closed/buried (burial 0.75, openness 0.25) and the alternate state is most plausibly a more solvent-exposed open pocket. A signed Angstrom-scale radial shell-expansion CV (mean CB distance of the 10 tight lining residues from their collective centroid) makes guidance force proportional to |beta - CV| in Angstrom (up to ~4 A), ~20x larger than Round 1's ratio gradients, is SE(3)-invariant and directional (radial opening). Softening the rigid prior with 'solution nmr' conditioning on the stiff scaffold (pLDDT 0.955) lets the pocket remodel while hybrid native physical potentials preserve stereochemistry.
  - Expected Effect: For beta = 1-4 A expansion expect lining_rg to rise monotonically (7.0 -> 7.5-9.0 A) and openness to increase (0.25 -> 0.35-0.5); pocket RMSF share to rise from 0.13 toward >0.3 (displacement concentrated on lining residues instead of loop 82-92); PC1 monotonic with beta (rho > 0.7); per-beta physical pass_rate >= 0.8 with ipTM remaining high (>0.9).

Potential   : {"kind": "harmonic", "beta": 1, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [1.0, 2.0, 3.0, 4.0]
Steering    : {"mode": "hybrid", "alpha": 35, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 5}
Validation  : {"name": "pocket_shell_radial_expansion_A", "shape": [2], "elapsed_ms": 2.2811769995314535, "grad_norm": 0.44507601857185364, "ref_cv_value": 0.0, "se3_max_diff": 4.76837158203125e-07}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    idx = ctx.residue_cb_indices([8, 42, 43, 44, 45, 53, 55, 95, 121, 123], chain_id=None).to(dev)
    cur = coords[:, idx, :]                      # [B, K, 3]
    ref = ref_coords[idx, :].unsqueeze(0)        # [1, K, 3]
    cur_c = cur - cur.mean(dim=1, keepdim=True)
    ref_c = ref - ref.mean(dim=1, keepdim=True)
    cur_r = torch.sqrt((cur_c * cur_c).sum(dim=-1) + 1e-8).mean(dim=1)   # [B]
    with torch.no_grad():
        ref_r = torch.sqrt((ref_c * ref_c).sum(dim=-1) + 1e-8).mean(dim=1)  # [1]
    return cur_r - ref_r
