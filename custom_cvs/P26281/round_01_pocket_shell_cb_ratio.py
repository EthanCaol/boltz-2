"""LLM-designed protein-specific Collective Variable.

Target ID   : P26281
Round       : 1
CV Name     : pocket_shell_Cb_ratio
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T09:05:04Z
Description : Mean per-pair Cb-Cb distance ratio over tight (<12 A in reference) contacts among pocket-lining residues 8,42,43,44,45,53,55,95,121,123. SE(3)-invariant; ~1.0 at reference; >1 opens the buried pocket mouth, <1 compacts.

Rationale:
  - Diagnosis      : Single 158-aa domain, intra-domain pocket in closed_buried state (burial=0.75, openness=0.25, SASA=384 A2). 0-5A lining shell is beta-strand-rich (E=5) and constricted by Cb-Cb contacts at 6.2-8.5 A (44-53, 53-123, 45-121, 43-53, 45-123, 8-123). ANM modes are all local_loop (collectivity~0.06) with hotspots on loops 46-49 and 85-89 flanking the mouth. Very high pLDDT 0.955 requires loose grad_clip + hybrid physical potentials.
  - Hypothesis     : The alternate basin is a pocket-mouth opening: rigid-body separation of the two beta-walls that constrict the buried ligand, gated by loops 46-49/85-89. A CV = mean per-pair Cb-Cb distance ratio over only the tight (<12 A) lining-residue contacts isolates the pocket-shell breathing coordinate. It is SE(3)-invariant (internal distances), concentrated on exactly the constricting pairs rather than diluted over the scaffold, and each pair contributes equal fractional change (ratio ~1.0 at reference). beta>1 opens the shell; beta<1 compacts it.
  - Expected Effect: Opening targets (1.03-1.20) should increase pocket SASA/openness and 44-53/45-121/43-123 separations by ~1-2 A, with RMSF localized to 42-55, 121-123 and loops 46-49/85-89; the 0.95 target probes a more compact basin. Hybrid native physical potentials (VDW/chiral/planar + contact) should keep physical pass_rate >= 0.8 and pLDDT preserved while stereochemistry remains clean.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [0.95, 1.03, 1.1, 1.16, 1.2]
Steering    : {"mode": "hybrid", "alpha": 30, "num_sampling_steps": 40, "num_particles": 6, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "pocket_shell_Cb_ratio", "shape": [2], "elapsed_ms": 20.58670900078141, "grad_norm": 0.07850941270589828, "ref_cv_value": 0.9999999403953552, "se3_max_diff": 5.960464477539063e-08}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    lining = [8, 42, 43, 44, 45, 53, 55, 95, 121, 123]
    cb_idx = ctx.residue_cb_indices(lining).to(dev)
    ref = ref_coords.to(dev)
    cur = coords[:, cb_idx, :]
    refc = ref[cb_idx, :].unsqueeze(0)
    K = cur.shape[1]

    diff_cur = cur.unsqueeze(2) - cur.unsqueeze(1)
    d_cur = torch.sqrt((diff_cur * diff_cur).sum(dim=-1) + 1e-8)

    with torch.no_grad():
        diff_ref = refc.unsqueeze(2) - refc.unsqueeze(1)
        d_ref = torch.sqrt((diff_ref * diff_ref).sum(dim=-1) + 1e-8)[0]
        iu = torch.triu(torch.ones(K, K, device=dev, dtype=torch.bool), diagonal=1)
        close = (d_ref < 12.0) & iu

    ratio = d_cur / (d_ref.unsqueeze(0) + 1e-8)
    sel = ratio[:, close]
    cv = sel.mean(dim=-1)
    return cv
