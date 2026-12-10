"""LLM-designed protein-specific Collective Variable.

Target ID   : P19491_v2
Round       : 2
CV Name     : gate_aperture_ratio
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T06:51:35Z
Description : Dimensionless ratio of the current mean cross-pocket CB-CB bridge-pair distance to the Boltz-2 reference. Widening these specific pocket-spanning pairs is a coherent, SE(3)-invariant, directional gate-opening coordinate (starts at 1.0) that avoids the degenerate isotropic radial dilation that contracted the pocket in round 1.

Rationale:
  - Diagnosis      : Round 1 isotropic radius-to-centroid CV failed to open the buried intra-domain pocket: lining_Rg contracted (7.956 -> ~7.7 A) rather than expanding, ligand COM displacement was small (1.0-1.8 A) and non-monotonic, PC1_beta_monotonicity=0.40 with the non_monotonic_pca_progression flag, and PC1-vs-ANM overlap was only 0.479. Physics was clean (pass_rate=1.00). RMSF hotspots concentrate on the mobile lid segment 56-83 (~5 A from ligand) plus 138-142 and 159-173, consistent with a gating-loop mechanism around a closed (burial 0.87, openness 0.13) pocket.
  - Hypothesis     : A degenerate radial coordinate scatters force in opposing directions and cannot coherently widen the pocket mouth (PB06). Replacing it with a directional gate-aperture CV - the mean distance ratio of the actual cross-pocket CB-CB bridge pairs (61-90, 91-220, 138-174, 89-195, 61-91, 91-96, 90-96, 195-220) - measures the true separations across the cavity, so pushing it above 1.0 drives a coherent, monotone lid/gate opening without diluting motion into the rigid scaffold. Distances are SE(3)-invariant and the ratio starts exactly at 1.0, keeping the beta sweep on-scale.
  - Expected Effect: Monotone increase of gate-pair distances with beta (ratio 1.0 -> ~1.15-1.25), lining_Rg rising above the 7.956 A reference (genuine opening), larger and consistent ligand COM displacement, PC1_beta_monotonicity > 0.7, RMSF concentrated on the 56-83 lid with rigid core (<1 A) preserved, while native physical potentials sustain pass_rate ~1.0 and no clashes.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 25}
Beta Values : [1.06, 1.12, 1.18]
Steering    : {"mode": "hybrid", "alpha": 12, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "boltz2_default", "tstart": 40, "tstop": 8}
Validation  : {"name": "gate_aperture_ratio", "shape": [2], "elapsed_ms": 18.229873003292596, "grad_norm": 0.11157327890396118, "ref_cv_value": 1.0, "se3_max_diff": 0.0}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    ref = ref_coords.to(dev)
    prot_res_id = ctx.prot_res_id.to(dev)
    cb_idx = ctx.cb_idx.to(dev)
    pairs = [(61,90),(91,220),(138,174),(89,195),(61,91),(91,96),(90,96),(195,220)]

    def cb_atom(rid):
        m = (prot_res_id == rid).to(torch.int64)
        pos = torch.argmax(m)
        return cb_idx[pos]

    cur_list = []
    ref_list = []
    for (a, b) in pairs:
        ia = cb_atom(a)
        ib = cb_atom(b)
        dvec = coords[:, ia, :] - coords[:, ib, :]
        d = torch.sqrt((dvec * dvec).sum(dim=-1) + 1e-8)
        cur_list.append(d)
        rvec = ref[ia, :] - ref[ib, :]
        rd = torch.sqrt((rvec * rvec).sum() + 1e-8)
        ref_list.append(rd)

    cur = torch.stack(cur_list, dim=-1)
    refd = torch.stack(ref_list, dim=-1).unsqueeze(0)
    ratio = (cur / (refd + 1e-8)).mean(dim=-1)
    return ratio
