"""LLM-designed protein-specific Collective Variable.

Target ID   : P62593_apo_v2
Round       : 1
CV Name     : inter_jaw_cavity_breathing_distance
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T10:51:41Z
Description : SE(3)-invariant signed change of the centroid-Cβ distance between the two opposed pocket-wall jaws (JawA=res 62-91 breathing hotspot; JawB=res 191-249 lining+hinge hotspot). Positive = cavity opening (walls separate), negative = cavity closure. Directly encodes the ANM cavity_breathing coordinate of this single-domain enzyme.

Rationale:
  - Diagnosis      : P62593_apo_v2 is a single-domain, 263-residue globular enzyme with very high confidence (pLDDT=0.981, PAE=1.99) and a partially-open apo cavity (burial=0.66, openness=0.34, SASA=771 Å², Rg=8.86 Å, vol≈296 Å³) lined by residues 45/79/80/104/105/107/141/142/145/191/194/210-218/245-249. ANM dominant class is domain_hinge but Modes 1 & 3 are cavity_breathing with hotspots concentrated in two spatially-opposed clusters: a 62-91 wall (67-80, 71-76, 85-91) and a 201-249 wall (201-203, 242-247). All 'critical' CB-CB contacts are tight (6.2-6.8 Å), i.e. the pocket is a narrow ~7 Å cleft whose physiology is its breathing (open/close) motion rather than a full rigid-body domain hinge.
  - Hypothesis     : Because there is only one folded domain and the low-frequency modes are pocket-breathing, the biologically relevant alternative conformation is a cavity breathing transition = relative separation/closure of the two opposed pocket-wall jaws (JawA≈res 62-91, JawB≈res 191-249). A signed inter-jaw centroid-distance CV built from Cβ atoms will drive this collective coordinate directly and isotropically-free (SE(3)-invariant via internal distance), coupling the full moving walls (per PB02) without wasting force on surface loops or locking the pocket with a global RMSD guard.
  - Expected Effect: Pocket geometry responds monotonically: inter-jaw distance shifts ±1.25–2.5 Å, cavity 1 SASA/volume increases on + beta (opening) and decreases on - beta (closure). RMSF concentrates on the 62-91 and 201-249 jaw residues, PC1 captures the breathing coordinate, and hybrid native potentials keep physical pass_rate high (>=0.8) with no stereochemical collapse.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-2.5, -1.25, 1.25, 2.5]
Steering    : {"mode": "hybrid", "alpha": 35, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "inter_jaw_cavity_breathing_distance", "shape": [2], "elapsed_ms": 53.90908400295302, "grad_norm": 0.4203471541404724, "ref_cv_value": 0.0, "se3_max_diff": 1.9073486328125e-06}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    res_ids = ctx.prot_res_id.to(dev)
    cb = ctx.cb_idx.to(dev)

    jawA = [62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,79,80,81,82,83,84,85,86,87,88,89,90,91]
    jawB = [191,194,201,202,203,210,211,212,213,214,218,242,243,244,245,246,247,248,249]

    a_mask = torch.zeros(res_ids.shape[0], dtype=torch.bool, device=dev)
    for r in jawA:
        a_mask = a_mask | (res_ids == r)
    b_mask = torch.zeros(res_ids.shape[0], dtype=torch.bool, device=dev)
    for r in jawB:
        b_mask = b_mask | (res_ids == r)

    a_idx = cb[a_mask]
    b_idx = cb[b_mask]

    ca = coords[:, a_idx, :]
    cbb = coords[:, b_idx, :]
    cenA = ca.mean(dim=1)
    cenB = cbb.mean(dim=1)
    diff = cenA - cenB
    val = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)

    with torch.no_grad():
        rc = ref_coords.to(dev)
        rca = rc[a_idx]
        rcb = rc[b_idx]
        rdiff = rca.mean(dim=0) - rcb.mean(dim=0)
        ref_val = torch.sqrt((rdiff * rdiff).sum() + 1e-8)

    return val - ref_val
