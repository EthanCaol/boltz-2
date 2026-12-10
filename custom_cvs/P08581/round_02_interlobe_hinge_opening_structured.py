"""LLM-designed protein-specific Collective Variable.

Target ID   : P08581
Round       : 2
CV Name     : interlobe_hinge_opening_structured
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T09:14:37Z
Description : Signed change (A) in the distance between structured-core Ca centroids of the two Fiedler spectral lobes (non-H/E flexible coil excluded). Directional hinge-opening coordinate for the bilobal MET kinase inter-lobe cleft: 0.0 at the Boltz-2 default closed_buried prediction, positive = lobes separate (opening). Built from internal centroid geometry, hence exactly invariant to rigid-body rotation/translation and monotonic in hinge angle.

Rationale:
  - Diagnosis      : Round 1 CV 'interlobe_cleft_width_delta' severely under-achieved: slope ~0.19 (beta=3 -> actual 0.58 A; beta=1 -> 0.10 A) on a stiff 314-aa pLDDT~0.90 protein. Pocket RMSF share is only 0.14 while hotspots concentrate in flexible coil 182-198 and N-term 1-11, i.e. force leaked into loops instead of the cleft. PC1 is non-monotonic (beta=1 -> -4.46 vs beta=3 -> +4.48, rho=0.40) and ANM overlap is only 0.336. Pocket stayed closed_buried at every beta (openness 0.05-0.06, burial 0.94, lining_Rg 9.32-9.57 A). Root cause: 60% of the old CV was a mean over 8 tightly packed 6-9 A inter-lobe CB-CB contacts that are sterically locked in the closed holo state and absorb/split the applied force.
  - Hypothesis     : The ligand spans both Fiedler spectral lobes, so the plausible alternative conformation is a hinge opening driven by rigid-body rotation of the two lobes about the inter-lobe cleft. A single directional coordinate - the signed change in distance between the structured-core Ca centroids of lobe 1 and lobe 2 (non-H/E flexible coil such as 177-198 excluded) - directly encodes the hinge-opening degree of freedom, couples the full moving rigid domains (PB02), is monotonic in opening angle, and is exactly SE(3)-invariant since it is built only from internal centroid geometry. Raising alpha to 55 with always_nonzero gamma, grad_clip_norm 12 and method='md' should overcome the O(1/N) gradient dilution flagged by PB04 and soften the rigid X-ray prior.
  - Expected Effect: Achievement ratio rises above 0.4 (actual opening tracks beta instead of saturating near 0.3 A), PC1 becomes monotonic (Spearman > 0.5) because the CV now aligns with the dominant opening mode, pocket lining_Rg increases monotonically from 9.37 A toward >9.6 A with openness rising above 0.08, pocket RMSF share rises above 0.25 as force localizes to the cleft rather than terminal/loop regions, and physical pass_rate stays >= 0.85 under hybrid native physical potentials.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [1.0, 2.5, 4.0, 5.5]
Steering    : {"mode": "hybrid", "alpha": 55, "num_sampling_steps": 40, "num_particles": 6, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 6}
Validation  : {"name": "interlobe_hinge_opening_structured", "shape": [2], "elapsed_ms": 2.796638000290841, "grad_norm": 0.251618891954422, "ref_cv_value": 0.0, "se3_max_diff": 0.0}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    ref = ref_coords.to(dev)
    prot_res = ctx.prot_res_id.to(dev)
    ca = ctx.ca_idx.to(dev)
    ss = ctx.ss_res_mask
    if ss is None:
        ss = torch.ones_like(prot_res, dtype=torch.bool)
    else:
        ss = ss.to(dev)

    lobe1 = []
    lobe2 = []
    gl = ctx.geometric_lobes
    if gl is not None:
        try:
            if gl.get('is_bilobal', False):
                lobe1 = [int(r) for r in gl['lobe_1']['residues']]
                lobe2 = [int(r) for r in gl['lobe_2']['residues']]
        except Exception:
            lobe1 = []
            lobe2 = []

    if len(lobe1) == 0 or len(lobe2) == 0:
        sr = prot_res[ss]
        if sr.numel() >= 20:
            med = torch.median(sr.float()).item()
            lobe1 = prot_res[prot_res <= med].tolist()
            lobe2 = prot_res[prot_res > med].tolist()
        else:
            lobe1 = prot_res.tolist()
            lobe2 = prot_res.tolist()

    def _mask(res_list):
        if len(res_list) == 0:
            return torch.zeros_like(ss)
        rt = torch.tensor(res_list, device=dev, dtype=prot_res.dtype)
        return (prot_res.unsqueeze(1) == rt.unsqueeze(0)).any(dim=1)

    m1_all = _mask(lobe1)
    m2_all = _mask(lobe2)
    m1 = m1_all & ss
    m2 = m2_all & ss
    if int(m1.sum().item()) < 5:
        m1 = m1_all
    if int(m2.sum().item()) < 5:
        m2 = m2_all

    idx1 = ca[m1]
    idx2 = ca[m2]
    if idx1.numel() == 0 or idx2.numel() == 0:
        idx1 = ca
        idx2 = ca

    c1 = coords[:, idx1, :].mean(dim=1)
    c2 = coords[:, idx2, :].mean(dim=1)
    diff = c2 - c1
    dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)

    with torch.no_grad():
        r1 = ref[idx1, :].mean(dim=0)
        r2 = ref[idx2, :].mean(dim=0)
        rd = r2 - r1
        ref_dist = torch.sqrt((rd * rd).sum() + 1e-8)

    return dist - ref_dist
