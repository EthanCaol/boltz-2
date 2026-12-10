"""LLM-designed protein-specific Collective Variable.

Target ID   : P08581
Round       : 1
CV Name     : interlobe_cleft_width_delta
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T09:11:12Z
Description : Pocket-centred inter-lobe hinge/breathing coordinate for the MET kinase domain: 0.6 x mean CB-CB distance across the 8 pocket-spanning inter-lobe contacts (94-165, 149-156, 94-111, 93-149, 94-174, 64-111, 149-174, 156-176) + 0.4 x distance between structured-core CA centroids of the two spectral lobes (low-pLDDT coil 177-198 excluded). Returned as signed Angstrom change relative to the Boltz-2 default prediction (0.0 at reference); built only from internal distances so it is exactly invariant to rigid-body rotation/translation.

Rationale:
  - Diagnosis      : P08581 (MET receptor tyrosine kinase construct, 314 aa) folds as a classic bilobal kinase with the 36-atom inhibitor sitting in a deeply buried inter-lobe cleft (ray-cast burial=0.94, openness=0.06, SASA=680 Å², ligand_spans_lobes=True). Spectral bisection gives Lobe1=119 res (1-89, 94-115, 177-184) and Lobe2=195 res (90-93, 116-176, 185-314). ANM modes 1 and 3 are 'cavity_breathing' (w=0.35/0.17) and mode 2 is 'domain_hinge' (w=0.27), with hotspots on the N-terminal beta-sheet / Gly-rich-loop region (res 1-16, 53-58, 71-73) — i.e. the dominant soft mode is an inter-lobe breathing/hinge of the cleft rather than a local loop. The 8 critical 6-9 Å CB-CB contacts (94-165, 149-156, 94-111, 93-149, 94-174, 64-111, 149-174, 156-176) straddle the two lobes and line the ligand pocket, so they are a direct scalar readout of cleft width. The default prediction is a tightly closed holo-like state, so the alternate basin is expected to be an opened/remodelled cleft (apo/DFG-out-like), but direction is not known a priori, so beta is swept bidirectionally.
  - Hypothesis     : The functional degree of freedom here is the inter-lobe cleft width / hinge breathing coordinate, not isotropic global RMSD. A tailored differentiable CV = 0.6 × mean CB-CB distance over the 8 pocket-spanning inter-lobe contact pairs (local, pocket-centred, large per-atom gradient) + 0.4 × distance between the structured-core Cα centroids of the two spectral lobes (global hinge amplitude, low-pLDDT coil segments 177-198 excluded via ss_res_mask) will push the two lobes apart/together coherently. It is built purely from internal distances, hence exactly SE(3)-invariant (no Kabsch absorption of hinge rotation), and returns a signed Å delta from the reference starting at 0.0 so beta values are directly interpretable as Å of cleft opening.
  - Expected Effect: Round 1: 4 beta targets [-1.5, 1.0, 2.0, 3.0] Å × 5 particles = 20 samples in hybrid mode with Boltz-2 native physical/contact potentials. Expect (i) positive betas to widen the pocket: mean of the 8 cleft CB-CB pairs increasing by ~0.8-2.5 Å, pocket SASA rising from 680 Å² toward 800-1000 Å² and burial falling below 0.85 while ss-atom RMSD stays < 1.5 Å (secondary structure preserved); (ii) negative beta to test a compaction basin, likely sterically strained (predicting it will be rejected on physical pass rate). Diagnostics will show a monotonic PCA-1 progression along the cleft-width axis with 80%+ geometric pass rate, identifying which direction (open vs closed) is the low-energy alternative basin for the Round-2 relay/refinement.

Potential   : {"kind": "harmonic", "beta": 0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-1.5, 1.0, 2.0, 3.0]
Steering    : {"mode": "hybrid", "alpha": 18, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "interlobe_cleft_width_delta", "shape": [2], "elapsed_ms": 10.728841996751726, "grad_norm": 0.4104158878326416, "ref_cv_value": 0.0, "se3_max_diff": 1.9073486328125e-06}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    prot_res = ctx.prot_res_id.to(dev)
    ss_res = ctx.ss_res_mask.to(dev)
    ca = ctx.ca_idx.to(dev)

    geo = ctx.geometric_lobes
    lobe1 = torch.zeros_like(ss_res)
    lobe2 = torch.zeros_like(ss_res)
    used_geo = False
    if geo is not None and 'lobe_1' in geo and 'lobe_2' in geo:
        try:
            t1 = torch.as_tensor(list(geo['lobe_1']['residues']), dtype=torch.long, device=dev)
            t2 = torch.as_tensor(list(geo['lobe_2']['residues']), dtype=torch.long, device=dev)
            if t1.numel() > 5 and t2.numel() > 5:
                lobe1 = torch.isin(prot_res, t1)
                lobe2 = torch.isin(prot_res, t2)
                used_geo = True
        except Exception:
            used_geo = False
    if not used_geo:
        for a, b in [(1, 89), (94, 115), (177, 184)]:
            lobe1 = lobe1 | ((prot_res >= a) & (prot_res <= b))
        for a, b in [(90, 93), (116, 176), (185, 314)]:
            lobe2 = lobe2 | ((prot_res >= a) & (prot_res <= b))

    core1 = lobe1 & ss_res
    core2 = lobe2 & ss_res
    if int(core1.sum()) < 10:
        core1 = lobe1
    if int(core2.sum()) < 10:
        core2 = lobe2

    idx1 = ca[core1]
    idx2 = ca[core2]

    pairs = [(94, 165), (149, 156), (94, 111), (93, 149),
             (94, 174), (64, 111), (149, 174), (156, 176)]
    pair_ab = []
    for a, b in pairs:
        ia = ctx.residue_cb_indices([a]).to(dev)
        ib = ctx.residue_cb_indices([b]).to(dev)
        if ia.numel() > 0 and ib.numel() > 0:
            pair_ab.append((int(ia[0]), int(ib[0])))

    def compute(x):
        B = x.shape[0]
        c1 = x[:, idx1, :].mean(dim=1)
        c2 = x[:, idx2, :].mean(dim=1)
        dc = c1 - c2
        cen = torch.sqrt((dc * dc).sum(dim=-1) + 1e-8)
        acc = torch.zeros(B, device=dev, dtype=x.dtype)
        n = 0
        for ia, ib in pair_ab:
            dp = x[:, ia, :] - x[:, ib, :]
            acc = acc + torch.sqrt((dp * dp).sum(dim=-1) + 1e-8)
            n = n + 1
        if n > 0:
            pm = acc / float(n)
        else:
            pm = cen
        return 0.6 * pm + 0.4 * cen

    val = compute(coords)
    with torch.no_grad():
        refv = compute(ref_coords.unsqueeze(0).to(dev))
    return val - refv
