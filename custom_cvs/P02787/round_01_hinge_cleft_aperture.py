"""LLM-designed protein-specific Collective Variable.

Target ID   : P02787
Round       : 1
CV Name     : hinge_cleft_aperture
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T10:17:17Z
Description : SE(3)-invariant inter-lobe hinge coordinate for the bilobal transferrin-type fold: 60% weight on the Lobe1-Lobe2 Calpha centroid separation, 40% on a Gaussian-weighted mean cross-lobe Calpha-Calpha distance focused on pair separations ~11 A (the residues lining the inter-subdomain metal cleft). Reference-subtracted, so 0.0 = Boltz-2 default state; negative = cleft closure, positive = cleft opening.

Rationale:
  - Diagnosis      : P02787 (327 aa, transferrin-type N-lobe fold) is reported as bilobal with a *domain-swapped* 2-segment topology: Lobe1 = [1-94, 247-315] (163 res) and Lobe2 = [95-246, 316-327] (164 res), lambda2=0.0143, ncut=0.0455 — the classic N1/N2 subdomain crossover of the transferrin fold whose inter-subdomain hinge is the canonical iron-gate. ANM is dominated by domain_hinge motion (M1 w=0.39, collectivity 0.69, hotspots 213-222 & 140-146 in Lobe2, 277-282 in Lobe1), i.e. the low-frequency mode is a rigid-body rotation of Lobe2 relative to Lobe1 about the crossover strands. Critically, the pocket is only `partially_open` (burial 0.61, openness 0.39, ray median_hit 2.71 A) and ALL 5 A ligand-lining residues (151-157, 169, 172) belong to Lobe2, with no Lobe1 residue in the 0-8 A shell. In a transferrin-type site the metal is chelated across the cleft by residues from BOTH subdomains (Lobe1: ~63, 249; Lobe2: ~95, 188); the fact that the default Boltz-2 state only shows Lobe2 lining means the predicted conformation is a partially-open, non-bridging state. Therefore the biologically meaningful alternative conformations are hinge closure (bridging/holo-like) and, less likely, hyper-opening (apo-like), and the correct collective variable is the inter-lobe cleft aperture, not isotropic global RMSD (which would dissipate energy into the 159 coil residues and surface loops).
  - Hypothesis     : A differentiable 'hinge cleft aperture' CV — 0.6*(Lobe1-Lobe2 C-alpha centroid separation) + 0.4*(Gaussian-weighted mean C-alpha-C-alpha distance over all cross-lobe pairs whose reference separation is near 11 A, i.e. exactly the residues lining the inter-subdomain cleft) — is reference-subtracted so it starts at 0.0 A and is strictly SE(3)-invariant (pure internal distances). Its gradient acts on the centroid of each full lobe, so it couples to the entire moving rigid body (PB02) and rotates Lobe2 about the ANM-detected crossover hinge rather than bending backbone. Negative betas (CV decreasing) compress the metal cleft and should recover cross-lobe coordination of the 6-atom ligand, closing the partially-open pocket; positive betas open it toward the apo-like state. The blended aperture term keeps the motion focused on the ligand microenvironment instead of sliding the lobes tangentially, while Boltz-2 native physical potentials (hybrid mode) preserve chirality, planarity and VDW packing.
  - Expected Effect: Across beta in [-4.0, -2.5, -1.0, +1.0, +2.5, +4.0] A of the blended CV, expect a monotone spread of inter-lobe centroid separation of ~3-8 A end-to-end, with RMSF concentrated on the ANM hinge hotspots (213-222, 140-146, 277-282) and near-zero RMSF in the H/E core (core deviation < 1.5 A). In the closure branch, ligand-lining cross-lobe contacts (Lobe1 63/249 <-> Lobe2 95/188/152-157) should appear, pocket SASA should fall from 370 A^2 toward ~230-280 A^2, and Aff Prob / ipTM should be maintained or improved; in the opening branch, aperture pairs 151-172/157-169 should widen by 1.5-4 A with burial dropping below 0.5. Geometric pass rate target >= 0.80 and PC1 should capture > 70% of ensemble variance so the cleanest direction can be relayed and pushed deeper in Round 2.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-4.0, -2.5, -1.0, 1.0, 2.5, 4.0]
Steering    : {"mode": "hybrid", "alpha": 50, "num_sampling_steps": 40, "num_particles": 4, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "hinge_cleft_aperture", "shape": [2], "elapsed_ms": 18.435355006658938, "grad_norm": 0.15903037786483765, "ref_cv_value": 3.814697322468419e-07, "se3_max_diff": 2.289190888404846e-06}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    ref = ref_coords.to(dev)

    r1 = None
    r2 = None
    lob = ctx.geometric_lobes
    if lob is not None:
        try:
            r1 = list(lob["lobe_1"]["residues"])
            r2 = list(lob["lobe_2"]["residues"])
        except Exception:
            r1 = None
            r2 = None
    if r1 is None or r2 is None or len(r1) < 5 or len(r2) < 5:
        r1 = list(range(1, 95)) + list(range(247, 316))
        r2 = list(range(95, 247)) + list(range(316, 328))

    i1 = ctx.residue_ca_indices(r1).to(dev)
    i2 = ctx.residue_ca_indices(r2).to(dev)
    ca = ctx.ca_idx.to(dev)
    if i1.numel() < 3 or i2.numel() < 3:
        half = ca.numel() // 2
        i1 = ca[:half]
        i2 = ca[half:]

    c1 = coords[:, i1, :]
    c2 = coords[:, i2, :]
    r1c = ref[i1, :]
    r2c = ref[i2, :]

    cen1 = c1.mean(dim=1)
    cen2 = c2.mean(dim=1)
    dcen = torch.sqrt(((cen1 - cen2) ** 2).sum(dim=-1) + 1e-8)
    rcen1 = r1c.mean(dim=0)
    rcen2 = r2c.mean(dim=0)
    dcen_ref = torch.sqrt(((rcen1 - rcen2) ** 2).sum() + 1e-8)

    diff = c1.unsqueeze(2) - c2.unsqueeze(1)
    dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)
    rdiff = r1c.unsqueeze(1) - r2c.unsqueeze(0)
    rdist = torch.sqrt((rdiff * rdiff).sum(dim=-1) + 1e-8)
    with torch.no_grad():
        wts = torch.exp(-((rdist - 11.0) ** 2) / (2.0 * 4.5 * 4.5))
        wts = wts / (wts.sum() + 1e-8)
        ap_ref = (wts * rdist).sum()
    ap = (dist * wts.unsqueeze(0)).sum(dim=2).sum(dim=1)

    out = 0.6 * (dcen - dcen_ref) + 0.4 * (ap - ap_ref)
    return out.reshape(-1)
