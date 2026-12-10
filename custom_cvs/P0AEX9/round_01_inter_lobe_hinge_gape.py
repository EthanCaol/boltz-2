"""LLM-designed protein-specific Collective Variable.

Target ID   : P0AEX9
Round       : 1
CV Name     : inter_lobe_hinge_gape
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T08:00:36Z
Description : Signed (Angstrom) inter-lobe hinge coordinate: 0.5*(change in C-alpha centroid distance between the N/C-terminal lobe 1-111+260-344 and the central lobe 112-259) + 0.5*(change in mean cross-cleft CB-CB distance between pocket-lining residues 153-156 and 330/340/344). Zero at the Boltz-2 default prediction; positive = hinge opening, negative = hinge closure. Fully SE(3)-invariant (centroid distances and pairwise distances only).

Rationale:
  - Diagnosis      : P0AEX9 is a single 370-residue bilobal protein (lambda2=0.0195, ncut=0.0826) with a 12-heavy-atom ligand inside a partially_open intra-domain pocket (burial=0.70, openness=0.30, SASA=264 A^2, median ray hit 5.29 A). Domain detection collapses to one block (mean PAE 2.29 A, iptm 0.761) yet ANM modes 1-3 are all 'domain_hinge' with high collectivity (0.66/0.70/0.60) and hotspots at residues 1-56, 137-145, 234-239, 348-359 - i.e. a rocker/hinge between the N/C-terminal lobe (1-111 + 260-344) and the central lobe (112-259). Critically, the pocket-lining residues split across exactly these two lobes: 153/154/155/156 on the central lobe and 330/340/344 on the N/C lobe, with close cross-cleft CB-CB contacts 154-340 (6.20 A), 153-344 (6.68 A), 155-340 (7.95 A) - the ligand sits in an inter-lobe gape that is only half-closed. Isotropic global RMSD would dissipate motion into the 152 unstructured (C) residues and into the flexible 345-370 tail, and a tight core-RMSD guard would lock the two lobes shut.
  - Hypothesis     : The unseen alternative state of this class-II periplasmic-binding-protein-like fold is a hinge closure/opening of the central lobe (112-259) relative to the N/C lobe (1-111, 260-344), which controls the gape of the partially open ligand pocket. I therefore build a bidirectional signed custom CV that averages two SE(3)-invariant geometric observables: (i) the distance between the C-alpha centroids of the two full rigid lobes (couples ~237 + 148 residues, so force is spread over whole domains rather than a local shell), and (ii) the mean cross-cleft CB-CB distance between pocket-lining group 153-156 and group 330/340/344 (directly senses pocket gape). The CV is referenced to Boltz-2's default prediction and starts at 0.0 A, so a harmonic sweep over symmetric beta targets (+/-1.5, +/-3.0 A) explores both a more-closed and a more-open hinge state around the partially_open default.
  - Expected Effect: Particles at beta=-1.5/-3.0 should compact the inter-lobe centroid distance by 1.5-3 A (pocket gape shrinking, burial rising toward >0.80, SASA dropping below ~230 A^2), while beta=+1.5/+3.0 should open the cleft by 1.5-3 A (burial ~0.55-0.65, SASA >300 A^2), with displacement concentrated on lobe 1<->lobe 2 rotation rather than on surface loops; PCA of the 20-sample ensemble is expected to be dominated by PC1 (hinge) with secondary-structure fraction preserved near 0.59, geometric pass rate >80%, and no peptide-bond/chirality violations thanks to hybrid native physical potentials and tstop=4 unguided refinement steps.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-3.0, -1.5, 1.5, 3.0]
Steering    : {"mode": "hybrid", "alpha": 30, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "inter_lobe_hinge_gape", "shape": [2], "elapsed_ms": 6.641386000410421, "grad_norm": 0.47515207529067993, "ref_cv_value": 0.0, "se3_max_diff": 2.86102294921875e-06}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device

    # ---- lobe definitions from geometric spectral bisection / ANM hotspots ----
    lobeA = list(range(1, 112)) + list(range(260, 345))
    lobeB = list(range(112, 260))

    caA = ctx.residue_ca_indices(lobeA).to(dev)
    caB = ctx.residue_ca_indices(lobeB).to(dev)

    # ---- pocket-lining cross-cleft CB groups (from 6-9 A CB-CB contact shell) ----
    cbA = ctx.residue_cb_indices([153, 154, 155, 156]).to(dev)
    cbB = ctx.residue_cb_indices([330, 340, 344]).to(dev)

    # ---------- current geometry ----------
    centA = coords[:, caA, :].mean(dim=1)
    centB = coords[:, caB, :].mean(dim=1)
    dvec = centA - centB
    d_cur = torch.sqrt((dvec * dvec).sum(dim=-1) + 1e-8)

    Ac = coords[:, cbA, :]
    Bc = coords[:, cbB, :]
    diff = Ac.unsqueeze(2) - Bc.unsqueeze(1)
    pd = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)
    gape_cur = pd.reshape(pd.shape[0], -1).mean(dim=1)

    # ---------- reference geometry (no gradient) ----------
    with torch.no_grad():
        rc = ref_coords.to(dev).unsqueeze(0)
        rcentA = rc[:, caA, :].mean(dim=1)
        rcentB = rc[:, caB, :].mean(dim=1)
        rdvec = rcentA - rcentB
        d_ref = torch.sqrt((rdvec * rdvec).sum(dim=-1) + 1e-8)

        rA = rc[:, cbA, :]
        rB = rc[:, cbB, :]
        rdiff = rA.unsqueeze(2) - rB.unsqueeze(1)
        rpd = torch.sqrt((rdiff * rdiff).sum(dim=-1) + 1e-8)
        gape_ref = rpd.reshape(rpd.shape[0], -1).mean(dim=1)

    # ---------- signed CV, exactly 0.0 at the reference ----------
    cv = 0.5 * (d_cur - d_ref) + 0.5 * (gape_cur - gape_ref)
    return cv.reshape(coords.shape[0])
