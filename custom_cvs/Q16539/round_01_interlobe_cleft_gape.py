"""LLM-designed protein-specific Collective Variable.

Target ID   : Q16539
Round       : 1
CV Name     : interlobe_cleft_gape
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T08:11:07Z
Description : Mean Cbeta-Cbeta distance (Angstrom) between the N-lobe pocket-shell residues (35,38,51,52,53,71,75,84,86,104,105,106,107,108,109: beta3 K53, alphaC E71, gatekeeper T106, hinge) and the C-lobe pocket-shell residues (154,155,167,168: catalytic segment and DFG motif). Returned as a signed change relative to ref_coords (starts at 0.0), so beta_values are directly in Angstroms of cleft opening/closing. Fully SE(3)-invariant (internal distances only, no alignment needed) and focused on the ligand-lined inter-lobe cleft, ignoring the distal C-terminal helix and surface loops.

Rationale:
  - Diagnosis      : Q16539 (p38-alpha MAP kinase, 360 aa) is predicted as a tightly closed, ligand-buried holo-like state: ray-cast burial=0.89, openness=0.11, SASA only 607 A2, ligand sits in an inter-lobe cleft spanning both spectral lobes (ligand_spans_lobes=True, lambda2=0.0151, ncut=0.0644). The 0-5 A pocket shell (35, 38, 51, 52, 53, 71, 75, 84, 86, 104-109, 154, 155, 167, 168) is a textbook kinase architecture: beta3 K53 / alphaC E71 (N-lobe), gatekeeper T106 + hinge 107-109 (N-lobe side), catalytic segment 154-155 and DFG 167-168 (C-lobe). ANM top modes are both 'cavity_breathing' (w=0.35, 0.28, hotspots 329-333) with a third hinge mode (collectivity 0.63, hotspots 354-358, 1-5, 93-100), i.e. the dominant soft coordinate is inter-lobe cleft breathing about the hinge, not domain translocation. Critical CB-CB pairs straddle the cleft (109-167: 6.61 A, 86-106: 6.14 A, 71-75: 6.24 A), confirming the pocket is a compact cross-lobe sandwich that can only remodel by hinging.
  - Hypothesis     : Because Boltz-2's default is a closed holo-like state, the unseen alternative conformation is most likely a more open (or more tightly collapsed) inter-lobe cleft/DFG-gatekeeper geometry. A global isotropic RMSD CV would waste gradient on the C-terminal helix 322-360 and surface loops and would be absorbed by Kabsch rotation. Instead I define an SE(3)-invariant, alignment-free 'cleft gape' CV: the mean of all pairwise Cbeta-Cbeta distances between the N-lobe pocket-shell residues (35,38,51,52,53,71,75,84,86,104-109) and the C-lobe pocket-shell residues (154,155,167,168). This is a signed change in Angstroms relative to the reference (starts at 0.0), so beta values are on the exact numeric scale of the CV. Its gradient acts only on atoms that line the ATP/DFG pocket, coupling the hinge to the actual pharmacophore microenvironment while leaving secondary structure elsewhere untouched.
  - Expected Effect: Round-1 sweep of beta in [-2.5, -1.0, +1.0, +2.5] A should yield: (i) the +2.5 A branch distributing the two shell sets apart with localized Cbeta displacement at 104-109/154-155/167-168 and increased pocket SASA/ray-cast openness above 0.11 with burial dropping below 0.89; (ii) the -2.5 A branch testing a more compact/collapsed gatekeeper-DFG packing and being rejected by native VDW/chiral potentials if sterically impossible; (iii) structured-fraction (H=121, E=49) and core pLDDT preserved >0.85 because guidance is excluded from the final 4 low-noise steps; (iv) PCA on resulting particles localizing PC1 (>55% variance) along the inter-lobe gape coordinate rather than terminal loop noise.

Potential   : {"kind": "harmonic", "beta": 0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-2.5, -1.0, 1.0, 2.5]
Steering    : {"mode": "hybrid", "alpha": 35, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "interlobe_cleft_gape", "shape": [2], "elapsed_ms": 2.2842200014565606, "grad_norm": 0.6946854591369629, "ref_cv_value": 0.0, "se3_max_diff": 9.5367431640625e-07}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    cb_idx = ctx.cb_idx.to(dev)
    prot_res = ctx.prot_res_id.to(dev)
    lobe1_res = torch.tensor([35, 38, 51, 52, 53, 71, 75, 84, 86, 104, 105, 106, 107, 108, 109], dtype=torch.long, device=dev)
    lobe2_res = torch.tensor([154, 155, 167, 168], dtype=torch.long, device=dev)
    m1 = (prot_res.unsqueeze(1) == lobe1_res.unsqueeze(0)).any(dim=1)
    m2 = (prot_res.unsqueeze(1) == lobe2_res.unsqueeze(0)).any(dim=1)
    idx1 = cb_idx[m1]
    idx2 = cb_idx[m2]

    def cleft(x):
        a = x[:, idx1, :]
        b = x[:, idx2, :]
        diff = a.unsqueeze(2) - b.unsqueeze(1)
        d = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)
        return d.mean(dim=2).mean(dim=1)

    val = cleft(coords)
    with torch.no_grad():
        ref_val = cleft(ref_coords.unsqueeze(0).to(dev))
    return val - ref_val[0].detach()
