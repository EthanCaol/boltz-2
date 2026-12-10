"""LLM-designed protein-specific Collective Variable.

Target ID   : P19491_v3
Round       : 1
CV Name     : inter_lobe_cleft_gate
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T07:21:28Z
Description : SE(3)-invariant inter-lobe cleft opening coordinate (Angstrom, signed change vs default): 0.5*(CB centroid separation of lobe1 vs lobe2 pocket-lining shells) + 0.5*(mean of six cross-cleft CB-CB gate distances). Robust residue-ID -> CB-atom lookup guarantees matched vector lengths. Tracks the hinge DOF that opens the deeply buried inter-lobe active site while ignoring ANM-flagged surface loops 24-26/67-69.

Rationale:
  - Diagnosis      : P19491_v3 (263 aa) is a single-PAE-domain but geometrically BILOBAL enzyme (lambda2=0.0173, ncut=0.0502): lobe1=[1-108, 218-254], lobe2=[109-217, 255-263], and the 18-atom ligand sits in the inter-lobe cleft spanning both lobes. The default Boltz-2 state is a tightly CLOSED holo-like basin: burial=0.87, openness=0.13, ray-cast median_hit=4.70 A, lining_Rg=7.907 A, SASA=368.65 A^2, with uniformly high confidence (pLDDT 0.968, mean_pae 2.739) that reflects a closed state rather than absence of inter-lobe motion. ANM is dominated by non-collective local_loop modes (M1 w=0.34 coll=0.14 hotspot 24-26; M2 w=0.21 coll=0.23 hotspot 67-69) with only M3 cavity_breathing (w=0.20, coll=0.34), i.e. the default ensemble does not spontaneously sample cleft opening, so isotropic global RMSD would dissipate force into those surface loops. Shell 0-5 A cross-lobe gate contacts (91,142)=6.125 A and (89,195)=6.862 A confirm an exquisitely narrow cleft rim. Previous CV attempt failed validation with a 6-vs-5 dimension mismatch because ctx.residue_cb_indices returned unequal-length index vectors for the gate pairs; this version replaces it with a residue-ID -> cb_idx lookup that always emits exactly one index per requested residue.
  - Hypothesis     : The buried active site is closed by a hinge between lobe1 and lobe2. A modest hinge rotation (not unfolding) opens it. I therefore steer along a pure internal-distance reaction coordinate: 0.5*(CB centroid separation of the 8 lobe1 vs 6 lobe2 pocket-lining residues) + 0.5*(mean of six cross-cleft CB-CB gate distances (91,142),(89,195),(96,193),(61,138),(90,196),(220,193)). Being entirely built from intramolecular distances, the CV is exactly SE(3)-invariant, it is pinned to the pocket rim so force cannot leak into the flexible surface loops 24-26/67-69 flagged by ANM, and returning the reference-subtracted signed change places beta_values on the exact Angstrom scale of the CV (0.0 at the default state). Hybrid mode with native physical potentials preserves stereochemistry/chirality and prevents clashes during gate widening.
  - Expected Effect: Sweeping beta=[1.2, 2.4, 3.6] A should widen the inter-lobe gate by ~1.2-3.6 A: burial should drop from 0.87 toward 0.65-0.75, openness rise from 0.13 to >0.25, pocket SASA rise above 368 A^2, and the (91,142)/(89,195) CB-CB distances expand from 6.1/6.9 A while each lobe's helical core stays internally rigid (<~1 A). Displacement should localize to the hinge region (~109-140, 190-220) rather than the ANM local_loop hotspots 24-26/67-69, with PC1 capturing a correlated two-lobe counter-rotation and >=70% geometric pass rate at moderate beta.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [1.2, 2.4, 3.6]
Steering    : {"mode": "hybrid", "alpha": 30, "num_sampling_steps": 40, "num_particles": 6, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "inter_lobe_cleft_gate", "shape": [2], "elapsed_ms": 29.05840100356727, "grad_norm": 0.7659711837768555, "ref_cv_value": 0.0, "se3_max_diff": 1.9073486328125e-06}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    ref = ref_coords.to(dev).unsqueeze(0)

    # Robust residue-id -> CB atom-index lookup (guarantees equal lengths)
    prot_res = ctx.prot_res_id.to(dev).long()
    cb = ctx.cb_idx.to(dev).long()

    def cb_lookup(res_list):
        out = []
        for r in res_list:
            m = (prot_res == int(r)).to(torch.float32)
            pos = torch.argmax(m)
            out.append(cb[pos])
        return torch.stack(out)

    # Pocket-lining residues (shell 0-5 A) split by detected geometric lobes
    lobe1 = [13, 16, 61, 89, 90, 91, 96, 220]
    lobe2 = [138, 142, 174, 193, 195, 196]
    # Cross-cleft gate pairs from shell 0-5 A CB-CB contacts
    pairs = [(91, 142), (89, 195), (96, 193), (61, 138), (90, 196), (220, 193)]

    i1 = cb_lookup(lobe1)
    i2 = cb_lookup(lobe2)
    ia = cb_lookup([p[0] for p in pairs])
    ib = cb_lookup([p[1] for p in pairs])

    def gate(c):
        c1 = c[:, i1, :].mean(dim=1)
        c2 = c[:, i2, :].mean(dim=1)
        d = c1 - c2
        sep = torch.sqrt((d * d).sum(dim=-1) + 1e-8)
        dd = c[:, ia, :] - c[:, ib, :]
        pm = torch.sqrt((dd * dd).sum(dim=-1) + 1e-8).mean(dim=-1)
        return 0.5 * sep + 0.5 * pm

    with torch.no_grad():
        ref_val = gate(ref).detach()

    val = gate(coords)
    return val - ref_val
