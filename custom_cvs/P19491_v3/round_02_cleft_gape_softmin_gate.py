"""LLM-designed protein-specific Collective Variable.

Target ID   : P19491_v3
Round       : 2
CV Name     : cleft_gape_softmin_gate
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T07:25:04Z
Description : SE(3)-invariant inter-lobe cleft gape coordinate (Angstrom, signed change vs Boltz-2 default). 0.5*(centroid separation of pocket-lining CB atoms of lobe1 [1-108,218-254] vs lobe2 [109-217,255-263]) + 0.5*(soft-min over all cross-lobe CB-CB distances within the 5 A ligand-lining shell). Soft-min localises gradient on the nearest jaw contacts that clamp the buried ligand, opening the inter-lobe active-site mouth without wasting force on surface loops 24-26/67-69.

Rationale:
  - Diagnosis      : Round 1 (inter_lobe_cleft_gate, α=30, always_nonzero, [40,4]) succeeded cleanly: physical pass_rate=1.00, clash/break/pLDDT-drop rates all 0.00, PC1=68.8% with perfect beta-monotonicity (1.00), and the cleft did open progressively (lining_Rg 7.91→9.30 Å, ligand COM displacement 3.51 Å at β=3.6). However: (i) target achievement was slightly UNDER-driven at low beta (0.88 at β=1.2, 0.93 at 2.4 → engine stalls just short of target), indicating marginal per-atom gradient and slightly sub-optimal CV geometry; (ii) pocket RMSF share is only 0.19 while the largest RMSF hotspots are borderline surface/anchor loops (56–83 peak 4.53 Å; 138–142; 160–176), i.e. part of the motion budget leaked into segments whose distance to ligand (5.2–5.8 Å) means they sit behind the gate rather than forming it — consistent with the round-1 CV's 'mean of six cross-cleft CB-CB distances + centroid offset', which averages over many pairs and lets tangential/loop displacements raise the CV without a true jaw gape; (iii) the deeply buried pocket (burial 0.87, SASA 369 Å²) still has openness=0.13, so the functionally interesting open/apo-like basin has not been reached.
  - Hypothesis     : The hinge DOF of this bilobal enzyme is best measured by the GAPE of the tightest inter-lobe gate contacts, not by average cross-cleft distances. I therefore reformulate the CV as a dimensionless-stable, Å-scaled signed change combining (a) the pocket-lining CB centroid separation between lobe1 (1–108, 218–254) and lobe2 (109–217, 255–263) and (b) a differentiable SOFT-MIN over all cross-lobe CB–CB distances restricted to the 5 Å ligand-lining shell. Soft-min concentrates gradient exclusively on the few nearest gate contacts (the residues that physically clamp the buried ligand: 61/89/90/91/96/138/142/174/193/195/196/220), so force is applied to the true jaw rather than being diluted into ANM-flagged surface loops 24–26/67–69 or loops 56–83/160–176; raising soft-min directly widens the mouth of the buried site and simultaneously removes steric clamping of the ligand, which is the physically correct opening coordinate. Pushing beta beyond round-1's 3.6 Å ceiling with slightly higher α explores the deeper open/apo-like basin that the closed-buried default cannot reach.
  - Expected Effect: Next-round ensemble (24 samples): target achievement ratio ≥0.95 at all betas (α raised 30→40 to overcome residual under-drive); lining_Rg increasing from 9.3 to ~10.5–11.5 Å and ligand COM displacement ~5–6 Å at the top beta; PC1 fraction ≥70% with monotonicity ≥0.95 and higher PC1–ANM overlap; pocket RMSF share rising from 0.19 → ≥0.30 while global Cα RMSF stays ~2.0–2.5 Å (force confined to the gate, not the scaffold); physical pass_rate kept ≥0.85, clash/break rates <0.05, and secondary-structure fraction preserved by hybrid native physical potentials.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [2.0, 4.0, 6.0]
Steering    : {"mode": "hybrid", "alpha": 40, "num_sampling_steps": 40, "num_particles": 8, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 5}
Validation  : {"name": "cleft_gape_softmin_gate", "shape": [2], "elapsed_ms": 30.21724399877712, "grad_norm": 0.8091315627098083, "ref_cv_value": 0.0, "se3_max_diff": 0.0}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    prot_res = ctx.prot_res_id.to(dev)          # [N_prot] 1-based residue ids
    cb = ctx.cb_idx.to(dev)                     # [N_prot] Cbeta (Gly->CA) atom indices
    atom_res = ctx.atom_res_id.to(dev)          # [M] 1-based residue id per atom

    # ---- Fiedler spectral lobe bisection (from anatomy report) ----
    lob1 = torch.cat([torch.arange(1, 109, device=dev, dtype=torch.long),
                      torch.arange(218, 255, device=dev, dtype=torch.long)])
    lob2 = torch.cat([torch.arange(109, 218, device=dev, dtype=torch.long),
                      torch.arange(255, 264, device=dev, dtype=torch.long)])

    in1 = torch.isin(prot_res, lob1)
    in2 = torch.isin(prot_res, lob2)

    # ---- restrict to the ligand-lining (<=5 A) shell when available ----
    lin = ctx.lining_idx
    use_shell = False
    if lin is not None:
        lin = lin.to(dev)
        if lin.numel() > 0:
            shell_res = torch.unique(atom_res[lin])
            s1 = in1 & torch.isin(prot_res, shell_res)
            s2 = in2 & torch.isin(prot_res, shell_res)
            if int(s1.sum().item()) >= 3 and int(s2.sum().item()) >= 3:
                m1 = s1
                m2 = s2
                use_shell = True
    if not use_shell:
        m1 = in1
        m2 = in2

    i1 = cb[m1]
    i2 = cb[m2]

    def gate(x):
        p1 = x[:, i1, :]                       # [B, K, 3]
        p2 = x[:, i2, :]                       # [B, J, 3]
        c1 = p1.mean(dim=1)
        c2 = p2.mean(dim=1)
        d_cent = torch.sqrt(((c1 - c2) * (c1 - c2)).sum(dim=-1) + 1e-8)   # [B]
        diff = p1.unsqueeze(2) - p2.unsqueeze(1)                          # [B, K, J, 3]
        dmat = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)              # [B, K, J]
        tau = 1.0
        # differentiable soft-min over all cross-lobe gate distances
        soft = -tau * torch.logsumexp(-dmat / tau, dim=1).logsumexp(dim=1)
        return d_cent, soft

    with torch.no_grad():
        rc = ref_coords.to(dev).unsqueeze(0)
        d0, s0 = gate(rc)
        d0 = d0.detach()
        s0 = s0.detach()

    d1, s1 = gate(coords)
    cv = 0.5 * (d1 - d0) + 0.5 * (s1 - s0)
    return cv.reshape(-1)
