"""LLM-designed protein-specific Collective Variable.

Target ID   : P69441_relay
Round       : 2
CV Name     : pocket_cleft_lid_nmp_open
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T09:29:48Z
Description : Signed Å change of a two-domain breathing coordinate: 0.5*||centroid(LID 122-159) - centroid(CORE 8-16,196-205)|| + 0.5*||centroid(NMP 30-60) - centroid(CORE)||. Pure internal distances => exactly SE(3)-invariant; anchored on a rigid core so it drives coupled LID/NMP detachment (pocket opening) without wasting force on surface loops or distorting secondary structure. Starts at 0.0 on the reference.

Rationale:
  - Diagnosis      : Round 1 opened the buried adenylate-kinase pocket in high-β states (openness 0.09→0.25–0.26 at β=4.5/6; ligand-COM displacement 1.8–2.9 Å; target achievement 0.92–0.98; pass 1.0; pLDDT 0.84–0.86), confirming a closed→open breathing pathway. BUT it suffered a catastrophic numerical collapse at intermediate β=3 (actual CV 220±362 Å, pLDDT 0.768, pass 0.60): 2/5 particles fragmented, generating spurious single-residue RMSF hotspots (45,95,66,68,109 = 1800–3300 Å) far from the pocket and inflating the global Cα RMSF to 372 Å. The negative direction (-1) barely moved (openness 0.066, lig disp 0.44 Å), consistent with the buried closed reference sitting at a compaction floor. Because PCA was dominated by the broken particles, PC1–ANM overlap is only 0.047 (non-physical motion) and pocket RMSF share is just 0.23 (off-pocket dilution).
  - Hypothesis     : The default is a closed, buried AK holo state; the biologically accessible alternate is the open apo state, reached by coupled LID (122–159) and NMP (30–60) domain detachment from a rigid CORE anchor (8–16 ∪ 196–205). The round-1 centroid CV was already directionally correct but the intermediate-β explosion reflects overly aggressive guidance with no gradient clipping and too few particles. I therefore re-formulate the CV as the mean of the LID–CORE and NMP–CORE centroid separations (a pure internal-distance, SE(3)-invariant 'two-domain breathing' coordinate anchored on the rigid core, which concentrates force on the true breathing DOF instead of surface loops) and simultaneously soften the physics: lower α, add grad_clip_norm, raise tstop to leave more unguided healing steps, and use 8 particles/beta for robust SMC selection.
  - Expected Effect: Eliminate the β=3 fragmentation (target pass_rate ≥0.95, no single-residue RMSF >50 Å, global Cα RMSF drop to <30 Å), keep pLDDT ≥0.88 for all β, and produce a monotonic openness/lining-Rg increase along the β sweep [−1.5,1.5,3.0,4.5,6.0] with pocket RMSF share rising above 0.4 and PC1–ANM overlap improving as the ensemble is dominated by genuine LID/NMP breathing rather than collapse.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-1.5, 1.5, 3.0, 4.5, 6.0]
Steering    : {"mode": "hybrid", "alpha": 16, "num_sampling_steps": 40, "num_particles": 8, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 6}
Validation  : {"name": "pocket_cleft_lid_nmp_open", "shape": [2], "elapsed_ms": 6.244366999453632, "grad_norm": 0.32166367769241333, "ref_cv_value": 0.0, "se3_max_diff": 3.814697265625e-06}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    lid_res = list(range(122, 160))       # LID / gating wall
    nmp_res = list(range(30, 61))         # NMP lobe
    core_res = list(range(8, 17)) + list(range(196, 206))  # rigid anchor

    lid_ca = ctx.residue_ca_indices(lid_res, chain_id=None).to(dev)
    nmp_ca = ctx.residue_ca_indices(nmp_res, chain_id=None).to(dev)
    core_ca = ctx.residue_ca_indices(core_res, chain_id=None).to(dev)

    lid = coords[:, lid_ca, :].mean(dim=1)
    nmp = coords[:, nmp_ca, :].mean(dim=1)
    core = coords[:, core_ca, :].mean(dim=1)

    d_lid = torch.sqrt(((lid - core) ** 2).sum(dim=-1) + 1e-8)
    d_nmp = torch.sqrt(((nmp - core) ** 2).sum(dim=-1) + 1e-8)
    val = 0.5 * d_lid + 0.5 * d_nmp

    with torch.no_grad():
        r = ref_coords.to(dev)
        r_lid = r[lid_ca, :].mean(dim=0)
        r_nmp = r[nmp_ca, :].mean(dim=0)
        r_core = r[core_ca, :].mean(dim=0)
        r_dlid = torch.sqrt(((r_lid - r_core) ** 2).sum() + 1e-8)
        r_dnmp = torch.sqrt(((r_nmp - r_core) ** 2).sum() + 1e-8)
        ref_val = 0.5 * r_dlid + 0.5 * r_dnmp

    return val - ref_val
