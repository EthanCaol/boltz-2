"""LLM-designed protein-specific Collective Variable.

Target ID   : P69441_relay
Round       : 3
CV Name     : core_anchored_lid_nmp_breathing
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T09:32:25Z
Description : Signed Angstrom change (relative to the reference structure, starts at 0.0) of a two-domain breathing coordinate: 0.5*||centroid(CA of LID 119-167) - centroid(CA of CORE)| + 0.5*||centroid(CA of NMP 29-60) - centroid(CA of CORE)||, with CORE = 1-28 + 61-118 + 168-214 (~133 residues). Using the whole structured core as the anchor dilutes the core per-atom gradient ~7x so guidance work concentrates on the two genuinely mobile adenylate-kinase domains (LID, NMP) instead of dragging a small floor patch. Pure internal centroid distances => exactly SE(3) invariant.

Rationale:
  - Diagnosis      : Round 2 delivered a clean, physically healthy and monotone pathway (pass=0.88, clash/break=0.00, PC1=75.4% with beta-monotonicity rho=0.90, PC1-vs-ANM cos=0.697 on mode 1 'cavity_breathing'), but it clearly UNDER-SHOT its targets: requested betas 1.5/3/4.5/6 returned actuals -0.16/0.37/0.94/1.05 (achievement 0.12-0.21), and the pocket barely remodeled (openness 0.072->0.113, lining_Rg 8.67->8.97 A, ligand COM drift <1.5 A). RMSF was dominated by the two genuinely mobile elements (47-58, NMP lobe, peak 6.27 A; 139-158, LID loop, peak 4.88 A) while 124-133 (3.7 A from ligand) also moved. Diagnosis of the under-achievement: the Round-2 CV anchored on a tiny 19-residue 'floor' (8-16 + 196-205). For a centroid-separation CV the per-atom gradient scales as 1/N_group, so those 19 floor residues received ~5x the per-atom force of the 38-residue LID and 31-residue NMP groups - guidance energy was spent dragging/distorting a small core patch instead of separating the domains, and the coordinate saturated near +1.0 A.
  - Hypothesis     : Adenylate kinase (P69441) opens by rigid-body rotation of the LID (119-167) and NMP (29-60) domains away from the CORE (1-28, 61-118, 168-214) about the ANM mode-1/3 hinge hotspots (38-45, 50-57, 160-166); the default prediction is a closed, buried state (openness 0.09) so the unseen alternative is the ligand-releasable OPEN apo-like state. Re-formulating the same breathing coordinate with the ENTIRE structured CORE (~133 res) as the anchor dilutes the core per-atom gradient ~7x, so nearly all steering work goes into the two mobile domains and the CV no longer saturates. Because the pathway is already monotone and clean (PB08), I relay the reference onto the beta=4.5 structure (pLDDT 0.898, pass=1.00) - banking the ~1 A already traversed - and push further along the same opening coordinate into the next basin with a moderate alpha increase.
  - Expected Effect: Signed two-domain breathing coordinate (0.5*d(LID,CORE)+0.5*d(NMP,CORE)) with full-core anchoring should achieve 0.4-1.5 A of additional separation at beta targets 1.0-4.5 measured from the relayed open state (achievement ratio rising from ~0.2 to >=0.4). Expect lining_Rg >9.1 A and openness >0.13 (vs 8.97 / 0.11), ligand COM displacement staying <2 A (no ligand ejection), pocket RMSF share rising above 0.27 with continued motion localized in 47-58 and 139-158, physical pass_rate >=0.85 with clash_rate 0.00, and PC1-vs-ANM overlap maintained/improved.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [1.0, 2.0, 3.0, 4.5]
Steering    : {"mode": "hybrid", "alpha": 25, "num_sampling_steps": 40, "num_particles": 6, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 5}
Validation  : {"name": "core_anchored_lid_nmp_breathing", "shape": [2], "elapsed_ms": 4.971816997567657, "grad_norm": 0.18891920149326324, "ref_cv_value": 0.0, "se3_max_diff": 3.814697265625e-06}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    ca = ctx.ca_idx.to(dev)
    res_ids = ctx.prot_res_id.to(dev)
    n_max = int(res_ids.max().item()) if res_ids.numel() > 0 else 0

    def res_mask(res_list):
        flag = torch.zeros(n_max + 1, dtype=torch.bool, device=dev)
        idx = torch.tensor(res_list, dtype=torch.long, device=dev)
        idx = idx[(idx >= 1) & (idx <= n_max)]
        if idx.numel() > 0:
            flag[idx] = True
        m = flag[res_ids]
        if int(m.sum().item()) == 0:
            m = torch.ones_like(res_ids, dtype=torch.bool, device=dev)
        return m

    lid_mask = res_mask(list(range(119, 168)))
    nmp_mask = res_mask(list(range(29, 61)))
    core_mask = res_mask(list(range(1, 29)) + list(range(61, 119)) + list(range(168, 215)))

    ca_lid = ca[lid_mask]
    ca_nmp = ca[nmp_mask]
    ca_core = ca[core_mask]

    def coord_of(c):
        c_lid = c[ca_lid].mean(dim=0)
        c_nmp = c[ca_nmp].mean(dim=0)
        c_core = c[ca_core].mean(dim=0)
        v1 = c_lid - c_core
        v2 = c_nmp - c_core
        d1 = torch.sqrt((v1 * v1).sum() + 1e-8)
        d2 = torch.sqrt((v2 * v2).sum() + 1e-8)
        return 0.5 * d1 + 0.5 * d2

    with torch.no_grad():
        ref_val = coord_of(ref_coords.to(dev))

    vals = []
    for b in range(coords.shape[0]):
        vals.append(coord_of(coords[b]))
    val = torch.stack(vals)
    return val - ref_val
