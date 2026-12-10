"""LLM-designed protein-specific Collective Variable.

Target ID   : P79345
Round       : 2
CV Name     : cleft_aperture_gating
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T08:59:32Z
Description : Mean Cbeta-Cbeta distance across the 8 tight pocket-mouth 'zipper' pairs (20-36, 36-96, 96-100, 96-128, 101-128, 56-64, 56-66, 105-126) that close the closed_buried ligand cleft of P79345, returned as a signed angstrom change relative to the reference. Larger = cleft/pocket opening, smaller = closure. With a relayed reference the value is measured from the already-opened intermediate state.

Rationale:
  - Diagnosis      : Round 1 was physically flawless (pass_rate=1.00, clash/break/plddt_drop all 0.00) with a perfectly monotonic pathway (PC1 monotonicity=1.0, PC1=37.9%), but severely under-achieved the beta targets (achievement ~0.5: +2->+1.07, -2->-1.07). The result is only 0.35 A global RMSF and essentially unchanged pocket openness (0.19-0.22) despite beta-sweep; the closed_buried pocket (burial=0.79) never opens. The cleft-aperture CV is directionally correct (lining_Rg rises monotonically 9.82(-1)->10.26(+2)) and motion is correctly localized to the ligand-proximal gating rim (RMSF hotspot 56/59-64 at 5.3 A from ligand), so the CV and the region are right - only the amplitude is ~half of requested because the diffusion prior + native physical potentials restore to the reference faster than alpha=25 can push.
  - Hypothesis     : Under-achievement is a force-balance/dilution problem, not a wrong CV. Because Round 1 is clean and monotonic along the opening coordinate, relay re-anchoring at the beta=+2 opened conformer moves the prior/reference center onto the opened state, eliminating the ~half-amplitude restoring penalty so that cumulative opening can traverse the high-barrier open basin. Combined with higher alpha (~40) and a positive beta sweep measured from the opened reference, this should convert the shallow aromatic cleft 'zipper' (tight 6-9 A pocket-mouth CB-CB pairs) into a genuinely open, solvent-accessible mouth.
  - Expected Effect: Cumulative cleft opening ~2-4 A beyond Round 1 (relayed +2 state plus 0.5-3.5 A additional), global RMSF rising from 0.35 to ~0.6-0.9 A localized at the 56-66 / 96-101-128 gating rim, lining_Rg and ray-cast pocket openness increasing monotonically with beta, while pass_rate stays >=0.9 (hybrid native physical potentials + relaxed grad_clip protect stereochemistry).

Potential   : {"kind": "harmonic", "beta": 0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [0.5, 1.5, 2.5, 3.5]
Steering    : {"mode": "hybrid", "alpha": 40, "num_sampling_steps": 40, "num_particles": 6, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 3}
Validation  : {"name": "cleft_aperture_gating", "shape": [2], "elapsed_ms": 5.69790000008652, "grad_norm": 0.6845987439155579, "ref_cv_value": 0.0, "se3_max_diff": 9.5367431640625e-07}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    res_ids = ctx.prot_res_id.to(dev)
    cb = ctx.cb_idx.to(dev)
    pairs = [(20,36),(36,96),(96,100),(96,128),(101,128),(56,64),(56,66),(105,126)]
    pair_cb = []
    for a, b in pairs:
        pa = int((res_ids == a).nonzero(as_tuple=True)[0][0].item())
        pb = int((res_ids == b).nonzero(as_tuple=True)[0][0].item())
        pair_cb.append((int(cb[pa].item()), int(cb[pb].item())))

    def aperture(c):
        vals = []
        for ia, ib in pair_cb:
            diff = c[:, ia, :] - c[:, ib, :]
            d = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)
            vals.append(d)
        return torch.stack(vals, dim=1).mean(dim=1)

    with torch.no_grad():
        ref = ref_coords.to(dev).unsqueeze(0)
        ref_val = aperture(ref)
    return aperture(coords) - ref_val
