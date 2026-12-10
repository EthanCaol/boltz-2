"""LLM-designed protein-specific Collective Variable.

Target ID   : mdfA_transporter_v2
Round       : 1
CV Name     : anm1_rocker_switch_amplitude
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T09:58:53Z
Description : Signed amplitude (Angstrom, RMSD-like) of the current C-alpha displacement field projected onto the dominant cavity_breathing ANM mode (mode 1) after differentiable Kabsch alignment onto the reference. Captures the MFS rocker-switch / scissor coordinate between the N-terminal (TM1-6) and C-terminal (TM7-12) helical bundles, whose hotspots are the cytoplasmic hairpins 183-198 and 267-270. Falls back to an N-half/C-half centroid gape distance if ANM modes are unavailable.

Rationale:
  - Diagnosis      : mdfA_transporter_v2 is a 387-residue single-domain, essentially all-helical (H=323, structured=0.83, pLDDT=0.929, mean PAE=5.31) major-facilitator-superfamily transporter. The Apo cavity grid reports a closed_buried state (burial=0.85, openness=0.15, lining_Rg=15.08 A, SASA=3726 A^2) with a large ~2000 A^3 internal cavity whose 0-5 A shell (91 residues) spans both sequence halves (13-141 and 182-348) across the TM6/TM7 hairpin (182-199) and the 252-271 stretch. ANM is dominated by two cavity_breathing modes (w1=0.29 collectivity 0.45, w2=0.22) with hotspots 183-194 and 267-270, i.e. exactly the cytoplasmic hairpin loops that couple the N-terminal (TM1-6) and C-terminal (TM7-12) bundles. No ligand, no PAE inter-domain block => the relevant degree of freedom is the global rocker-switch/scissor between the two helical halves, not a local loop.
  - Hypothesis     : The Boltz-2 default is a partially occluded rocker-switch state, and the unseen alternative basin is a rocker-switched (inward- or outward-open) conformation that lies along ANM mode 1. A CV equal to the signed projection of the C-alpha displacement field onto the (translation-projected, unit-normalised) mode-1 eigenvector, divided by sqrt(N_Ca) so it is an RMSD-like amplitude in Angstrom that starts at 0.0 at the reference, directly measures progress along the lowest-energy collective breathing mode. Because this is a global collective coordinate, gradients are distributed over all 387 Ca atoms (O(1/N) per-atom dilution) so alpha must be high with always_nonzero gamma; sweeps in BOTH signs are required since the default could be either more open or more closed than the alternate basin.
  - Expected Effect: Beta sweep +/-0.75 to +/-3.0 A along mode 1 should yield smooth, monotone families: RMSF localised at hotspots 183-198 and 267-270 with hinge-like relative motion between the N- and C-terminal helical halves, PC1_beta_spearman >= 0.85-0.95, global structured RMSD growing ~linearly with |beta| while core intra-helical geometry is preserved by hybrid native physical potentials; in one sign the 0-5 A lining shell should expand (lining_Rg > 15.1 A, higher cavity openness/SASA, larger putative cavity volume), in the other it should compact toward a more occluded state. Target physical pass_rate >= 0.80.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-3.0, -1.5, -0.75, 0.75, 1.5, 3.0]
Steering    : {"mode": "hybrid", "alpha": 45, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "anm1_rocker_switch_amplitude", "shape": [2], "elapsed_ms": 61.34490799740888, "grad_norm": 0.0718885138630867, "ref_cv_value": 2.921200348282582e-07, "se3_max_diff": 9.220093488693237e-08}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    ca_idx = ctx.ca_idx.to(dev)
    N = int(ca_idx.shape[0])
    B = coords.shape[0]
    M = coords.shape[1]
    ref = ref_coords.to(dev)

    mask = torch.zeros(M, dtype=torch.bool, device=dev)
    mask[ca_idx] = True
    tgt = ref.unsqueeze(0).expand(B, M, 3).contiguous()
    aligned = differentiable_rigid_align(coords, tgt, align_mask=mask)

    ca_cur = aligned[:, ca_idx, :]
    ca_ref = ref.index_select(0, ca_idx).unsqueeze(0)
    delta = ca_cur - ca_ref

    modes = ctx.anm_modes
    if modes is not None:
        m = modes[0].to(dev).detach()
        if m.shape[0] > N:
            m = m[:N]
        m = m - m.mean(dim=0, keepdim=True)
        m = m / (torch.sqrt((m * m).sum()) + 1e-8)
        proj = (delta * m.unsqueeze(0)).sum(dim=2)
        cv = proj.sum(dim=1) / math.sqrt(float(N))
    else:
        rid = ctx.prot_res_id.to(dev)
        half = rid <= 190
        a_idx = ca_idx[half]
        b_idx = ca_idx[~half]
        caa = ca_cur[:, a_idx, :].mean(dim=1)
        cab = ca_cur[:, b_idx, :].mean(dim=1)
        d = torch.sqrt(((caa - cab) ** 2).sum(dim=1) + 1e-8)
        ra = ref.index_select(0, a_idx).mean(dim=0, keepdim=True)
        rb = ref.index_select(0, b_idx).mean(dim=0, keepdim=True)
        d0 = torch.sqrt(((ra - rb) ** 2).sum(dim=1) + 1e-8)
        cv = d - d0
    return cv
