"""LLM-designed protein-specific Collective Variable.

Target ID   : fs_4zrb
Round       : 1
CV Name     : anm_mode1_hinge_amplitude
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T09:38:23Z
Description : Signed Angstrom-scale amplitude of the collective domain-hinge coordinate. All-atom displacement of the Kabsch-aligned prediction (aligned on CA) is projected onto the ANM mode-1 direction field, broadcast per residue to every protein atom, with the disordered N-terminal residues 1-8 masked out and the field normalized to unit Frobenius norm, so the CV equals the RMS displacement along the hinge tangent and is 0.0 for the Boltz-2 reference prediction. Couples both hinge lobes (115-123 vs 34-66) cooperatively.

Rationale:
  - Diagnosis      : 123-aa single-domain beta-rich apo protein (H=18,E=54,C=51), pLDDT 0.919 / pTM 0.901 / mean PAE 3.85 A, but ANM spectrum is hinge-dominated: mode 1 (w=0.32, collectivity 0.55) hotspots 120-123 and 34-37, mode 3 (cavity_breathing) hotspots 35-37 and 121-123 (same two loci). Apo cavity 1 (256 A^3, burial 0.646, partially open) is lined by 1-6 and 49-54 and capped by 117-123, with a tight ladder of 6.0-6.7 A CB-CB contacts (64-120, 52-117, 62-123, 65-117, 61-123) marking a pinched C-terminal/mid-chain cleft. Residues 1-8 are disordered (pLDDT 0.57).
  - Hypothesis     : The biologically accessible alternative state is a cooperative hinge/lid motion between the C-terminal segment (~115-123) and the central beta-hairpin/loop region (~34-66) that breathes the partially open apo cavity. Isotropic RMSD would waste force on the disordered N-terminus (1-8) and surface loops, so I implement a directional hinge-amplitude CV: project the Kabsch-aligned all-atom displacement onto the ANM mode-1 direction field (residue mode vectors broadcast to all protein atoms, residues 1-8 masked, field normalized to unit Frobenius norm). The scalar is an Angstrom-scale (RMS-displacement) hinge amplitude that is exactly 0 at the Boltz-2 default, SE(3)-invariant, and couples BOTH lobes counter-rotatively instead of flopping a terminal tail. Sign of the ANM eigenvector is arbitrary, so I sweep bidirectionally to explore both pocket-closing and pocket-opening basins.
  - Expected Effect: 30 particles spanning +-1.0/+-2.0/+-3.5 A RMS hinge amplitude. Expect ensemble PC1 to explain >50% variance with RMSF localized to 115-123 and 34-40 (not the structured core), measurable remodeling of cavity 1 (shift in ray-cast median_hit / openness and SASA from 1276 A^2), physical pass rate >= 0.8 with mean pLDDT within ~0.03 of the 0.919 baseline and no loss of beta-sheet DSSP content.

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-3.5, -2.0, -1.0, 1.0, 2.0, 3.5]
Steering    : {"mode": "hybrid", "alpha": 25, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "anm_mode1_hinge_amplitude", "shape": [2], "elapsed_ms": 14.391251999768429, "grad_norm": 1.4344289302825928, "ref_cv_value": -1.063130002876278e-05, "se3_max_diff": 6.202608346939087e-05}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    B = coords.shape[0]
    ref = ref_coords.to(dev)
    ca = ctx.ca_idx.to(dev)
    Nres = int(ca.shape[0])
    prot_mask = ctx.protein_atom_mask.to(dev).bool()

    prids = ctx.prot_res_id.to(dev)
    arids = ctx.atom_res_id.to(dev).clamp(min=0)
    max_id = int(arids.max())
    pmax = int(prids.max())
    if pmax > max_id:
        max_id = pmax
    max_id = max_id + 1
    lut = torch.zeros(max_id + 1, dtype=torch.long, device=dev)
    lut[prids] = torch.arange(Nres, device=dev)
    atom_res = lut[arids.clamp(max=max_id)]

    keep = torch.ones(Nres, dtype=torch.bool, device=dev)
    nflex = 8 if Nres > 16 else 0
    if nflex > 0:
        keep[:nflex] = False

    m1 = None
    modes = ctx.anm_modes
    if modes is not None:
        tmp = modes[0].to(dev).float()
        if int(tmp.shape[0]) == Nres and int(tmp.shape[1]) == 3:
            m1 = tmp * keep.unsqueeze(-1).float()
    ok = False
    if m1 is not None:
        nrm = torch.sqrt((m1 * m1).sum() + 1e-12)
        if float(nrm) > 1e-4:
            ok = True
    if not ok:
        rc = ref[ca]
        cen = rc.mean(dim=0, keepdim=True)
        v = rc - cen
        v = v / torch.sqrt((v * v).sum(dim=-1, keepdim=True) + 1e-8)
        m1 = v * keep.unsqueeze(-1).float()

    field = m1[atom_res] * prot_mask.unsqueeze(-1).float()
    fn = torch.sqrt((field * field).sum() + 1e-12)
    field = (field / fn).detach()

    align_mask = torch.zeros(coords.shape[1], dtype=torch.bool, device=dev)
    align_mask[ca] = True
    refB = ref.unsqueeze(0).expand(B, -1, -1)
    aligned = differentiable_rigid_align(coords, refB, align_mask=align_mask)
    disp = aligned - refB
    cv = (disp * field.unsqueeze(0)).sum(dim=2).sum(dim=1)
    return cv
