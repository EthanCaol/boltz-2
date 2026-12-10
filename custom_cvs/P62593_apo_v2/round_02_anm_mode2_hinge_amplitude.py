"""LLM-designed protein-specific Collective Variable.

Target ID   : P62593_apo_v2
Round       : 2
CV Name     : anm_mode2_hinge_amplitude
Model       : commandcode-plan/deepseek/deepseek-v4.1-flash-fast
Timestamp   : 2026-12-10T10:53:55Z
Description : SE(3)-invariant signed per-residue RMS amplitude (Å) of the aligned Cα displacement projected onto ANM Mode 2 (domain_hinge, collectivity 0.54). Couples the entire moving domain rather than two centroids, giving a large coherent per-atom gradient. Falls back to the round-1 inter-jaw CB centroid distance change if ANM modes are unavailable.

Rationale:
  - Diagnosis      : Round 1's custom inter-jaw centroid-CB distance CV produced impeccable physics (pass_rate=1.00, clash=0.00, break=0.00) and perfectly monotonic PCA (PC1=48%, Spearman=1.00, best ANM overlap cos=0.674 with Mode 2=domain_hinge), but it badly UNDER-ACHIEVED its own beta targets: ±2.5 Å requested -> only ±0.45/-0.46 Å actual (achievement ≈0.18–0.21), and global Cα RMSF stayed at 0.22 Å. So the direction of the collective coordinate is correct, but the magnitude of real conformational change is ~5x too small. Root cause: a centroid-to-centroid distance concentrates its gradient onto just two ~30-residue jaw midpoints (O(1/n) per atom), leaving most of the moving domain unconstrained and diluting gradient through a very stiff single-domain prior (pLDDT 0.981, PDE 0.29).
  - Hypothesis     : Because the observed PC1 aligns best with ANM Mode 2 (domain_hinge, collectivity 0.54, hotspots 82-91/242-247/9-16), the functional coordinate is a coherent full-domain hinge, not a two-centroid lever. I will replace the diluted centroid-distance CV with a signed, RMS-normalized PROJECTION of the rigidly-aligned Cα displacement onto ANM Mode 2. This couples every residue of the moving domain with a coherent per-atom weight and, after /sqrt(N) normalization, reports the per-residue RMS amplitude in Å along the hinge, giving a much larger O(1)-per-mode response for the same structural effort. Combined with softening the experimental-method prior (method='solution nmr' to reduce X-ray-like rigidity), raising alpha 35->70, always_nonzero gamma with tstop=3, and grad_clip_norm=12 (not choking the strong push), the ensemble should traverse a genuinely larger hinge/pocket-remodeling excursion while hybrid physical potentials preserve stereochemistry.
  - Expected Effect: Target achievement ratio should climb from ~0.20 to >=0.4–0.6 (actual |CV| >=0.8–1.2 Å RMS along Mode 2), global Cα RMSF should rise from 0.22 Å to >=0.5–0.9 Å localized to hinge hotspots 82-91/242-247 and the cavity-lining jaws (62-91, 191-249), pocket lining_Rg should shift by >0.3 Å between beta extremes, while keeping pass_rate >=0.85, clash_rate ~0, and PC1_beta monotonicity (Spearman >=0.9).

Potential   : {"kind": "harmonic", "beta": 0.0, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 1}
Beta Values : [-2.0, -1.0, 1.0, 2.0]
Steering    : {"mode": "hybrid", "alpha": 70, "num_sampling_steps": 40, "num_particles": 5, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 3}
Validation  : {"name": "anm_mode2_hinge_amplitude", "shape": [2], "elapsed_ms": 21.853310005099047, "grad_norm": 0.08720415830612183, "ref_cv_value": 7.662785037609865e-07, "se3_max_diff": 2.3958273231983185e-06}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    ref = ref_coords.to(dev)
    B = coords.shape[0]
    M = coords.shape[1]
    ca = ctx.ca_idx.to(dev)
    N = ca.shape[0]
    # align current prediction onto reference using all protein CA
    align_mask = torch.zeros(M, dtype=torch.bool, device=dev)
    align_mask[ca] = True
    aligned = differentiable_rigid_align(coords, ref, align_mask=align_mask)
    cur_ca = aligned[:, ca, :]
    ref_ca = ref[ca, :].unsqueeze(0)
    delta = cur_ca - ref_ca  # [B,N,3]
    modes = ctx.anm_modes
    if modes is not None and modes.dim() == 3 and modes.shape[1] == N and modes.shape[0] > 0:
        md = modes.to(dev)  # [K,N,3]
        K = md.shape[0]
        idx = 1 if K > 1 else 0  # Mode 2 (domain_hinge) if available
        m = md[idx].reshape(-1)  # [3N]
        m = m / torch.sqrt((m * m).sum() + 1e-8)
        delta_flat = delta.reshape(B, N * 3)
        proj = torch.matmul(delta_flat, m)  # [B]
        cv = proj / math.sqrt(float(N))
        return cv
    # fallback: inter-jaw CB centroid distance change (JawA 62-91, JawB 191-249)
    jawA = list(range(62, 92))
    jawB = list(range(191, 250))
    ia = ctx.residue_cb_indices(jawA).to(dev)
    ib = ctx.residue_cb_indices(jawB).to(dev)
    curA = aligned[:, ia, :].mean(dim=1)
    curB = aligned[:, ib, :].mean(dim=1)
    refA = ref[ia, :].mean(dim=0, keepdim=True)
    refB = ref[ib, :].mean(dim=0, keepdim=True)
    dcur = torch.sqrt(((curA - curB) ** 2).sum(dim=-1) + 1e-8)
    dref = torch.sqrt(((refA - refB) ** 2).sum(dim=-1) + 1e-8)
    return dcur - dref
