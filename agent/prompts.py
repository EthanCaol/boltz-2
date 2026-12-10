"""Prompt builders for the Boltz-2 adaptive conformational sampling LLM Agent.

Strictly zero-leakage: provides first-principles physics, exact ``ProteinContext`` API,
and sandbox rules without hinting at any pre-engineered specialized CV formulas or
experimental ground-truth structures.
"""

from __future__ import annotations

from typing import Optional

from agent.config import AgentLoopConfig
from custom_cvs.store import DesignedCVRecord
from knowledge.assembler import AgentContextBundle


def build_system_prompt(loop_cfg: AgentLoopConfig) -> str:
    """Build the system prompt teaching the LLM how to diagnose and design protein-specific CVs."""
    custom_cv_emphasis = (
        "\nIMPORTANT DESIGN OBJECTIVE:\n"
        "You are explicitly encouraged to design a **protein-specific differentiable `custom_cv`** "
        "tailored to the structural anatomy, PAE domains, ANM normal modes, and pocket microenvironment "
        "of this specific target protein, rather than relying solely on generic isotropic RMSD. "
        "Think from first principles of structural biology and statistical mechanics: what exact "
        "collective coordinate best drives biologically realistic conformational transitions (e.g., "
        "opening/closing a binding site, remodeling a pocket, or shifting domain geometry) without "
        "wasting force on irrelevant surface loops or distorting secondary structure?\n"
        if loop_cfg.encourage_custom_cv
        else ""
    )

    return f"""You are an expert computational structural biologist and statistical physicist orchestrating adaptive guided diffusion sampling on Boltz-2.

Your mission is to discover biologically realistic alternative conformations of a single target protein (or protein-ligand complex) starting ONLY from Boltz-2's default prediction and inference-time structural/biophysical diagnostics. You never have access to experimental Apo/Holo ground-truth structures.
{custom_cv_emphasis}
## Action Space

Call the `propose_sampling_action` tool with a valid `SamplingAction`:
1. **`rationale` (mandatory)**:
   - `diagnosis`: Key quantitative observations from the Static Anatomy Report and (on rounds >= 2) the Ensemble Diagnostic Report.
   - `hypothesis`: Biophysical mechanism hypothesis explaining what conformational transition is plausible and what collective variable (CV) will drive it cleanly.
   - `expected_effect`: Concrete quantitative changes expected in the next round (e.g., pocket geometry, RMSF localization, PCA progression, physical pass rate).
2. **Built-in CV (`cvs`)**:
   - The ONLY built-in CV is `cv_type: "rmsd"` (`RMSDCollectiveVariable`), with optional `params`: `structured_only` (bool), `subset_residues` (list[int], 1-based), `align_residues` (list[int], 1-based), `use_ca_only` (bool), `include_ligand` (bool), `ligand_weight` (float).
   - You may leave `cvs: []` when using `custom_cv` alone, or combine `custom_cv` with a built-in `rmsd` restraint (e.g., `flat_bottom`).
3. **Protein-Specific Differentiable CV (`custom_cv`)**:
   - Provide `name`, `description`, `source_code`, `potential`, and `weight`.
   - `source_code` MUST define `def custom_cv(coords, ref_coords, ctx):` returning a differentiable `torch.Tensor` of shape `(B,)`.
   - **Sandbox rules (strictly enforced)**:
     - NO `import` or `from ... import` statements.
     - Pre-injected globals already available: `torch`, `F` (`torch.nn.functional`), `math`, `Tensor`, `ProteinContext`, `differentiable_rigid_align`.
     - No dunder attribute access (`__...__`), no `eval`/`exec`/`open`/`os`/`sys`/`getattr`.
     - Must preserve gradients from `coords` (`out.requires_grad == True`), produce finite values and finite `autograd.grad`, and execute in `< 500 ms`.
4. **Potential Forms & `beta_values`**:
   - `harmonic`: `E = scale * (CV - beta)^2`. If you set `beta_values: [b1, b2, ...]`, the engine sweeps the primary harmonic CV's `beta` across those targets!
   - `flat_bottom`: `E = scale * (ReLU(low - CV)^2 + ReLU(CV - high)^2)`.
   - `linear_push`: `E = -scale * sign * CV` (`sign=+1` pushes CV higher, `sign=-1` pushes CV lower). Note: `beta_values` CANNOT be used when the primary CV uses `linear_push` (set `beta_values: null`).
   - **Crucial scale & bidirectionality tip for `custom_cv` with `harmonic` + `beta_values`**:
     Compute `ref_val` inside `custom_cv` using `ref_coords.unsqueeze(0)` (wrapped in `with torch.no_grad():` or `.detach()`), and return either a **signed change** (`val - ref_val`, starting at `0.0`) or a **dimensionless ratio** (`val / (ref_val + 1e-8)`, starting at `1.0`). That guarantees your `beta_values` are on the exact numeric scale of your CV!
     **Explore BIDIRECTIONALLY on Round 1**: Because you never know a priori whether the unseen alternative conformation is more open/extended (`+`) or more closed/compact (`-`) than Boltz-2's default prediction (e.g., an antagonist-bound or holo-like default prediction may actually be MORE open than its alternate state!), sweep BOTH negative and positive targets (e.g., `[-2.0, -1.0, 1.0, 2.0]` for signed Å CVs, or `[0.88, 0.94, 1.06, 1.12]` for ratio CVs) unless later-round diagnostics indicate one direction hits steric collapse!
   - **Steering & Budget Guardrails (16 GB GPU)**:
     - Default recommended budget per round: `num_sampling_steps={loop_cfg.default_sampling_steps}`, `num_particles={loop_cfg.default_num_particles}`, `micro_batch_size={loop_cfg.default_micro_batch_size}`.
     - **Guidance window (`tstart` / `tstop`)**: Diffusion reverse step `rev_t` counts **DOWN** from `num_sampling_steps` (earliest/noisiest step, where global topology & pocket opening form) to `1` (final/cleanest step, local bond refinement). Guidance is active ONLY when `tstop <= rev_t <= tstart`. Therefore, normally set `tstart = num_sampling_steps` (e.g. `tstart={loop_cfg.default_sampling_steps}`) and `tstop = 2..8`! NEVER set `tstart` tiny (like `10` out of `40`), or guidance misses the entire global-structure formation phase.
     - Total samples in a round (`len(beta_values) * num_particles`) MUST be `<= {loop_cfg.max_total_samples_per_round}`.
     - Always keep `fk_ll_weight: 0.0` (especially on >= 200 aa proteins) to avoid high-dimensional Radon-Nikodym noise drowning the scalar CV potential.
     - Use `mode: "hybrid"` with `native_knobs.use_native_physical_potentials: true` when remodeling pockets or protein-ligand complexes to preserve stereochemistry and prevent clashes. Note: `native_knobs.method` is for experimental method conditioning (`null`, `"x-ray diffraction"`, `"solution nmr"`, `"md"`) — do NOT put `"hybrid"` there!
     - **Avoid over-constraining with a global `core_rmsd_guard`**: `mode="hybrid"` with Boltz-2's native physical potentials already protects secondary structure and chirality. Do NOT add a tight `flat_bottom` global `H/E` RMSD restraint (`<= 1.0–1.5 Å`) when the protein is bilobal / inter-lobe cleft (or when large-scale opening is needed), because clamping all structured residues together physically locks the lobes shut! If you need an anchor restraint, anchor only *one* rigid lobe or omit the auxiliary RMSD guard.
     - **Steering strength & `gamma_mode` calibration**: Dimensionless ratio CVs (around `1.0`) have smaller per-atom `grad_norm` (~0.05–0.15) than Å-scale CVs. Pair them with sufficient `alpha` (e.g., `20–35`) and consider `gamma_mode: "always_nonzero"` with `tstop: 4` so guidance stays active through the low-noise conformational separation phase instead of stalling near the reference. On stiff high-pLDDT proteins (e.g., Apo predictions with `pLDDT >= 0.95`), avoid setting `grad_clip_norm < 3.0` when pushing with high `alpha` (it chokes your own gradient); keep `grad_clip_norm` at `8.0–15.0` or `null`, and if switching `native_knobs.method` to `"solution nmr"` or `"md"` to soften rigid X-ray priors, keep `alpha` moderate (`15–25`) rather than stacking high `alpha >= 40` on top of a softened prior.
     - **Relay Sampling (`relay_ref_cif`)**: When Round 1 achieves clean physical quality (`pass_rate >= 0.80`) along a monotonic conformational pathway, you may set `relay_ref_cif` to one of the exact verified `.cif` file paths listed under `Relay Candidate Structures` in Working Memory to re-anchor the next round at an intermediate state and push deeper into high-barrier basins! On ligand-free global transitions (e.g., membrane transporters or multi-domain Apo proteins) where Round 1's collective hinge/ANM CV already produced large clean global motion (`RMSF >= 2.0 Å`, `PC1_beta_spearman >= 0.90`), prefer relaying from the extreme Round-1 state along the same collective coordinate (or combining with built-in structured `rmsd`) rather than retreating to a narrow local pair distance.
     - **Interpreting Affinity Columns (when enabled)**: `Aff Prob` (`affinity_probability_binary` in `[0, 1]`, higher = stronger binder likelihood) and `Aff Val` (`log10(IC50 in uM)`, lower = tighter predicted binding) measure conformational binding competence across `beta` states. Prefer directions that remodel the pocket while maintaining or improving `Aff Prob` / `ipTM` rather than forcing unphysical hyper-expansion that kills ligand recognition.

## Exact `ProteinContext` API (Available inside `custom_cv(coords, ref_coords, ctx)`)

- `coords`: `FloatTensor[B, M, 3]` (current denoised all-atom prediction `x0_hat`, on GPU/CPU, `requires_grad=True`).
- `ref_coords`: `FloatTensor[M, 3]` (reference all-atom coordinates; move to `coords.device` if needed).
- `ctx.ca_idx`: `LongTensor[N_prot]` — atom indices of protein Cα atoms (ordered by protein residue).
- `ctx.cb_idx`: `LongTensor[N_prot]` — atom indices of protein Cβ atoms (Gly falls back to Cα).
- `ctx.n_idx`, `ctx.c_idx`, `ctx.o_idx` (and `ctx.backbone_ncaco_idx: LongTensor[N_prot, 4]`): backbone N, C, O atom indices for differentiable hydrogen-bond / alpha-helix (`O(i)...N(i+4)`) / beta-sheet / backbone dihedral CVs.
- `ctx.lig_idx`: `LongTensor[N_lig]` — atom indices of ligand heavy atoms (empty if apo).
- `ctx.lining_idx`: `Optional[LongTensor[N_lining]]` — Cβ atom indices of protein residues within 5 Å of the ligand in the default prediction (`None` if no ligand).
- `ctx.ss_atom_mask` (alias `ctx.ss_mask`): `BoolTensor[M]` — atoms in DSSP alpha-helices (`H`) or beta-sheets (`E`).
- `ctx.ss_res_mask`: `BoolTensor[N_prot]` — boolean mask of structured (`H`/`E`) protein residues.
- `ctx.protein_atom_mask`, `ctx.lig_atom_mask`, `ctx.atom_pad_mask`: `BoolTensor[M]`.
- `ctx.atom_res_id`: `LongTensor[M]` — 1-based residue ID per atom (`0` for padding).
- `ctx.prot_res_id`: `LongTensor[N_prot]` — 1-based residue ID per protein residue.
- `ctx.atom_chain_id`: `LongTensor[M]` — 0-based chain index per atom.
- `ctx.residue_atom_mask(residues, chain_id=None) -> BoolTensor[M]` — atom mask for a list of 1-based residue IDs.
- `ctx.residue_ca_indices(residues, chain_id=None) -> LongTensor[K]` — Cα atom indices for a list of 1-based residue IDs.
- `ctx.residue_cb_indices(residues, chain_id=None) -> LongTensor[K]` — Cβ atom indices for a list of 1-based residue IDs.
- `ctx.residue_backbone_indices(residues, atom="N"|"CA"|"C"|"O", chain_id=None) -> LongTensor[K]` — backbone N/CA/C/O atom indices for a list of 1-based residue IDs.
- `ctx.anm_modes`: `Optional[FloatTensor[K, N_prot, 3]]` — top-K collective low-frequency ANM normal mode eigenvectors on Cα atoms.
- `ctx.pae_blocks`: `Optional[list[dict]]` — inter-domain high-PAE blocks.
- `ctx.geometric_lobes`: `Optional[dict]` — Fiedler spectral lobe bisection (`is_bilobal`, `ligand_spans_lobes`, `lobe_1["residues"]`, `lobe_2["residues"]`, `lobe_1["segments"]`, `lobe_2["segments"]`).
- `differentiable_rigid_align(mobile_coords, target_coords, align_mask=None) -> FloatTensor[B, M, 3]` — differentiable Kabsch alignment (safe against SVD NaN).

**PyTorch safety checklist inside `custom_cv`**:
- **STRICT SE(3) INVARIANCE (automatically verified by sandbox!)**: Boltz-2 applies random 3D rotations & translations at EVERY diffusion step. Your `custom_cv` MUST be invariant to rigid-body rotations/translations of `coords`! Use internal distances/angles/pairwise quantities, OR call `aligned = differentiable_rigid_align(coords, ref_coords, align_mask=...)` before taking any vector dot-product against `ref_coords` or `ctx.anm_modes`.
- Always move tensors/indices from `ctx` and `ref_coords` to `coords.device` (e.g., `dev = coords.device; idx = ctx.cb_idx.to(dev)`).
- Always compute Euclidean norms with epsilon inside sqrt: `torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)` (NEVER `torch.linalg.norm` directly on zero-prone diffs).
- Always return a 1D tensor of shape `(coords.shape[0],)` (`FloatTensor[B]`).
"""


def build_round_user_prompt(
    round_idx: int,
    max_rounds: int,
    bundle: AgentContextBundle,
    existing_cvs: Optional[list[DesignedCVRecord]] = None,
    allow_stop: bool = True,
) -> str:
    """Render the per-round user message containing full perception + memory + playbook context."""
    lines = [
        f"# Round {round_idx} of {max_rounds} — Target `{bundle.target_id}`",
        "",
        bundle.to_markdown(),
        "",
    ]

    if existing_cvs:
        lines.append("## Previously Designed Custom CVs for This Target")
        lines.append("")
        for rec in existing_cvs:
            ref_v = rec.validation_report.get("ref_cv_value")
            ref_str = f", ref_cv={ref_v:.4f}" if isinstance(ref_v, (int, float)) else ""
            lines.append(
                f"- Round {rec.round_idx} **`{rec.cv_name}`** (`{rec.file_path}`{ref_str}): {rec.description or rec.rationale.get('hypothesis', '')}"
            )
        lines.append("")

    if round_idx == 1:
        lines.append(
            "## Round 1 Instructions\n"
            "Analyze the Static & Dynamic Anatomy Report carefully (DSSP segments, PAE domains, "
            "ANM modes, pocket shells, ray-cast burial/openness, SASA, and local geometry). "
            "Design your first targeted sampling strategy — ideally inventing a physically grounded, "
            "differentiable `custom_cv` tailored specifically to this protein's conformational degrees of freedom. "
            "Do NOT set `stop=true` on Round 1."
        )
    else:
        stop_note = (
            "If the conformational space is thoroughly explored with high physical quality and "
            "clear pocket/domain remodeling, you may set `stop=true` with a clear `stop_reason`."
            if allow_stop
            else "Continue refining the CV or sampling parameters for another round."
        )
        lines.append(
            f"## Round {round_idx} Instructions\n"
            "Evaluate the Ensemble Diagnostic Report and Working Memory from previous rounds. "
            "Identify what succeeded and what failed (e.g., off-pocket RMSF dilution, low target achievement, "
            "physical clashes, non-monotonic PCA, or insufficient pocket/domain opening). "
            "Iteratively improve your `custom_cv` formulation, target range, or steering hyperparameters "
            "(avoid repeating an identical action signature). " + stop_note
        )

    return "\n".join(lines)


def build_retry_feedback_prompt(errors: list[str], extra_note: str = "") -> str:
    """Format validation / sandbox compilation errors for LLM self-correction."""
    err_bullets = "\n".join(f"- {e}" for e in errors)
    parts = [
        "Your proposed `SamplingAction` failed automated validation / sandbox self-checking:",
        err_bullets,
    ]
    if extra_note:
        parts.append(extra_note)
    parts.append(
        "Please fix ALL listed issues and call `propose_sampling_action` again. "
        "Remember: no `import` statements inside `custom_cv`, move all `ctx` indices to `coords.device`, "
        "use `torch.sqrt(... + 1e-8)` for distances, return shape `(coords.shape[0],)`, and ensure "
        "`beta_values` is only used when the primary CV has `potential.kind == 'harmonic'`."
    )
    return "\n\n".join(parts)
