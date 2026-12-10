"""Static domain knowledge: first-principles Boltz-2 diffusion steering physics and plugin index.

Note: To allow the LLM Agent to invent protein-specific collective variables from first
principles without bias or leakage, this module intentionally omits pre-baked specialized
CV formulas and only provides general diffusion steering physics and biophysical motion cues.
"""

from __future__ import annotations

from typing import Any

BOLTZ2_PHYSICS_GUIDE: dict[str, str] = {
    "tds_mechanism": (
        "Twisted Diffusion Sampling (TDS) backpropagates the CV potential gradient "
        "d(-E(x0_hat))/d(x_t) through Boltz-2's denoiser Jacobian. Early high-noise steps "
        "determine global topology and inter-domain geometry; late low-noise steps "
        "refine local bond lengths, chirality, and side-chain packing."
    ),
    "alpha_scaling_by_size": (
        "Gradient magnitude per atom depends on how the CV aggregates coordinates. "
        "Global RMSD averages squared displacements over all N_masked atoms, so its per-atom "
        "gradient scales as O(1 / N_masked): short proteins (~120 aa) respond cleanly around "
        "alpha=15-25, while large proteins (~400-500 aa) need alpha=40-80 with "
        "gamma_mode='always_nonzero'. Local or custom CVs acting on fewer atoms produce larger "
        "per-atom gradients and typically require gentler alpha (e.g., 5-25) or normalized scaling."
    ),
    "fk_weight_scaling": (
        "On medium-to-large proteins (>200 aa), the Radon-Nikodym proposal correction "
        "ll_diff sums over 3*M dimensions and can drown the O(1) scalar CV energy difference "
        "log_G, causing SMC to kill particles that moved away from the reference. "
        "Use fk_ll_weight=0.0 and min_noise_var_for_fk>=0.1 with fk_lambda=1.0-3.0 for clean "
        "potential-driven SMC selection."
    ),
    "physical_collapse_prevention": (
        "Excessive alpha, overly loose grad_clip_norm, or forcing strong guidance at the very "
        "final low-noise steps causes steric clashes, peptide breaks, or sliding-window pLDDT "
        "collapse. Mitigate via hybrid mode (adding Boltz-2 native VDW/chiral/planar potentials), "
        "raising tstop (leaving 5-20 unguided refinement steps), lowering alpha, or tightening "
        "grad_clip_norm."
    ),
    "alignment_and_isotropy": (
        "Isotropic global RMSD only rewards moving away from the reference in any arbitrary "
        "direction, which can dissipate motion into flexible terminal/surface loops instead of "
        "the functionally relevant binding site or conformational pathway. Moreover, Kabsch "
        "alignment on a small mobile subset absorbs part of its displacement into rigid-body "
        "rotation/translation. You can either decouple `align_residues` from `subset_residues` "
        "in built-in RMSD, or design a protein-specific differentiable `custom_cv` in PyTorch "
        "that directly captures the physical degrees of freedom of this target."
    ),
}

CONFORMATIONAL_MOTION_PRINCIPLES: dict[str, dict[str, Any]] = {
    "domain_hinge": {
        "description": "Large-scale rigid-body rotation, opening, or closure between two structural domains.",
        "anatomy_cues": [
            "PAE shows >= 2 domains with high off-diagonal inter-domain PAE (> 8 A)",
            "ANM modes 1-2 have high collectivity (>= 0.40) and opposite-sign rigid blocks",
            "Ligand often resides at an inter-domain cleft or interface",
        ],
        "design_considerations": [
            "Ensure the CV couples to the full moving rigid-body domain(s) rather than only a tiny local shell",
            "On >250 aa proteins, use fk_ll_weight=0.0 and consider gamma_mode='always_nonzero'",
            "Consider designing a directional `custom_cv` that specifically drives the inter-domain opening/closing coordinate instead of isotropic RMSD",
        ],
        "pitfalls": [
            "Isotropic RMSD may split across competing directions or fail to target the specific inter-domain cleft",
            "Keeping fk_ll_weight=1.0 on large proteins causes SMC to revert particles to the reference state",
        ],
    },
    "cavity_breathing": {
        "description": "Pocket/cavity expansion, contraction, or gating via concerted displacement of surrounding secondary structure and loops.",
        "anatomy_cues": [
            "Pocket ray_cast burial_fraction indicates a deeply buried or partially occluded site",
            "ANM collectivity in 0.22-0.45 spanning the 0-10 A shell around the site",
        ],
        "design_considerations": [
            "Focus steering energy directly on the pocket microenvironment and coupled structural elements",
            "Prefer smooth, alignment-free or core-anchored differentiable `custom_cv` formulations in hybrid mode",
            "Preserve protein-ligand stereochemistry and avoid steric clashes using native physical potentials",
        ],
        "pitfalls": [
            "Global RMSD alone often wastes conformational displacement on distant surface loops rather than remodeling the pocket",
        ],
    },
    "local_loop": {
        "description": "Localized gating loop or lid rearrangement (5-25 residues) controlling site accessibility.",
        "anatomy_cues": [
            "Low-pLDDT flexible loop adjacent to the 0-10 A pocket shell",
            "ANM low collectivity (< 0.25) with sharp displacement peak on a single loop",
        ],
        "design_considerations": [
            "Anchor on the rigid secondary-structure core and focus force on the mobile loop/lid",
            "Leave late unguided steps (tstop=5-15) to preserve clean backbone dihedrals",
        ],
        "pitfalls": [
            "All-atom global RMSD gets diluted by the rigid scaffold",
        ],
    },
    "transporter_gate": {
        "description": "Alternating-access inward/outward gating across coupled helical bundles.",
        "anatomy_cues": [
            "High helical content (DSSP H > 50%) with anti-correlated ANM motion between opposing bundles",
        ],
        "design_considerations": [
            "Design a `custom_cv` capturing coordinated opening on one face and closing on the opposite face",
        ],
        "pitfalls": [
            "Unconstrained pushing can distort helix geometry; pair with hybrid native physical potentials",
        ],
    },
    "fold_switching": {
        "description": "Secondary-structure remodeling in a metamorphic segment.",
        "anatomy_cues": [
            "Moderate-to-low pLDDT in a switchable segment coupled to a stable core",
        ],
        "design_considerations": [
            "Use gentle alpha and moderate tstop so Boltz-2 can rebuild valid hydrogen-bonded secondary structure",
        ],
        "pitfalls": [
            "Over-aggressive late-step steering produces broken backbone geometry",
        ],
    },
}

GOOGLE_SCIENTIFIC_PLUGINS_INDEX: list[dict[str, Any]] = [
    {
        "plugin": "structural-biology",
        "wsl_path": "/mnt/c/Users/16770/.gemini/config/plugins/structural-biology/skills",
        "skills": [
            "pymol",
            "biomolecular_structure_viewer",
            "pdb_database",
            "alphafold_database_fetch_and_analyze",
            "interpro_database",
            "uniprot_database",
            "foldseek_structural_search",
            "protein_sequence_msa",
        ],
    },
    {
        "plugin": "chemistry",
        "wsl_path": "/mnt/c/Users/16770/.gemini/config/plugins/chemistry/skills",
        "skills": [
            "cheminformatics_cofolding",
            "cheminformatics_core",
            "cheminformatics_physics",
            "rdkit_general",
            "pubchem_database",
            "chembl_database",
        ],
    },
    {
        "plugin": "scientific-literature",
        "wsl_path": "/mnt/c/Users/16770/.gemini/config/plugins/scientific-literature/skills",
        "skills": [
            "paper_finder",
            "paper_processing",
            "literature_search_arxiv",
            "literature_search_biorxiv",
            "literature_search_europepmc",
            "literature_search_openalex",
            "pubmed_database",
        ],
    },
    {
        "plugin": "science-overview",
        "wsl_path": "/mnt/c/Users/16770/.gemini/config/plugins/science-overview/skills",
        "skills": ["science_overview"],
    },
    {
        "plugin": "genomics",
        "wsl_path": "/mnt/c/Users/16770/.gemini/config/plugins/genomics/skills",
        "skills": ["quickgo_database", "ensembl_database", "clinvar_database"],
    },
]


def render_domain_knowledge_markdown(motion_class: str | None = None) -> str:
    """Render concise physics rules + relevant conformational motion considerations."""
    lines = ["## Boltz-2 Guided Sampling Physics & Principles", ""]
    for key, text in BOLTZ2_PHYSICS_GUIDE.items():
        lines.append(f"- **{key}**: {text}")

    if motion_class and motion_class in CONFORMATIONAL_MOTION_PRINCIPLES:
        mp = CONFORMATIONAL_MOTION_PRINCIPLES[motion_class]
        lines.append("")
        lines.append(f"### Biophysical Considerations for `{motion_class}`")
        lines.append(f"- {mp['description']}")
        lines.append("- **Design Considerations**: " + "; ".join(mp["design_considerations"]))
        lines.append("- **Pitfalls**: " + "; ".join(mp["pitfalls"]))

    return "\n".join(lines)
