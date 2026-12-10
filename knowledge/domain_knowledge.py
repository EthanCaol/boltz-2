"""Static domain knowledge: Boltz-2 diffusion steering physics, CV design principles, and plugin index."""

from __future__ import annotations

from typing import Any

BOLTZ2_PHYSICS_GUIDE: dict[str, str] = {
    "tds_mechanism": (
        "Twisted Diffusion Sampling (TDS) backpropagates the CV potential gradient "
        "d(-E(x0_hat))/d(x_t) through Boltz-2's denoiser Jacobian. Early high-noise steps "
        "determine global topology and inter-domain hinge geometry; late low-noise steps "
        "refine local bond lengths, chirality, and side-chain packing."
    ),
    "alpha_scaling_by_size": (
        "Global RMSD averages squared displacements over all N_masked atoms, so per-atom "
        "gradient magnitude scales as O(1 / N_masked). Short proteins (~120 aa) typically "
        "respond cleanly at alpha=15-25; large proteins (~400-500 aa) require alpha=40-80 "
        "with gamma_mode='always_nonzero' so guidance remains active across low-noise steps."
    ),
    "fk_weight_scaling": (
        "For global all-atom CVs on large proteins (>250 aa), the Radon-Nikodym proposal "
        "correction ll_diff sums over 3*M dimensions and can drown the O(1) scalar CV energy "
        "difference log_G, causing SMC to kill particles that moved away from the reference. "
        "Use fk_ll_weight=0.0 and min_noise_var_for_fk>=0.1 with fk_lambda=1.5-3.0 for clean "
        "potential-driven SMC selection."
    ),
    "physical_collapse_prevention": (
        "Excessive alpha, overly loose grad_clip_norm, or forcing strong guidance at the very "
        "final low-noise steps causes steric clashes, peptide breaks, or sliding-window pLDDT "
        "collapse. Mitigate via hybrid mode (adding Boltz-2 native VDW/chiral/planar potentials), "
        "raising tstop (leaving 5-20 unguided refinement steps), lowering alpha, or tightening "
        "grad_clip_norm."
    ),
    "alignment_decoupling": (
        "When pushing a local pocket or mobile loop, aligning Kabsch RMSD on the same mobile "
        "residues leaks rigid-body motion into the score. Decouple align_residues (rigid core "
        "secondary structure) from subset_residues (mobile pocket/domain), or use alignment-free "
        "internal CVs (LiningSoftContactCV, DomainDistanceCV, PocketVolumeProxyCV)."
    ),
}

CONFORMATIONAL_MOTION_PRINCIPLES: dict[str, dict[str, Any]] = {
    "domain_hinge": {
        "description": "Large-scale rigid-body rotation or closure between two structural domains (e.g., pyruvate kinase Q27686).",
        "anatomy_cues": [
            "PAE shows >= 2 domains with high off-diagonal inter-domain PAE (> 8 A)",
            "ANM modes 1-2 have high collectivity (>= 0.40) and opposite-sign rigid blocks",
            "Ligand often resides at an inter-domain interface",
        ],
        "recommended_cvs": [
            "RMSDCollectiveVariable(structured_only=True) with gamma_mode='always_nonzero', alpha=40-60",
            "DomainDistanceCV between the two PAE/ANM-identified domains",
            "Core-shell RMSD aligning on the larger domain and measuring the mobile domain",
        ],
        "pitfalls": [
            "5 A local pocket contact CVs miss the moving rigid body and stall global motion",
            "Keeping fk_ll_weight=1.0 on >350 aa proteins causes SMC to revert particles to apo",
        ],
    },
    "cavity_breathing": {
        "description": "Cryptic pocket expansion or partial opening via concerted helix/loop displacement around a buried site.",
        "anatomy_cues": [
            "Pocket ray_cast burial_fraction >= 0.70 with critical CB-CB pairs in 6-9 A",
            "ANM collectivity in 0.22-0.45 covering shell 0-10 A around the pocket",
        ],
        "recommended_cvs": [
            "PocketVolumeProxyCV(metric='rg') with harmonic target ref_rg + 1.0..2.5 A or linear_push",
            "LiningSoftContactCV on critical 6-9 A CB-CB pairs pushed downward",
            "Composite of PocketVolumeProxyCV + native physical potentials (hybrid mode)",
        ],
        "pitfalls": [
            "Global RMSD alone can dissipate motion into distant flexible loops instead of opening the pocket",
        ],
    },
    "local_loop": {
        "description": "Localized gating loop or lid rearrangement (5-25 residues) controlling pocket access.",
        "anatomy_cues": [
            "Low-pLDDT flexible loop adjacent to the 0-10 A pocket shell",
            "ANM low collectivity (< 0.25) with sharp displacement peak on a single loop",
        ],
        "recommended_cvs": [
            "Core-shell RMSDCollectiveVariable(align_residues=core_ss, subset_residues=loop_res)",
            "LiningSoftContactCV between loop lid residues and opposing pocket wall",
        ],
        "pitfalls": [
            "All-atom global RMSD gets diluted by the rigid scaffold; restrict subset_residues to the gating loop",
        ],
    },
    "transporter_gate": {
        "description": "Alternating-access inward/outward gating in transmembrane helices.",
        "anatomy_cues": [
            "High helical content (DSSP H > 50%), two opposing helical bundles with anti-correlated ANM motion",
        ],
        "recommended_cvs": [
            "Dual-gate DomainDistanceCV or custom_cv measuring opposing periplasmic vs cytoplasmic bundle opening",
        ],
        "pitfalls": [
            "Unconstrained pushing can distort transmembrane helix geometry; pair with structured_only or distance restraints",
        ],
    },
    "fold_switching": {
        "description": "Secondary-structure remodeling (e.g., alpha-helix to beta-hairpin switch in metamorphic regions).",
        "anatomy_cues": [
            "High local flexibility / moderate pLDDT in a switchable C-terminal or N-terminal segment",
        ],
        "recommended_cvs": [
            "Local subset RMSD or custom_cv targeting inter-strand/inter-helix contact rewiring",
        ],
        "pitfalls": [
            "Requires gentle alpha and moderate tstop to let Boltz-2 rebuild clean hydrogen-bonded secondary structure",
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
    """Render concise physics rules + relevant conformational motion principles."""
    lines = ["## Boltz-2 Guided Sampling Physics & Principles", ""]
    for key, text in BOLTZ2_PHYSICS_GUIDE.items():
        lines.append(f"- **{key}**: {text}")

    if motion_class and motion_class in CONFORMATIONAL_MOTION_PRINCIPLES:
        mp = CONFORMATIONAL_MOTION_PRINCIPLES[motion_class]
        lines.append("")
        lines.append(f"### Recommended Strategy for `{motion_class}`")
        lines.append(f"- {mp['description']}")
        lines.append("- **Recommended CVs**: " + "; ".join(mp["recommended_cvs"]))
        lines.append("- **Pitfalls**: " + "; ".join(mp["pitfalls"]))

    return "\n".join(lines)
