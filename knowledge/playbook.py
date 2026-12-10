"""Diagnostic-to-Action Playbook: structured symptom -> attribution -> adjustment rule cards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from perception.report import EnsembleDiagnosticReport, StaticAnatomyReport

RulePredicate = Callable[
    [Optional[StaticAnatomyReport], Optional[EnsembleDiagnosticReport]],
    bool,
]


@dataclass
class PlaybookRule:
    """One structured 'Symptom -> Attribution -> Action' decision card."""

    rule_id: str
    symptom: str
    attribution: str
    recommended_action: str
    priority: int = 1  # lower = higher priority
    predicate: Optional[RulePredicate] = None

    def matches(
        self,
        anatomy: Optional[StaticAnatomyReport],
        ensemble: Optional[EnsembleDiagnosticReport],
    ) -> bool:
        if self.predicate is None:
            return False
        return bool(self.predicate(anatomy, ensemble))

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "priority": self.priority,
            "symptom": self.symptom,
            "attribution": self.attribution,
            "recommended_action": self.recommended_action,
        }


def _build_default_rules() -> list[PlaybookRule]:
    """Build first-principles diagnostic rules without prescribing pre-baked specialized CVs."""

    def _r_off_pocket_rmsf(anat: Optional[StaticAnatomyReport], ens: Optional[EnsembleDiagnosticReport]) -> bool:
        return ens is not None and "off_pocket_rmsf_dilution" in ens.diagnostic_flags

    def _r_domain_hinge_missed(anat: Optional[StaticAnatomyReport], ens: Optional[EnsembleDiagnosticReport]) -> bool:
        if anat is None:
            return False
        is_hinge = (
            anat.anm.get("dominant_motion_class") == "domain_hinge"
            or len(anat.pae_blocks) > 0
            or anat.ligand_domain_location in ("inter_domain_interface", "inter_lobe_cleft")
            or bool(anat.geometric_lobes.get("is_bilobal", False))
        )
        if not is_hinge:
            return False
        if ens is None:
            return True  # initial round cue
        return ens.rmsf_global_mean < 1.2 or "under_achieved_beta" in ens.diagnostic_flags

    def _r_physical_collapse(anat: Optional[StaticAnatomyReport], ens: Optional[EnsembleDiagnosticReport]) -> bool:
        if ens is None:
            return False
        return any(
            f in ens.diagnostic_flags
            for f in ("low_physical_pass_rate", "high_clash_rate", "plddt_collapse")
        )

    def _r_under_achieved_large_protein(
        anat: Optional[StaticAnatomyReport], ens: Optional[EnsembleDiagnosticReport]
    ) -> bool:
        if ens is None:
            return False
        if "under_achieved_beta" not in ens.diagnostic_flags:
            return False
        return anat is None or anat.num_protein_residues >= 250

    def _r_smc_degeneracy(anat: Optional[StaticAnatomyReport], ens: Optional[EnsembleDiagnosticReport]) -> bool:
        return ens is not None and "smc_particle_degeneracy" in ens.diagnostic_flags

    def _r_non_monotonic_pca(anat: Optional[StaticAnatomyReport], ens: Optional[EnsembleDiagnosticReport]) -> bool:
        return ens is not None and "non_monotonic_pca_progression" in ens.diagnostic_flags

    def _r_buried_pocket_init(anat: Optional[StaticAnatomyReport], ens: Optional[EnsembleDiagnosticReport]) -> bool:
        if anat is None or ens is not None:
            return False
        return (
            anat.pocket.get("has_pocket_center", False)
            and anat.pocket.get("pocket_state_hint") == "closed_buried"
        )

    def _r_relay_ready(anat: Optional[StaticAnatomyReport], ens: Optional[EnsembleDiagnosticReport]) -> bool:
        if ens is None:
            return False
        pc1_mono = ens.pca_summary.get("pc1_beta_spearman")
        return (
            ens.physical_health.get("pass_rate", 0.0) >= 0.80
            and pc1_mono is not None
            and pc1_mono >= 0.85
            and ens.rmsf_global_mean >= 1.5
        )

    return [
        PlaybookRule(
            rule_id="PB01_OFF_POCKET_DILUTION",
            priority=1,
            symptom="Target beta achieved, but RMSF hotspots concentrate outside the pocket (off_pocket_rmsf_dilution).",
            attribution="Isotropic global pushing or alignment coupling dissipated displacement into distant flexible loops.",
            recommended_action=(
                "Design a protein-specific `custom_cv` acting directly on the pocket microenvironment "
                "and coupled structural elements, or decouple `align_residues` (rigid core) from `subset_residues`."
            ),
            predicate=_r_off_pocket_rmsf,
        ),
        PlaybookRule(
            rule_id="PB02_DOMAIN_HINGE_MASK",
            priority=1,
            symptom="Multi-domain PAE blocks or high-collectivity ANM hinge detected, with ligand at interface or stagnant global motion.",
            attribution="Large-scale inter-domain motion requires coupling to the full moving domain(s).",
            recommended_action=(
                "Use a directional inter-domain `custom_cv` tailored to the detected PAE/ANM domains, "
                "or structured-only RMSD with gamma_mode='always_nonzero', fk_ll_weight=0.0, and adequate alpha."
            ),
            predicate=_r_domain_hinge_missed,
        ),
        PlaybookRule(
            rule_id="PB03_PHYSICAL_COLLAPSE",
            priority=1,
            symptom="Filter pass rate dropped (<70%), high clash rate, or local sliding-window pLDDT collapse.",
            attribution="Excessive guidance strength alpha, unnormalized custom_cv gradient, or overly aggressive steering during final low-noise steps.",
            recommended_action=(
                "Use mode='hybrid' (enabling native VDW/chiral/planar potentials), reduce alpha by 25-40%, "
                "tighten grad_clip_norm to 3.0-5.0, and raise tstop (e.g., tstop=5..15) to leave unguided refinement steps."
            ),
            predicate=_r_physical_collapse,
        ),
        PlaybookRule(
            rule_id="PB04_UNDER_ACHIEVED_LARGE_PROTEIN",
            priority=2,
            symptom="Actual CV values fall well short of target beta (achievement_ratio < 0.65) on a >=250 aa or stiff high-pLDDT protein.",
            attribution="Per-atom gradient dilution, boltz2_default zeroing gamma in late steps, or an overly tight grad_clip_norm (<3.0) choking strong alpha.",
            recommended_action=(
                "Increase alpha (or rescale custom_cv), set gamma_mode='always_nonzero' with lower tstop, "
                "do NOT choke grad_clip_norm below 3.0 (keep 8.0-15.0 or None when pass_rate is already >=0.90), "
                "verify fk_ll_weight=0.0, and optionally switch native_knobs.method to 'solution nmr' or 'md' to soften rigid X-ray priors."
            ),
            predicate=_r_under_achieved_large_protein,
        ),
        PlaybookRule(
            rule_id="PB05_SMC_DEGENERACY",
            priority=2,
            symptom="SMC effective sample size collapsed (min_ess < 1.25), risking single-branch clonal collapse.",
            attribution="Over-steep fk_lambda, active high-dimensional ll_diff, or low-noise resampling instability.",
            recommended_action=(
                "Set fk_ll_weight=0.0, keep min_noise_var_for_fk>=0.1, moderate fk_lambda to 1.0-2.0, "
                "or increase num_particles."
            ),
            predicate=_r_smc_degeneracy,
        ),
        PlaybookRule(
            rule_id="PB06_NON_MONOTONIC_PCA",
            priority=3,
            symptom="Per-beta PC1 means are non-monotonic (Spearman < 0.5), indicating multi-modal branching or reversal.",
            attribution="Isotropic CV pushing split into competing opposite directions across targets.",
            recommended_action=(
                "Replace isotropic RMSD with a directional, target-specific `custom_cv` aligned with the "
                "protein's physical conformational coordinate, or use relay sampling from a promising intermediate."
            ),
            predicate=_r_non_monotonic_pca,
        ),
        PlaybookRule(
            rule_id="PB07_BURIED_POCKET_INIT",
            priority=2,
            symptom="Initial default prediction shows a buried/closed pocket (burial_fraction >= 0.75).",
            attribution="Default Boltz-2 prediction may sit in either a closed state or a ligand-stabilized intermediate whose alternate state differs along the pocket/cleft coordinate.",
            recommended_action=(
                "Design a tailored differentiable `custom_cv` in mode='hybrid' along the pocket/cleft "
                "degrees of freedom revealed by the anatomy report, and sweep BOTH negative (closing/compacting) "
                "and positive (opening/expanding) beta targets to discover which direction leads to a low-energy alternative basin."
            ),
            predicate=_r_buried_pocket_init,
        ),
        PlaybookRule(
            rule_id="PB08_RELAY_OPPORTUNITY",
            priority=4,
            symptom="Current round achieved high physical pass rate (>=80%) and monotonic PC1 progression (>=0.85).",
            attribution="Sampling successfully traversed a clean low-energy conformational pathway.",
            recommended_action=(
                "Consider relay sampling by setting `relay_ref_cif` to one of the exact CIF paths listed under "
                "'Relay Candidate Structures' in Working Memory (extreme open/closed beta) to push further along the pathway, "
                "or refine the CV / stop if conformational space is well covered."
            ),
            predicate=_r_relay_ready,
        ),
    ]


class DiagnosticPlaybook:
    """Rule engine matching static anatomy & ensemble diagnostics to actionable adjustments."""

    def __init__(self, rules: Optional[list[PlaybookRule]] = None) -> None:
        self.rules = list(rules) if rules is not None else _build_default_rules()

    def match(
        self,
        anatomy: Optional[StaticAnatomyReport] = None,
        ensemble: Optional[EnsembleDiagnosticReport] = None,
    ) -> list[PlaybookRule]:
        """Return all matching rules sorted by priority (highest priority first)."""
        matched = [r for r in self.rules if r.matches(anatomy, ensemble)]
        matched.sort(key=lambda r: r.priority)
        return matched

    def render_markdown(
        self,
        matched_rules: Optional[list[PlaybookRule]] = None,
    ) -> str:
        rules = matched_rules if matched_rules is not None else self.rules
        if not rules:
            return "## Matched Playbook Rules\n\n- No specific warning rules triggered."
        lines = ["## Matched Playbook Rules (Symptom → Attribution → Action)", ""]
        for r in rules:
            lines.append(f"- **`{r.rule_id}`** (P{r.priority})")
            lines.append(f"  - Symptom: {r.symptom}")
            lines.append(f"  - Attribution: {r.attribution}")
            lines.append(f"  - Action: {r.recommended_action}")
        return "\n".join(lines)
