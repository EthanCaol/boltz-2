"""CaseBase: cross-protein historical memory with structural-feature similarity retrieval."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from actions.schema import SamplingAction
from perception.report import EnsembleDiagnosticReport, StaticAnatomyReport


@dataclass
class CaseFingerprint:
    """Normalized inference-time structural descriptors for cross-protein retrieval."""

    num_residues: int
    has_ligand: bool
    structured_fraction: float
    num_domains: int
    ligand_at_interface: bool
    pocket_burial_fraction: float
    anm_top_collectivity: float
    dominant_motion_class: str

    def to_vector(self) -> np.ndarray:
        """Convert fingerprint into a normalized numeric vector for cosine similarity."""
        motion_oh = [
            1.0 if self.dominant_motion_class == "domain_hinge" else 0.0,
            1.0 if self.dominant_motion_class == "cavity_breathing" else 0.0,
            1.0 if self.dominant_motion_class == "local_loop" else 0.0,
        ]
        return np.array(
            [
                min(self.num_residues / 500.0, 2.0),
                1.0 if self.has_ligand else 0.0,
                float(self.structured_fraction),
                min(self.num_domains / 3.0, 2.0),
                1.0 if self.ligand_at_interface else 0.0,
                float(self.pocket_burial_fraction),
                float(self.anm_top_collectivity),
                *motion_oh,
            ],
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CaseFingerprint:
        return cls(**data)

    @classmethod
    def from_anatomy(cls, anatomy: StaticAnatomyReport) -> CaseFingerprint:
        modes = anatomy.anm.get("modes", [])
        top_coll = float(np.mean([m["collectivity"] for m in modes[:2]])) if modes else 0.2
        burial = (
            float(anatomy.pocket.get("ray_cast", {}).get("burial_fraction", 0.5))
            if anatomy.pocket.get("has_pocket_center")
            else 0.0
        )
        return cls(
            num_residues=anatomy.num_protein_residues,
            has_ligand=anatomy.num_ligand_atoms > 0,
            structured_fraction=float(anatomy.ss_summary.get("structured_fraction", 0.5)),
            num_domains=max(len(anatomy.domains), 1),
            ligand_at_interface=(anatomy.ligand_domain_location == "inter_domain_interface"),
            pocket_burial_fraction=burial,
            anm_top_collectivity=top_coll,
            dominant_motion_class=str(anatomy.anm.get("dominant_motion_class", "local_loop")),
        )


@dataclass
class CaseEntry:
    """One stored historical tuning case."""

    case_id: str
    protein_name: str
    fingerprint: CaseFingerprint
    effective_strategy: dict[str, Any]
    outcome_summary: str
    key_lessons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "protein_name": self.protein_name,
            "fingerprint": self.fingerprint.to_dict(),
            "effective_strategy": self.effective_strategy,
            "outcome_summary": self.outcome_summary,
            "key_lessons": list(self.key_lessons),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CaseEntry:
        return cls(
            case_id=data["case_id"],
            protein_name=data["protein_name"],
            fingerprint=CaseFingerprint.from_dict(data["fingerprint"]),
            effective_strategy=data["effective_strategy"],
            outcome_summary=data["outcome_summary"],
            key_lessons=list(data.get("key_lessons", [])),
        )


def _default_seed_cases() -> list[CaseEntry]:
    """Curated seed cases grounded in verified Boltz-2 and ConforMix benchmarks."""
    return [
        CaseEntry(
            case_id="Q27686_pyruvate_kinase_hinge",
            protein_name="Pyruvate kinase (Q27686, 499 aa)",
            fingerprint=CaseFingerprint(
                num_residues=499,
                has_ligand=False,
                structured_fraction=0.59,
                num_domains=3,
                ligand_at_interface=True,
                pocket_burial_fraction=0.65,
                anm_top_collectivity=0.52,
                dominant_motion_class="domain_hinge",
            ),
            effective_strategy={
                "mode": "tds_backprop",
                "cv": "RMSDCollectiveVariable(structured_only=True)",
                "alpha": 50.0,
                "gamma_mode": "always_nonzero",
                "tstart": 40,
                "tstop": 0,
                "fk_lambda": 2.0,
                "fk_ll_weight": 0.0,
                "beta_values": [0.0, 1.0, 1.5, 2.0, 3.0, 4.0, 4.5, 6.0],
            },
            outcome_summary=(
                "Traversed slope -1 apo->holo pathway from default ref (0.71 A to apo) to holo basin "
                "(1.00 A to holo at beta=3.0-4.0); PC1 explained 83.5% variance with 80-100% geometric pass rate."
            ),
            key_lessons=[
                "Large ~500 aa hinge proteins need alpha=50 and always_nonzero gamma to overcome 1/N_atoms gradient dilution.",
                "Setting fk_ll_weight=0.0 prevents 3,808-atom ll_diff from killing particles moving toward target beta.",
            ],
        ),
        CaseEntry(
            case_id="local_gating_loop_coreshell",
            protein_name="Single-domain enzyme with flexible gating lid (~200 aa)",
            fingerprint=CaseFingerprint(
                num_residues=200,
                has_ligand=True,
                structured_fraction=0.60,
                num_domains=1,
                ligand_at_interface=False,
                pocket_burial_fraction=0.70,
                anm_top_collectivity=0.18,
                dominant_motion_class="local_loop",
            ),
            effective_strategy={
                "mode": "hybrid",
                "cv": "RMSDCollectiveVariable(align_residues=core_ss, subset_residues=gating_loop)",
                "alpha": 15.0,
                "gamma_mode": "boltz2_default",
                "tstop": 10,
                "fk_ll_weight": 0.0,
                "beta_values": [1.5, 3.0, 4.5],
            },
            outcome_summary=(
                "Core-shell decoupled RMSD concentrated displacement on the gating loop while keeping "
                "the rigid domain core invariant (<0.5 A core RMSD)."
            ),
            key_lessons=[
                "Decoupling align_residues from subset_residues prevents small-loop motion from being absorbed by rigid alignment.",
                "Leaving tstop=10 unguided refinement steps preserves local backbone geometry and high pLDDT.",
            ],
        ),
    ]


class CaseBase:
    """Persistent cross-protein case library supporting cosine similarity recall."""

    def __init__(self, cases: Optional[list[CaseEntry]] = None, include_seeds: bool = True) -> None:
        self.cases: list[CaseEntry] = []
        if include_seeds:
            self.cases.extend(_default_seed_cases())
        if cases is not None:
            self.cases.extend(cases)

    def add_case(self, entry: CaseEntry) -> None:
        # Replace if case_id already exists
        self.cases = [c for c in self.cases if c.case_id != entry.case_id]
        self.cases.append(entry)

    def retrieve(
        self,
        anatomy: StaticAnatomyReport,
        top_k: int = 3,
        exclude_target_id: Optional[str] = None,
    ) -> list[tuple[CaseEntry, float]]:
        """Retrieve the top-K most structurally similar historical cases by cosine similarity."""
        query_fp = CaseFingerprint.from_anatomy(anatomy)
        q_vec = query_fp.to_vector()
        q_norm = float(np.linalg.norm(q_vec)) + 1e-12

        scored: list[tuple[CaseEntry, float]] = []
        excl_base = exclude_target_id.split("_")[0] if exclude_target_id else None
        for entry in self.cases:
            if exclude_target_id and (
                exclude_target_id in entry.case_id
                or (excl_base and len(excl_base) >= 4 and excl_base in entry.case_id)
            ):
                continue
            c_vec = entry.fingerprint.to_vector()
            sim = float(np.dot(q_vec, c_vec) / (q_norm * (float(np.linalg.norm(c_vec)) + 1e-12)))
            scored.append((entry, round(sim, 4)))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def render_markdown(self, recalled: list[tuple[CaseEntry, float]]) -> str:
        if not recalled:
            return "## Recalled Historical Cases\n\n- None available."
        lines = ["## Recalled Historical Cases (by Structural Similarity)", ""]
        for entry, sim in recalled:
            lines.append(f"- **`{entry.case_id}`** ({entry.protein_name}, similarity={sim:.2f})")
            lines.append(f"  - Strategy: `{json.dumps(entry.effective_strategy, ensure_ascii=False)}`")
            lines.append(f"  - Outcome: {entry.outcome_summary}")
            if entry.key_lessons:
                lines.append("  - Lessons: " + " | ".join(entry.key_lessons))
        return "\n".join(lines)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps([c.to_dict() for c in self.cases], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> CaseBase:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = [CaseEntry.from_dict(item) for item in data]
        return cls(cases=entries, include_seeds=False)

    @classmethod
    def load_or_create(cls, path: str | Path, include_seeds: bool = True) -> CaseBase:
        """Load an existing CaseBase JSON or initialize with curated seeds (merging without duplicates)."""
        p = Path(path)
        cb = cls(include_seeds=include_seeds)
        if p.exists():
            try:
                loaded = cls.load(p)
                for entry in loaded.cases:
                    cb.add_case(entry)
            except Exception:
                pass
        return cb


def distill_case_from_round(
    anatomy: StaticAnatomyReport,
    action: SamplingAction,
    ensemble: EnsembleDiagnosticReport,
    min_pass_rate: float = 0.85,
    min_rmsf_global: float = 0.25,
    min_pc1_spearman: float = 0.75,
) -> Optional[CaseEntry]:
    """Promote a high-quality, zero-leakage completed sampling round into a reusable ``CaseEntry``.

    Uses strictly inference-time diagnostics (no experimental Apo/Holo ground truth).
    """
    if action.stop:
        return None
    pass_rate = float(ensemble.physical_health.get("pass_rate") or 0.0)
    if pass_rate < min_pass_rate:
        return None
    if float(ensemble.rmsf_global_mean) < min_rmsf_global:
        return None
    pc1_rho = ensemble.pca_summary.get("pc1_beta_spearman")
    if pc1_rho is not None and float(pc1_rho) < min_pc1_spearman:
        return None
    fatal_flags = {
        "low_physical_pass_rate",
        "high_clash_rate",
        "plddt_collapse",
        "under_achieved_beta",
    }
    if any(f in fatal_flags for f in ensemble.diagnostic_flags):
        return None

    fp = CaseFingerprint.from_anatomy(anatomy)
    cv_kind = "custom_cv" if action.custom_cv is not None else "rmsd"
    cv_summary = (
        action.custom_cv.description[:180]
        if action.custom_cv is not None and action.custom_cv.description
        else (
            f"custom_cv({action.custom_cv.name})"
            if action.custom_cv is not None
            else ",".join(c.cv_type for c in action.cvs)
        )
    )
    strategy: dict[str, Any] = {
        "mode": action.steering.mode,
        "cv_kind": cv_kind,
        "cv_design_pattern": cv_summary,
        "alpha": action.steering.alpha,
        "gamma_mode": action.steering.gamma_mode,
        "tstart": action.steering.tstart,
        "tstop": action.steering.tstop,
        "fk_lambda": action.steering.fk_lambda,
        "fk_ll_weight": action.steering.fk_ll_weight,
        "fk_log_g_clip": action.steering.fk_log_g_clip,
        "native_method": action.native_knobs.method,
        "beta_values": action.beta_values,
    }
    pc1_var = (
        ensemble.pca_summary.get("explained_variance_pct", [None])[0]
        if ensemble.pca_summary.get("explained_variance_pct")
        else None
    )
    outcome = (
        f"pass_rate={pass_rate:.2f}, global_RMSF={ensemble.rmsf_global_mean:.2f} A"
        + (
            f", pocket_RMSF_share={ensemble.rmsf_pocket_fraction:.2f}"
            if ensemble.rmsf_pocket_fraction is not None
            else ""
        )
        + (f", PC1={pc1_var:.1f}%" if pc1_var is not None else "")
        + (f" (Spearman={pc1_rho:.2f})" if pc1_rho is not None else "")
        + "."
    )
    lessons: list[str] = []
    if action.rationale.hypothesis:
        lessons.append(action.rationale.hypothesis.strip()[:220])
    if action.steering.fk_log_g_clip is not None and "smc_particle_degeneracy" not in ensemble.diagnostic_flags:
        lessons.append(
            f"Tempered SMC (fk_log_g_clip={action.steering.fk_log_g_clip}, fk_ll_weight={action.steering.fk_ll_weight}) avoided particle collapse."
        )
    if anatomy.geometric_lobes.get("is_bilobal"):
        lessons.append(
            "Bilobal architecture responded cleanly to directional inter-lobe steering without a global H/E RMSD lock."
        )

    case_id = f"{anatomy.target_id}_{cv_kind}"
    return CaseEntry(
        case_id=case_id,
        protein_name=f"{anatomy.target_id} ({anatomy.num_protein_residues} aa, {fp.dominant_motion_class})",
        fingerprint=fp,
        effective_strategy=strategy,
        outcome_summary=outcome,
        key_lessons=lessons[:3],
    )
