"""Perception module ([Input]): static/dynamic anatomy & zero-leakage ensemble diagnostics."""

from perception.anatomy import (
    analyze_static_anatomy,
    detect_domains_from_pae_or_coords,
)
from perception.anm import (
    ANMAnalysisResult,
    ANMModeSummary,
    build_anm_hessian,
    compute_anm_modes,
)
from perception.ensemble import diagnose_ensemble
from perception.pocket import (
    PocketProfile,
    analyze_pocket_environment,
    compute_shrake_rupley_sasa,
    ray_cast_pocket,
)
from perception.report import EnsembleDiagnosticReport, StaticAnatomyReport

__all__ = [
    "ANMAnalysisResult",
    "ANMModeSummary",
    "EnsembleDiagnosticReport",
    "PocketProfile",
    "StaticAnatomyReport",
    "analyze_pocket_environment",
    "analyze_static_anatomy",
    "build_anm_hessian",
    "compute_anm_modes",
    "compute_shrake_rupley_sasa",
    "detect_domains_from_pae_or_coords",
    "diagnose_ensemble",
    "ray_cast_pocket",
]
