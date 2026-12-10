"""ConforMix-style guided diffusion sampling engine for Boltz-2.

This package implements Twisted Diffusion Sampling (TDS) and Feynman-Kac
Sequential Monte Carlo (SMC) on top of Boltz-2 with minimal intrusion into
upstream ``src/boltz/``.
"""

from engine.alignment import differentiable_rigid_align
from engine.config import (
    CVSpec,
    PotentialFormSpec,
    SamplingResult,
    ScheduleSpec,
    SteeringConfig,
)
from engine.context import ProteinContext, build_protein_context, compute_dssp_ss_mask
from engine.cv import (
    CollectiveVariable,
    CompositePotential,
    CustomCVFn,
    CustomCVWrapper,
    DomainDistanceCV,
    LiningSoftContactCV,
    PocketVolumeProxyCV,
    RMSDCollectiveVariable,
    build_potential_from_specs,
)
from engine.filtering import FilterConfig, evaluate_physical_filters
from engine.runner import Boltz2GuidedRunner, TrunkCache, score_affinity
from engine.sampler import GuidedAtomDiffusionSampler
from engine.schedules import (
    ConstantSchedule,
    CosineLogSchedule,
    LinearSchedule,
    PiecewiseSchedule,
    Schedule,
    build_schedule,
)
from engine.smc import (
    FeynmanKacResampler,
    compute_ess,
    compute_log_weights_normalized,
    resample_indices,
)

__all__ = [
    "Boltz2GuidedRunner",
    "CVSpec",
    "CollectiveVariable",
    "CompositePotential",
    "ConstantSchedule",
    "CosineLogSchedule",
    "CustomCVFn",
    "CustomCVWrapper",
    "DomainDistanceCV",
    "FeynmanKacResampler",
    "FilterConfig",
    "GuidedAtomDiffusionSampler",
    "LinearSchedule",
    "LiningSoftContactCV",
    "PiecewiseSchedule",
    "PocketVolumeProxyCV",
    "PotentialFormSpec",
    "ProteinContext",
    "RMSDCollectiveVariable",
    "SamplingResult",
    "Schedule",
    "ScheduleSpec",
    "SteeringConfig",
    "TrunkCache",
    "build_potential_from_specs",
    "build_protein_context",
    "build_schedule",
    "compute_dssp_ss_mask",
    "compute_ess",
    "compute_log_weights_normalized",
    "differentiable_rigid_align",
    "evaluate_physical_filters",
    "resample_indices",
    "score_affinity",
]
