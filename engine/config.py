"""Serializable configuration and result dataclasses for guided Boltz-2 sampling."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import yaml
from torch import Tensor


@dataclass
class ScheduleSpec:
    """Specification for a time-dependent parameter schedule over steering_t in (0, 1]."""

    kind: Literal["constant", "linear", "cosine_log", "piecewise"] = "constant"
    value: float = 1.0
    start: float = 1.0
    end: float = 0.0
    min_value: float = 1e-4
    thresholds: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScheduleSpec:
        return cls(**data)


@dataclass
class PotentialFormSpec:
    """Energy functional mapping CV(x) -> scalar energy per particle."""

    kind: Literal["harmonic", "flat_bottom", "linear_push"] = "harmonic"
    beta: float = 0.0
    low: float = 0.0
    high: float = 0.0
    sign: float = 1.0
    scale: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PotentialFormSpec:
        return cls(**data)


@dataclass
class CVSpec:
    """Serializable specification for a Collective Variable and its potential."""

    name: str
    cv_type: Literal["rmsd"] = "rmsd"
    params: dict[str, Any] = field(default_factory=dict)
    potential: PotentialFormSpec = field(default_factory=PotentialFormSpec)
    weight: float = 1.0
    weight_schedule: Optional[ScheduleSpec] = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CVSpec:
        d = dict(data)
        if "potential" in d and isinstance(d["potential"], dict):
            d["potential"] = PotentialFormSpec.from_dict(d["potential"])
        if "weight_schedule" in d and isinstance(d["weight_schedule"], dict):
            d["weight_schedule"] = ScheduleSpec.from_dict(d["weight_schedule"])
        return cls(**d)


@dataclass
class SteeringConfig:
    """Unified configuration for ConforMix-style guided Boltz-2 sampling."""

    mode: Literal["tds_backprop", "direct_x0", "hybrid"] = "hybrid"
    num_sampling_steps: int = 200
    num_particles: int = 5
    step_scale: float = 1.0
    gamma_mode: Literal["boltz2_default", "always_nonzero"] = "boltz2_default"
    alpha: float = 15.0
    alpha_schedule: Literal["constant", "cosine_log", "linear"] = "constant"
    tstart: int = 200
    tstop: int = 20
    grad_clip_norm: Optional[float] = 10.0
    max_step_drift_rms: Optional[float] = 25.0
    # FK / SMC parameters
    use_fk_resampling: bool = True
    fk_lambda: float = 1.0
    fk_ll_weight: float = 0.0
    fk_log_g_clip: Optional[float] = 2.5
    min_noise_var_for_fk: float = 0.1
    ess_threshold: float = 1.0 / 3.0
    resample_strategy: Literal["systematic", "stratified", "multinomial"] = "systematic"
    # Direct-x0 / Hybrid physical potential parameters
    use_native_physical_potentials: bool = True
    use_native_contact_potentials: bool = False
    num_gd_steps: int = 10
    direct_x0_step_size: float = 0.05
    direct_x0_gd_steps: int = 5
    # 16 GB VRAM controls
    micro_batch_size: int = 1
    inference_checkpointing: bool = True
    offload_trunk_to_cpu: bool = True
    # Recording & reproducibility
    record_traces: bool = True
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.mode not in ("tds_backprop", "direct_x0", "hybrid"):
            msg = f"Unsupported steering mode: {self.mode}"
            raise ValueError(msg)
        if self.num_sampling_steps < 2:
            msg = f"num_sampling_steps must be >= 2, got {self.num_sampling_steps}"
            raise ValueError(msg)
        if self.num_particles < 1:
            msg = f"num_particles must be >= 1, got {self.num_particles}"
            raise ValueError(msg)
        if self.micro_batch_size < 1:
            msg = f"micro_batch_size must be >= 1, got {self.micro_batch_size}"
            raise ValueError(msg)
        if not (0.0 <= self.ess_threshold <= 1.0):
            msg = f"ess_threshold must be in [0, 1], got {self.ess_threshold}"
            raise ValueError(msg)
        if self.tstop < 0 or self.tstart < self.tstop:
            msg = f"Invalid guidance window: tstart={self.tstart}, tstop={self.tstop}"
            raise ValueError(msg)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SteeringConfig:
        d = dict(data)
        if "num_sampling_steps" in d and d["num_sampling_steps"] is not None:
            T = int(d["num_sampling_steps"])
            if "tstart" not in d or d["tstart"] is None:
                d["tstart"] = T
            if ("tstop" not in d or d["tstop"] is None) and T <= 20:
                d["tstop"] = max(0, T // 10)
        return cls(**d)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_file(cls, path: str | Path) -> SteeringConfig:
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in (".yaml", ".yml"):
            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
        if "steering" in data and isinstance(data["steering"], dict):
            data = data["steering"]
        return cls.from_dict(data)


@dataclass
class SamplingResult:
    """Output bundle from a single guided sampling run."""

    coords: Tensor
    cv_values: dict[str, np.ndarray] = field(default_factory=dict)
    confidence: dict[str, Any] = field(default_factory=dict)
    traces: dict[str, np.ndarray] = field(default_factory=dict)
    filter_report: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary_dict(self) -> dict[str, Any]:
        """Return JSON-serializable summary for metadata logging and agent diagnosis."""
        out: dict[str, Any] = {
            "num_samples": int(self.coords.shape[0]),
            "cv_values": {k: np.asarray(v).tolist() for k, v in self.cv_values.items()},
            "filter_report": self.filter_report,
            "metadata": self.metadata,
        }
        if self.confidence:
            conf_summary: dict[str, Any] = {}
            for key in (
                "confidence_score",
                "complex_plddt",
                "complex_iplddt",
                "complex_pde",
                "complex_ipde",
                "ptm",
                "iptm",
                "ligand_iptm",
                "protein_iptm",
            ):
                if key in self.confidence:
                    val = self.confidence[key]
                    if isinstance(val, Tensor):
                        conf_summary[key] = val.detach().cpu().tolist()
                    elif isinstance(val, np.ndarray):
                        conf_summary[key] = val.tolist()
                    else:
                        conf_summary[key] = val
            out["confidence"] = conf_summary
        if self.traces:
            out["traces_summary"] = {
                "resample_steps": (
                    self.traces["resample_steps"].tolist()
                    if "resample_steps" in self.traces
                    else []
                ),
                "num_resamples": (
                    int(len(self.traces["resample_steps"]))
                    if "resample_steps" in self.traces
                    else 0
                ),
                "min_ess": (
                    float(np.min(self.traces["ess_trace"]))
                    if "ess_trace" in self.traces and len(self.traces["ess_trace"]) > 0
                    else None
                ),
                "final_energy": (
                    self.traces["energy_trace"][-1].tolist()
                    if "energy_trace" in self.traces
                    and len(self.traces["energy_trace"]) > 0
                    else None
                ),
            }
        return out
