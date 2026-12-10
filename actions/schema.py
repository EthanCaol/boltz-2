"""Standardized Output action schema, Mandatory Rationale, and JSON Schema export."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

from engine.config import CVSpec, PotentialFormSpec, ScheduleSpec, SteeringConfig


def _parse_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no", ""):
            return False
    return bool(val)


@dataclass
class Rationale:
    """Mandatory structured reasoning recorded before every sampling action."""

    diagnosis: str
    hypothesis: str
    expected_effect: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Rationale:
        return cls(
            diagnosis=str(data.get("diagnosis", "")),
            hypothesis=str(data.get("hypothesis", "")),
            expected_effect=str(data.get("expected_effect", "")),
        )


@dataclass
class BoltzNativeKnobs:
    """Layer-1 Boltz-2 native conditioning & physical steering knobs."""

    method: Optional[str] = None  # e.g., None, "x-ray diffraction", "solution nmr", "md"
    use_native_physical_potentials: bool = True
    use_native_contact_potentials: bool = False
    num_gd_steps: int = 10

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BoltzNativeKnobs:
        return cls(**data)


@dataclass
class CustomCVPluginSpec:
    """Layer-2 restricted differentiable Python CV plugin specification."""

    name: str
    source_code: str
    description: str = ""
    potential: PotentialFormSpec = field(default_factory=PotentialFormSpec)
    weight: float = 1.0
    weight_schedule: Optional[ScheduleSpec] = None
    max_step_ms: float = 500.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CustomCVPluginSpec:
        d = dict(data)
        if "potential" in d and isinstance(d["potential"], dict):
            d["potential"] = PotentialFormSpec.from_dict(d["potential"])
        if "weight_schedule" in d and isinstance(d["weight_schedule"], dict):
            d["weight_schedule"] = ScheduleSpec.from_dict(d["weight_schedule"])
        allowed = {"name", "source_code", "description", "potential", "weight", "weight_schedule", "max_step_ms"}
        d = {k: v for k, v in d.items() if k in allowed}
        return cls(**d)


@dataclass
class SamplingAction:
    """Complete standardized Agent output action targeting Boltz-2 guided sampling."""

    rationale: Rationale
    steering: SteeringConfig = field(default_factory=SteeringConfig)
    native_knobs: BoltzNativeKnobs = field(default_factory=BoltzNativeKnobs)
    cvs: list[CVSpec] = field(default_factory=list)
    custom_cv: Optional[CustomCVPluginSpec] = None
    beta_values: Optional[list[float]] = None
    particles_per_beta: Optional[dict[str, int]] = None
    relay_ref_cif: Optional[str] = None
    stop: bool = False
    stop_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rationale": self.rationale.to_dict(),
            "steering": self.steering.to_dict(),
            "native_knobs": self.native_knobs.to_dict(),
            "cvs": [cv.to_dict() for cv in self.cvs],
            "custom_cv": self.custom_cv.to_dict() if self.custom_cv is not None else None,
            "beta_values": list(self.beta_values) if self.beta_values is not None else None,
            "particles_per_beta": dict(self.particles_per_beta) if self.particles_per_beta is not None else None,
            "relay_ref_cif": self.relay_ref_cif,
            "stop": self.stop,
            "stop_reason": self.stop_reason,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SamplingAction:
        d = dict(data)
        rationale = Rationale.from_dict(d.get("rationale", {}))
        steering = (
            SteeringConfig.from_dict(d["steering"])
            if isinstance(d.get("steering"), dict)
            else SteeringConfig()
        )
        native_knobs = (
            BoltzNativeKnobs.from_dict(d["native_knobs"])
            if isinstance(d.get("native_knobs"), dict)
            else BoltzNativeKnobs()
        )
        cvs = [
            CVSpec.from_dict(item) if isinstance(item, dict) else item
            for item in (d.get("cvs") or [])
        ]
        custom_cv = (
            CustomCVPluginSpec.from_dict(d["custom_cv"])
            if isinstance(d.get("custom_cv"), dict)
            else None
        )
        beta_values = (
            [float(x) for x in d["beta_values"]]
            if d.get("beta_values") is not None
            else None
        )
        return cls(
            rationale=rationale,
            steering=steering,
            native_knobs=native_knobs,
            cvs=cvs,
            custom_cv=custom_cv,
            beta_values=beta_values,
            particles_per_beta=d.get("particles_per_beta"),
            relay_ref_cif=d.get("relay_ref_cif"),
            stop=_parse_bool(d.get("stop", False), default=False),
            stop_reason=str(d.get("stop_reason") or ""),
        )

    @classmethod
    def from_json(cls, text: str) -> SamplingAction:
        return cls.from_dict(json.loads(text))

    @classmethod
    def from_file(cls, path: str | Path) -> SamplingAction:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def signature(self) -> str:
        """Compact fingerprint for duplicate/oscillation detection in WorkingMemory."""
        cv_sig = [
            (
                cv.cv_type,
                cv.name,
                cv.potential.kind,
                round(cv.potential.beta, 2),
                round(cv.weight, 2),
                sorted((k, str(v)) for k, v in cv.params.items()),
            )
            for cv in self.cvs
        ]
        if self.custom_cv is not None:
            code_hash = hashlib.sha256(self.custom_cv.source_code.strip().encode("utf-8")).hexdigest()[:12]
            cv_sig.append((
                "custom",
                self.custom_cv.name,
                self.custom_cv.potential.kind,
                round(self.custom_cv.potential.beta, 2),
                round(self.custom_cv.weight, 2),
                [("code_hash", code_hash)],
            ))
        return json.dumps(
            {
                "mode": self.steering.mode,
                "alpha": round(self.steering.alpha, 2),
                "gamma_mode": self.steering.gamma_mode,
                "tstart": self.steering.tstart,
                "tstop": self.steering.tstop,
                "betas": [round(b, 2) for b in self.beta_values] if self.beta_values else None,
                "cvs": cv_sig,
                "relay": self.relay_ref_cif,
            },
            sort_keys=True,
        )


def get_action_json_schema() -> dict[str, Any]:
    """Return OpenAI/DeepSeek tool-call-compatible JSON Schema for ``SamplingAction``."""
    return {
        "type": "object",
        "title": "SamplingAction",
        "required": ["rationale"],
        "properties": {
            "rationale": {
                "type": "object",
                "required": ["diagnosis", "hypothesis", "expected_effect"],
                "properties": {
                    "diagnosis": {"type": "string", "minLength": 5},
                    "hypothesis": {"type": "string", "minLength": 5},
                    "expected_effect": {"type": "string", "minLength": 5},
                },
            },
            "stop": {"type": "boolean", "default": False},
            "stop_reason": {"type": "string", "default": ""},
            "relay_ref_cif": {"type": ["string", "null"], "default": None},
            "beta_values": {
                "type": ["array", "null"],
                "items": {"type": "number"},
                "description": "Target beta sweep values for the primary CV.",
            },
            "native_knobs": {
                "type": "object",
                "properties": {
                    "method": {"type": ["string", "null"]},
                    "use_native_physical_potentials": {"type": "boolean"},
                    "use_native_contact_potentials": {"type": "boolean"},
                    "num_gd_steps": {"type": "integer", "minimum": 1, "maximum": 50},
                },
            },
            "steering": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["tds_backprop", "direct_x0", "hybrid"]},
                    "num_sampling_steps": {"type": "integer", "minimum": 10, "maximum": 400},
                    "num_particles": {"type": "integer", "minimum": 1, "maximum": 64},
                    "step_scale": {"type": "number", "minimum": 0.5, "maximum": 2.5},
                    "gamma_mode": {"type": "string", "enum": ["boltz2_default", "always_nonzero"]},
                    "alpha": {"type": "number", "minimum": 0.0, "maximum": 500.0},
                    "alpha_schedule": {"type": "string", "enum": ["constant", "cosine_log", "linear"]},
                    "tstart": {"type": "integer", "minimum": 1},
                    "tstop": {"type": "integer", "minimum": 0},
                    "grad_clip_norm": {"type": ["number", "null"], "minimum": 0.1},
                    "use_fk_resampling": {"type": "boolean"},
                    "fk_lambda": {"type": "number", "minimum": 0.0, "maximum": 50.0},
                    "fk_ll_weight": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "fk_log_g_clip": {"type": ["number", "null"], "minimum": 0.5, "maximum": 20.0},
                    "ess_threshold": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "micro_batch_size": {"type": "integer", "minimum": 1, "maximum": 16},
                },
            },
            "cvs": {
                "type": "array",
                "description": "Optional built-in RMSD CV terms (only `rmsd` is built in). Leave empty when using `custom_cv` alone.",
                "items": {
                    "type": "object",
                    "required": ["name", "cv_type"],
                    "properties": {
                        "name": {"type": "string"},
                        "cv_type": {
                            "type": "string",
                            "enum": ["rmsd"],
                        },
                        "params": {
                            "type": "object",
                            "description": "RMSD params: structured_only, subset_residues, align_residues, use_ca_only, include_ligand, ligand_weight.",
                        },
                        "weight": {"type": "number"},
                        "potential": {
                            "type": "object",
                            "properties": {
                                "kind": {"type": "string", "enum": ["harmonic", "flat_bottom", "linear_push"]},
                                "beta": {"type": "number"},
                                "low": {"type": "number"},
                                "high": {"type": "number"},
                                "sign": {"type": "number"},
                                "scale": {"type": "number"},
                            },
                        },
                    },
                },
            },
            "custom_cv": {
                "type": ["object", "null"],
                "description": (
                    "Protein-specific differentiable PyTorch CV designed for this target. "
                    "When provided alongside `beta_values`, `custom_cv` acts as the primary CV swept across `beta_values`."
                ),
                "required": ["name", "source_code", "potential"],
                "properties": {
                    "name": {"type": "string"},
                    "description": {
                        "type": "string",
                        "description": "Concise biophysical description of what this custom CV measures and why it fits this protein.",
                    },
                    "source_code": {
                        "type": "string",
                        "description": "Pure PyTorch code defining `def custom_cv(coords, ref_coords, ctx):` returning FloatTensor[B]. No import statements.",
                    },
                    "weight": {"type": "number", "default": 1.0},
                    "max_step_ms": {"type": "number", "default": 500.0},
                    "potential": {
                        "type": "object",
                        "required": ["kind"],
                        "properties": {
                            "kind": {"type": "string", "enum": ["harmonic", "flat_bottom", "linear_push"]},
                            "beta": {"type": "number"},
                            "low": {"type": "number"},
                            "high": {"type": "number"},
                            "sign": {"type": "number"},
                            "scale": {"type": "number"},
                        },
                    },
                },
            },
        },
    }
