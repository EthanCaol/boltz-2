"""Configuration dataclasses for the Boltz-2 adaptive sampling LLM Agent."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional


@dataclass
class LLMConfig:
    """OpenAI-compatible LLM gateway configuration (defaults to local Magpie gateway)."""

    base_url: str = "http://127.0.0.1:3425/v1"
    api_key: str = "magpie"
    model: str = "group/deepseek-flash"
    temperature: float = 0.3
    max_tokens: int = 16384
    timeout_sec: float = 180.0
    reasoning_effort: Optional[str] = "high"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentLoopConfig:
    """Orchestration budgets, defaults, and persistence settings for multi-round sampling."""

    max_rounds: int = 4
    max_retries_per_round: int = 3
    max_total_samples_per_round: int = 64
    default_sampling_steps: int = 50
    default_num_particles: int = 5
    default_micro_batch_size: int = 2
    compute_confidence: bool = True
    enable_affinity_scoring: bool = False
    affinity_sampling_steps: int = 200
    affinity_diffusion_samples: int = 3
    save_cifs: bool = True
    custom_cv_root: str = "custom_cvs"
    case_base_path: Optional[str] = "custom_cvs/case_base.json"
    auto_distill_cases: bool = True
    encourage_custom_cv: bool = True
    allow_stop_on_round_1: bool = False
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
