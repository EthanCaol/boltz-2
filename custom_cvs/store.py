"""CustomCVStore: manages per-protein LLM-designed differentiable CV modules on disk.

Directory layout:
    custom_cvs/
    └── <target_id>/
        ├── index.json
        ├── round_01_<cv_name>.py
        └── round_02_<cv_name>.py

Each saved ``.py`` file contains full design provenance (target ID, round, LLM model,
rationale, potential configuration, sandbox validation metrics) in its module docstring
followed by the exact AST-audited ``def custom_cv(coords, ref_coords, ctx):`` source code,
so it can be inspected by humans and reloaded directly into ``actions.sandbox``.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from actions.sandbox import compile_and_validate_custom_cv
from actions.schema import CustomCVPluginSpec, Rationale
from engine.context import ProteinContext
from engine.cv import CustomCVWrapper


def _sanitize_slug(text: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", text.strip()).strip("_").lower()
    return (slug or "custom_cv")[:max_len]


@dataclass
class DesignedCVRecord:
    """Metadata record for one LLM-designed protein-specific CV saved to ``custom_cvs/``."""

    target_id: str
    round_idx: int
    cv_name: str
    file_path: str
    description: str
    model: str
    timestamp_utc: str
    rationale: dict[str, str]
    potential: dict[str, Any]
    beta_values: Optional[list[float]] = None
    steering_summary: dict[str, Any] = field(default_factory=dict)
    validation_report: dict[str, Any] = field(default_factory=dict)
    outcome_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DesignedCVRecord:
        return cls(**data)


class CustomCVStore:
    """Persistent per-protein repository for LLM-designed collective variable plugins."""

    def __init__(self, root_dir: str | Path = "custom_cvs") -> None:
        self.root_dir = Path(root_dir).expanduser()
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def target_dir(self, target_id: str) -> Path:
        safe_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", target_id.strip()) or "unknown_target"
        d = self.root_dir / safe_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _index_path(self, target_id: str) -> Path:
        return self.target_dir(target_id) / "index.json"

    def _load_index(self, target_id: str) -> list[DesignedCVRecord]:
        idx_p = self._index_path(target_id)
        if not idx_p.exists():
            return []
        raw = json.loads(idx_p.read_text(encoding="utf-8"))
        return [DesignedCVRecord.from_dict(item) for item in raw]

    def _save_index(self, target_id: str, records: list[DesignedCVRecord]) -> None:
        idx_p = self._index_path(target_id)
        idx_p.write_text(
            json.dumps([r.to_dict() for r in records], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def save_cv(
        self,
        target_id: str,
        round_idx: int,
        spec: CustomCVPluginSpec,
        rationale: Rationale,
        model: str = "unknown",
        beta_values: Optional[list[float]] = None,
        steering_summary: Optional[dict[str, Any]] = None,
        validation_report: Optional[dict[str, Any]] = None,
    ) -> DesignedCVRecord:
        """Persist an LLM-designed CV as a standalone ``.py`` module + ``index.json`` entry."""
        tdir = self.target_dir(target_id)
        slug = _sanitize_slug(spec.name)
        py_path = tdir / f"round_{round_idx:02d}_{slug}.py"
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        header_lines = [
            '"""LLM-designed protein-specific Collective Variable.',
            "",
            f"Target ID   : {target_id}",
            f"Round       : {round_idx}",
            f"CV Name     : {spec.name}",
            f"Model       : {model}",
            f"Timestamp   : {ts}",
        ]
        if spec.description:
            header_lines.append(f"Description : {spec.description}")
        header_lines.extend(
            [
                "",
                "Rationale:",
                f"  - Diagnosis      : {rationale.diagnosis}",
                f"  - Hypothesis     : {rationale.hypothesis}",
                f"  - Expected Effect: {rationale.expected_effect}",
                "",
                f"Potential   : {json.dumps(spec.potential.to_dict(), ensure_ascii=False)}",
                f"Beta Values : {beta_values}",
                f"Steering    : {json.dumps(steering_summary or {}, ensure_ascii=False)}",
                f"Validation  : {json.dumps(validation_report or {}, ensure_ascii=False)}",
                '"""',
                "",
            ]
        )

        clean_source = spec.source_code.strip() + "\n"
        py_path.write_text("\n".join(header_lines) + clean_source, encoding="utf-8")

        rec = DesignedCVRecord(
            target_id=target_id,
            round_idx=round_idx,
            cv_name=spec.name,
            file_path=str(py_path),
            description=spec.description,
            model=model,
            timestamp_utc=ts,
            rationale=rationale.to_dict(),
            potential=spec.potential.to_dict(),
            beta_values=list(beta_values) if beta_values is not None else None,
            steering_summary=dict(steering_summary or {}),
            validation_report=dict(validation_report or {}),
        )

        records = self._load_index(target_id)
        records = [
            r for r in records if not (r.round_idx == round_idx and r.cv_name == spec.name)
        ]
        records.append(rec)
        records.sort(key=lambda r: (r.round_idx, r.cv_name))
        self._save_index(target_id, records)
        return rec

    def update_outcome(
        self,
        target_id: str,
        round_idx: int,
        cv_name: str,
        outcome_metrics: dict[str, Any],
    ) -> None:
        """Attach post-sampling ensemble diagnostic metrics to an existing CV record."""
        records = self._load_index(target_id)
        updated = False
        for rec in records:
            if rec.round_idx == round_idx and rec.cv_name == cv_name:
                rec.outcome_metrics = dict(outcome_metrics)
                updated = True
        if updated:
            self._save_index(target_id, records)

    def list_cvs(self, target_id: Optional[str] = None) -> list[DesignedCVRecord]:
        """List stored LLM-designed CVs for one target or across all targets."""
        if target_id is not None:
            return self._load_index(target_id)
        all_records: list[DesignedCVRecord] = []
        for sub in sorted(self.root_dir.iterdir()):
            if sub.is_dir() and (sub / "index.json").exists():
                raw = json.loads((sub / "index.json").read_text(encoding="utf-8"))
                all_records.extend(DesignedCVRecord.from_dict(item) for item in raw)
        return all_records

    @staticmethod
    def load_source(py_path: str | Path) -> str:
        """Read a saved custom CV file as pure source code (sandbox-ready)."""
        return Path(py_path).expanduser().read_text(encoding="utf-8")

    @staticmethod
    def load_and_compile(
        py_path: str | Path,
        ctx: ProteinContext,
        name: Optional[str] = None,
        max_step_ms: float = 500.0,
    ) -> tuple[CustomCVWrapper, dict[str, Any]]:
        """Reload a saved ``.py`` custom CV through the AST + autograd sandbox."""
        p = Path(py_path).expanduser()
        source = p.read_text(encoding="utf-8")
        return compile_and_validate_custom_cv(
            source_code=source,
            ctx=ctx,
            name=name or p.stem,
            max_step_ms=max_step_ms,
        )
