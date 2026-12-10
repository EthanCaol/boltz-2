"""WorkingMemory: single-protein multi-round trajectory table with stagnation & oscillation alerts."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from actions.schema import SamplingAction
from perception.report import EnsembleDiagnosticReport


@dataclass
class RoundRecord:
    """One completed tuning round for the active target protein."""

    round_idx: int
    action_signature: str
    action_summary: dict[str, Any]
    rationale: dict[str, str]
    metrics: dict[str, Any]
    diagnostic_flags: list[str] = field(default_factory=list)
    artifact_dir: Optional[str] = None
    best_sample_cif: Optional[str] = None
    best_cifs_by_beta: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoundRecord:
        d = dict(data)
        d.setdefault("best_cifs_by_beta", {})
        return cls(**d)


class WorkingMemory:
    """Tracks the per-protein optimization trajectory to prevent duplicate trials and oscillation."""

    def __init__(self, target_id: str) -> None:
        self.target_id = target_id
        self.rounds: list[RoundRecord] = []

    def record_round(
        self,
        round_idx: int,
        action: SamplingAction,
        ensemble_report: EnsembleDiagnosticReport,
        artifact_dir: Optional[str | Path] = None,
        best_sample_cif: Optional[str | Path] = None,
        best_cifs_by_beta: Optional[dict[str, str]] = None,
    ) -> RoundRecord:
        """Append a completed round's action, rationale, and key diagnostic metrics."""
        cv_names = [cv.name for cv in action.cvs]
        if action.custom_cv is not None:
            cv_names.append(f"custom:{action.custom_cv.name}")

        action_summary = {
            "mode": action.steering.mode,
            "cvs": cv_names,
            "alpha": action.steering.alpha,
            "gamma_mode": action.steering.gamma_mode,
            "tstart": action.steering.tstart,
            "tstop": action.steering.tstop,
            "fk_lambda": action.steering.fk_lambda,
            "fk_ll_weight": action.steering.fk_ll_weight,
            "betas": action.beta_values,
            "native_method": action.native_knobs.method,
            "relay_ref_cif": action.relay_ref_cif,
        }

        pc1_var = (
            ensemble_report.pca_summary.get("explained_variance_pct", [None])[0]
            if ensemble_report.pca_summary.get("explained_variance_pct")
            else None
        )
        ach_ratios = [
            v["achievement_ratio"]
            for v in ensemble_report.target_achievement.values()
            if abs(v.get("target_beta", 0.0)) >= 1.0
        ]
        metrics = {
            "rmsf_global_mean": ensemble_report.rmsf_global_mean,
            "rmsf_pocket_fraction": ensemble_report.rmsf_pocket_fraction,
            "pass_rate": ensemble_report.physical_health.get("pass_rate"),
            "clash_rate": ensemble_report.physical_health.get("clash_rate"),
            "pc1_var_pct": pc1_var,
            "pc1_beta_spearman": ensemble_report.pca_summary.get("pc1_beta_spearman"),
            "mean_achievement_ratio": (
                round(sum(ach_ratios) / len(ach_ratios), 3) if ach_ratios else None
            ),
            "min_ess": ensemble_report.smc_health.get("min_ess"),
            "anm_max_overlap": ensemble_report.anm_overlap.get("max_cosine_overlap"),
        }

        rec = RoundRecord(
            round_idx=round_idx,
            action_signature=action.signature(),
            action_summary=action_summary,
            rationale=action.rationale.to_dict(),
            metrics=metrics,
            diagnostic_flags=list(ensemble_report.diagnostic_flags),
            artifact_dir=str(artifact_dir) if artifact_dir is not None else None,
            best_sample_cif=str(best_sample_cif) if best_sample_cif is not None else None,
            best_cifs_by_beta=dict(best_cifs_by_beta) if best_cifs_by_beta else {},
        )
        self.rounds.append(rec)
        return rec

    def has_seen_action(self, action: SamplingAction) -> bool:
        """Return True if an identical action signature has already been tried."""
        sig = action.signature()
        return any(r.action_signature == sig for r in self.rounds)

    def detect_warnings(self) -> list[str]:
        """Detect duplicate attempts, parameter oscillation, or multi-round stagnation."""
        warnings: list[str] = []
        if len(self.rounds) < 2:
            return warnings

        # 1. Duplicate action signatures
        sigs = [r.action_signature for r in self.rounds]
        if len(sigs) != len(set(sigs)):
            warnings.append("duplicate_action_detected: identical parameter configuration was repeated.")

        # 2. Alpha oscillation (up -> down -> up or down -> up -> down)
        if len(self.rounds) >= 3:
            alphas = [float(r.action_summary.get("alpha", 0.0)) for r in self.rounds[-3:]]
            d1 = alphas[1] - alphas[0]
            d2 = alphas[2] - alphas[1]
            if d1 * d2 < 0 and abs(d1) >= 5.0 and abs(d2) >= 5.0:
                warnings.append(
                    f"alpha_oscillation_detected: recent alpha sequence {alphas} bounced back and forth."
                )

        # 3. Stagnation (last 2 rounds showed <= 0.1 A RMSF gain and pass_rate did not improve)
        r_prev, r_curr = self.rounds[-2], self.rounds[-1]
        rmsf_gain = float(r_curr.metrics.get("rmsf_global_mean") or 0.0) - float(
            r_prev.metrics.get("rmsf_global_mean") or 0.0
        )
        pass_gain = float(r_curr.metrics.get("pass_rate") or 0.0) - float(
            r_prev.metrics.get("pass_rate") or 0.0
        )
        if abs(rmsf_gain) < 0.1 and pass_gain <= 0.0:
            warnings.append(
                "stagnation_detected: last two rounds showed minimal change in RMSF and pass_rate; "
                "consider changing CV family or region mask instead of minor scalar tweaks."
            )

        return warnings

    def to_markdown(self) -> str:
        """Render a compact trajectory table for LLM context."""
        if not self.rounds:
            return f"## Working Memory (`{self.target_id}`)\n\n- No prior sampling rounds yet."

        lines = [
            f"## Working Memory Trajectory (`{self.target_id}`, {len(self.rounds)} round(s))",
            "",
            "| Round | Mode / CVs | α / γ / [tstart,tstop] | RMSF (Å) | Pass | PC1% (ρ) | Flags |",
            "| :---: | :--- | :--- | :---: | :---: | :---: | :--- |",
        ]
        for r in self.rounds:
            s = r.action_summary
            m = r.metrics
            cvs_str = ", ".join(s.get("cvs", []))
            param_str = f"α={s.get('alpha')}, {s.get('gamma_mode')}, [{s.get('tstart')},{s.get('tstop')}]"
            pc1_s = (
                f"{m['pc1_var_pct']:.1f}% ({m['pc1_beta_spearman']:.2f})"
                if m.get("pc1_var_pct") is not None and m.get("pc1_beta_spearman") is not None
                else (f"{m['pc1_var_pct']:.1f}%" if m.get("pc1_var_pct") is not None else "N/A")
            )
            flags_s = ", ".join(r.diagnostic_flags) if r.diagnostic_flags else "ok"
            lines.append(
                f"| {r.round_idx} | `{s.get('mode')}` / {cvs_str} | {param_str} | "
                f"{m.get('rmsf_global_mean', 0):.2f} | {m.get('pass_rate', 0):.2f} | {pc1_s} | `{flags_s}` |"
            )

        warns = self.detect_warnings()
        if warns:
            lines.append("")
            lines.append("### Trajectory Alerts")
            for w in warns:
                lines.append(f"- **Warning**: {w}")

        latest_cifs = self.rounds[-1].best_cifs_by_beta
        if latest_cifs:
            lines.append("")
            lines.append("### Relay Candidate Structures (Latest Round, Highest-pLDDT Passing CIF per Beta)")
            for b_key, cpath in latest_cifs.items():
                lines.append(f"- `beta={b_key}`: `{cpath}`")

        return "\n".join(lines)

    def save(self, path: str | Path) -> None:
        payload = {
            "target_id": self.target_id,
            "rounds": [r.to_dict() for r in self.rounds],
        }
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> WorkingMemory:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        mem = cls(target_id=data["target_id"])
        mem.rounds = [RoundRecord.from_dict(item) for item in data.get("rounds", [])]
        return mem
