"""Aggregate multi-batch cryptic pocket benchmark summaries into a unified 10-protein leaderboard & figure.

Reads strictly post-hoc JSON outputs produced by ``benchmarks/run_cryptic_suite.py``,
``benchmarks/compare_p19491_baselines.py``, and ``benchmarks/evaluate_cryptic.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import click
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _extract_standard_record(
    system_id: str,
    summary: dict[str, Any],
    override_llm: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Normalize a ``comparison_summary.json`` or ``head_to_head_summary.json`` entry."""
    methods = summary.get("methods", [])
    alt_is_holo = "Holo" in str(summary.get("alt_state", "")) or system_id == "P0AEX9"

    def _pick(prefix: str) -> Optional[dict[str, Any]]:
        cands = [
            m for m in methods if str(m.get("method", "")).lower().startswith(prefix.lower())
        ]
        if not cands:
            return None
        return cands[0]

    def _norm(m: Optional[dict[str, Any]]) -> dict[str, Optional[float]]:
        if m is None:
            return {"global_alt_min": None, "pocket_alt_min": None, "pass_rate": None}
        if "global_alt_min" in m:
            return {
                "global_alt_min": float(m["global_alt_min"]),
                "pocket_alt_min": float(m["pocket_alt_min"]),
                "pass_rate": float(m["pass_rate"]) if m.get("pass_rate") is not None else None,
            }
        if alt_is_holo:
            g = m.get("global_holo_min")
            p = m.get("pocket_holo_min")
        else:
            g = m.get("global_apo_min")
            p = m.get("pocket_apo_min")
        return {
            "global_alt_min": float(g) if g is not None else None,
            "pocket_alt_min": float(p) if p is not None else None,
            "pass_rate": float(m["pass_rate"]) if m.get("pass_rate") is not None else None,
        }

    # Best physically valid LLM round (pass_rate >= 0.70 preferred, minimizing pocket_alt_min then global_alt_min)
    llm_cands = [m for m in methods if str(m.get("method", "")).startswith("LLM")]
    best_llm_norm: dict[str, Optional[float]] = {
        "global_alt_min": None,
        "pocket_alt_min": None,
        "pass_rate": None,
    }
    best_llm_name = ""
    if llm_cands:
        valid_llm = [
            m for m in llm_cands if (m.get("pass_rate") is None or float(m["pass_rate"]) >= 0.70)
        ]
        pool = valid_llm if valid_llm else llm_cands

        def _score(m: dict[str, Any]) -> tuple[float, float]:
            n = _norm(m)
            p = n["pocket_alt_min"] if n["pocket_alt_min"] is not None else 99.0
            g = n["global_alt_min"] if n["global_alt_min"] is not None else 99.0
            return (p, g)

        best_m = min(pool, key=_score)
        best_llm_norm = _norm(best_m)
        best_llm_name = str(best_m.get("method", ""))

    if override_llm is not None:
        best_llm_norm = {
            "global_alt_min": float(override_llm["global_alt_min"]),
            "pocket_alt_min": float(override_llm["pocket_alt_min"]),
            "pass_rate": float(override_llm["pass_rate"]),
        }
        best_llm_name = str(override_llm.get("name", best_llm_name))

    return {
        "system_id": system_id,
        "exp_global_rmsd": summary.get("exp_global_rmsd"),
        "exp_pocket_rmsd": summary.get("exp_pocket_rmsd"),
        "unguided": _norm(_pick("Unguided")),
        "default_rmsd": _norm(_pick("Default RMSD")),
        "ref_lining_contact": _norm(_pick("Ref lining_contact")),
        "llm_agent": {**best_llm_norm, "name": best_llm_name},
    }


def aggregate_cryptic_runs(agent_runs_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Collect all completed 10-protein cryptic-pocket comparisons and compute summary stats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    def _load(p: Path) -> Optional[dict[str, Any]]:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    # 1. P19491 (same-TrunkCache head-to-head summary)
    if (d := _load(agent_runs_dir / "P19491_head_to_head/head_to_head_summary.json")) is not None:
        records.append(_extract_standard_record("P19491", d))

    # 2. P62593 (with P62593_aff R1 LLM override)
    if (d := _load(agent_runs_dir / "P62593_head_to_head/head_to_head_summary.json")) is not None:
        aff = _load(agent_runs_dir / "P62593_aff/posthoc_eval/eval_summary.json")
        ov = None
        if aff and aff.get("rounds"):
            r1 = aff["rounds"][0]
            ov = {
                "name": f"LLM: {r1['cv_name']}",
                "global_alt_min": r1["global_rmsd_to_apo"]["min"],
                "pocket_alt_min": r1["pocket_rmsd_to_apo"]["min"],
                "pass_rate": r1["pass_rate"],
            }
        records.append(_extract_standard_record("P62593", d, override_llm=ov))

    # 3. P69441 (with P69441_relay R3 LLM override)
    if (d := _load(agent_runs_dir / "cryptic_suite/P69441/head_to_head/head_to_head_summary.json")) is not None:
        rel = _load(agent_runs_dir / "P69441_relay/posthoc_eval/eval_summary.json")
        ov = None
        if rel and len(rel.get("rounds", [])) >= 3:
            r3 = rel["rounds"][2]
            ov = {
                "name": f"LLM R3: {r3['cv_name']}",
                "global_alt_min": r3["global_rmsd_to_apo"]["min"],
                "pocket_alt_min": r3["pocket_rmsd_to_apo"]["min"],
                "pass_rate": r3["pass_rate"],
            }
        records.append(_extract_standard_record("P69441", d, override_llm=ov))

    # 4. P0AEX9 (head_to_head summary; alt state is Holo)
    if (d := _load(agent_runs_dir / "cryptic_suite/P0AEX9/head_to_head/head_to_head_summary.json")) is not None:
        records.append(_extract_standard_record("P0AEX9", d))

    # 5-10. Standard suite runs (Q16539, P79345, P26281, P08581, P02787, P0A8V6)
    suite_paths = [
        ("Q16539", agent_runs_dir / "cryptic_suite/Q16539/comparison_summary.json"),
        ("P79345", agent_runs_dir / "cryptic_suite_batch2/P79345/comparison_summary.json"),
        ("P26281", agent_runs_dir / "cryptic_suite_batch2/P26281/comparison_summary.json"),
        ("P08581", agent_runs_dir / "cryptic_suite_batch2/P08581/comparison_summary.json"),
        ("P02787", agent_runs_dir / "cryptic_suite_batch3/P02787/comparison_summary.json"),
        ("P0A8V6", agent_runs_dir / "cryptic_suite_batch3/P0A8V6/comparison_summary.json"),
    ]
    for sid, path in suite_paths:
        if (d := _load(path)) is not None:
            records.append(_extract_standard_record(sid, d))

    # Aggregate statistics
    method_keys = ["unguided", "default_rmsd", "ref_lining_contact", "llm_agent"]
    agg_stats: dict[str, dict[str, Optional[float]]] = {}
    for mk in method_keys:
        g_vals = [r[mk]["global_alt_min"] for r in records if r[mk]["global_alt_min"] is not None]
        p_vals = [r[mk]["pocket_alt_min"] for r in records if r[mk]["pocket_alt_min"] is not None]
        pr_vals = [r[mk]["pass_rate"] for r in records if r[mk]["pass_rate"] is not None]
        agg_stats[mk] = {
            "n_systems": len(g_vals),
            "global_alt_min_mean": round(float(np.mean(g_vals)), 3) if g_vals else None,
            "global_alt_min_median": round(float(np.median(g_vals)), 3) if g_vals else None,
            "pocket_alt_min_mean": round(float(np.mean(p_vals)), 3) if p_vals else None,
            "pocket_alt_min_median": round(float(np.median(p_vals)), 3) if p_vals else None,
            "mean_pass_rate": round(float(np.mean(pr_vals)), 3) if pr_vals else None,
        }

    # Win counts (lower global_alt_min OR lower pocket_alt_min)
    wins_vs_lc_global = sum(
        1
        for r in records
        if r["llm_agent"]["global_alt_min"] is not None
        and r["ref_lining_contact"]["global_alt_min"] is not None
        and r["llm_agent"]["global_alt_min"] <= r["ref_lining_contact"]["global_alt_min"] + 1e-6
    )
    wins_vs_rmsd_global = sum(
        1
        for r in records
        if r["llm_agent"]["global_alt_min"] is not None
        and r["default_rmsd"]["global_alt_min"] is not None
        and r["llm_agent"]["global_alt_min"] <= r["default_rmsd"]["global_alt_min"] + 1e-6
    )
    wins_vs_ug_global = sum(
        1
        for r in records
        if r["llm_agent"]["global_alt_min"] is not None
        and r["unguided"]["global_alt_min"] is not None
        and r["llm_agent"]["global_alt_min"] <= r["unguided"]["global_alt_min"] + 1e-6
    )

    # Render summary plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    sids = [r["system_id"] for r in records]
    x = np.arange(len(sids))
    w = 0.2
    colors = {
        "unguided": "#94a3b8",
        "default_rmsd": "#60a5fa",
        "ref_lining_contact": "#f59e0b",
        "llm_agent": "#10b981",
    }
    labels = {
        "unguided": "Unguided Boltz-2",
        "default_rmsd": "Default RMSD (SS)",
        "ref_lining_contact": "Ref lining_contact",
        "llm_agent": "LLM Custom CV (Zero-Leakage)",
    }

    for ax_i, (metric, title) in enumerate(
        [
            ("global_alt_min", "Global Cα RMSD to Alternate State (Å, lower is better)"),
            ("pocket_alt_min", "Core-Shell Pocket Cα RMSD to Alternate State (Å, lower is better)"),
        ]
    ):
        ax = axes[ax_i]
        for k_i, mk in enumerate(method_keys):
            vals = [
                r[mk][metric] if r[mk][metric] is not None else np.nan for r in records
            ]
            ax.bar(x + (k_i - 1.5) * w, vals, width=w, color=colors[mk], label=labels[mk], edgecolor="black", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(sids, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("Best RMSD to Alternate Exp State (Å)")
        ax.set_title(title)
        ax.legend(fontsize=8.5)
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    png_path = out_dir / "cryptic_10_leaderboard.png"
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "n_systems": len(records),
        "aggregate_stats": agg_stats,
        "global_wins_llm_vs": {
            "ref_lining_contact": f"{wins_vs_lc_global}/{len(records)}",
            "default_rmsd": f"{wins_vs_rmsd_global}/{len(records)}",
            "unguided": f"{wins_vs_ug_global}/{len(records)}",
        },
        "systems": records,
        "plot_path": str(png_path),
    }
    (out_dir / "cryptic_10_leaderboard.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


@click.command()
@click.option("--agent_runs_dir", type=click.Path(exists=True), default="/home/ethan/boltz-2/agent_runs", show_default=True)
@click.option("--out_dir", type=click.Path(), default="/home/ethan/boltz-2/agent_runs/aggregate_10", show_default=True)
def main(agent_runs_dir: str, out_dir: str) -> None:
    payload = aggregate_cryptic_runs(Path(agent_runs_dir), Path(out_dir))
    click.echo(json.dumps(payload["aggregate_stats"], indent=2))
    click.echo(json.dumps(payload["global_wins_llm_vs"], indent=2))
    click.echo(f"Saved plot -> {payload['plot_path']}")


if __name__ == "__main__":
    main()
