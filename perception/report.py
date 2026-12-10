"""Structured JSON and compact Markdown report renderers for LLM perception."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class StaticAnatomyReport:
    """Complete inference-time static + dynamic anatomy of a target protein/complex."""

    target_id: str
    num_protein_residues: int
    num_ligand_atoms: int
    ss_summary: dict[str, Any]
    ss_segments: list[dict[str, Any]]
    domains: list[dict[str, Any]]
    pae_blocks: list[dict[str, Any]]
    ligand_domain_location: str  # "none" | "intra_domain" | "inter_domain_interface"
    confidence_baseline: dict[str, Any]
    flexible_loop_regions: list[dict[str, Any]]
    affinity_baseline: Optional[dict[str, float]] = None
    anm: dict[str, Any] = field(default_factory=dict)
    pocket: dict[str, Any] = field(default_factory=dict)
    geometric_lobes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_markdown(self) -> str:
        lines = [
            f"## Static & Dynamic Anatomy Report: `{self.target_id}`",
            "",
            f"- **Size**: {self.num_protein_residues} protein residues, {self.num_ligand_atoms} ligand atoms",
            f"- **Secondary Structure (DSSP)**: H={self.ss_summary.get('H', 0)}, E={self.ss_summary.get('E', 0)}, C={self.ss_summary.get('C', 0)} (structured fraction={self.ss_summary.get('structured_fraction', 0.0):.2f})",
            f"- **Domains**: {len(self.domains)} detected | **Ligand location**: `{self.ligand_domain_location}`",
        ]
        if self.confidence_baseline:
            cb = self.confidence_baseline
            parts = [f"{k}={v:.3f}" for k, v in cb.items() if isinstance(v, (int, float))]
            if parts:
                lines.append(f"- **Confidence baseline**: {', '.join(parts)}")
        if self.affinity_baseline:
            ap = [f"{k}={v:.3f}" for k, v in self.affinity_baseline.items()]
            lines.append(f"- **Affinity baseline**: {', '.join(ap)}")

        if self.domains:
            lines.append("")
            lines.append("### Detected Domains & High-PAE Inter-Domain Blocks")
            for dom in self.domains:
                lines.append(
                    f"- Domain {dom['domain_id']}: residues `{dom['start_res']}–{dom['end_res']}` "
                    f"(len={dom['length']}, mean_plddt={dom.get('mean_plddt', 'N/A')})"
                )
            for blk in self.pae_blocks[:5]:
                lines.append(
                    f"- High-PAE pair (Domain {blk['domain_a']} ↔ Domain {blk['domain_b']}): "
                    f"mean_PAE={blk['mean_pae']:.2f} Å (max={blk['max_pae']:.2f} Å)"
                )

        if self.geometric_lobes and self.geometric_lobes.get("is_bilobal"):
            gl = self.geometric_lobes
            l1 = gl.get("lobe_1", {})
            l2 = gl.get("lobe_2", {})
            s1 = ", ".join(f"{a}-{b}" for a, b in l1.get("segments", []))
            s2 = ", ".join(f"{a}-{b}" for a, b in l2.get("segments", []))
            lines.append("")
            lines.append(
                f"### Geometric Subdomain / Lobe Architecture (Bilobal detected: "
                f"lambda2={gl.get('lambda2')}, ncut={gl.get('ncut')}, "
                f"ligand_spans_lobes={gl.get('ligand_spans_lobes')})"
            )
            lines.append(
                f"- **Lobe 1** (len={l1.get('length')}, lining_8A={l1.get('lining_8A_count')}): segments=[{s1}]"
            )
            lines.append(
                f"- **Lobe 2** (len={l2.get('length')}, lining_8A={l2.get('lining_8A_count')}): segments=[{s2}]"
            )
            if gl.get("ligand_spans_lobes"):
                lines.append(
                    "- **Structural cue**: Ligand sits in an **inter-lobe cleft** spanning both rigid lobes "
                    "(high PAE confidence reflects a tightly closed holo-like state, NOT absence of inter-lobe motion)."
                )

        if self.flexible_loop_regions:
            fl = ", ".join(
                f"{r['start_res']}-{r['end_res']} (pLDDT={r['mean_plddt']:.2f})"
                for r in self.flexible_loop_regions[:6]
            )
            lines.append(f"- **Low-pLDDT flexible regions**: {fl}")

        if self.anm:
            lines.append("")
            lines.append(
                f"### ANM Collective Dynamics (dominant class: `{self.anm.get('dominant_motion_class', 'unknown')}`)"
            )
            for m in self.anm.get("modes", [])[:3]:
                segs = ", ".join(f"{s['start_res']}-{s['end_res']}" for s in m.get("top_mobile_segments", [])[:3])
                lines.append(
                    f"- Mode {m['mode_index']}: weight={m['variance_weight']:.2f}, "
                    f"collectivity={m['collectivity']:.2f}, hint=`{m['motion_type_hint']}`, "
                    f"hotspots=[{segs}]"
                )

        if self.pocket and self.pocket.get("has_pocket_center"):
            lines.append("")
            lines.append(
                f"### Pocket Environment (source=`{self.pocket.get('center_source')}`, "
                f"state=`{self.pocket.get('pocket_state_hint')}`)"
            )
            rc = self.pocket.get("ray_cast", {})
            lines.append(
                f"- **Ray-cast**: burial={rc.get('burial_fraction', 0):.2f}, "
                f"openness={rc.get('openness_score', 0):.2f}, "
                f"median_hit={rc.get('hit_distance_median', 0):.2f} Å | "
                f"lining_Rg={self.pocket.get('lining_rg')} Å | SASA={self.pocket.get('lining_sasa')} Å²"
            )
            for sname, sinfo in self.pocket.get("shells", {}).items():
                extra = ""
                if sname == "0-5A" and sinfo.get("residues"):
                    extra = f", residues={sinfo['residues']}"
                lines.append(
                    f"- Shell `{sname}`: {sinfo['count']} residues (SS={sinfo['ss_counts']}{extra})"
                )
            pairs = self.pocket.get("critical_cb_pairs", [])
            if pairs:
                p_str = ", ".join(f"({p['res_i']},{p['res_j']}:{p['dist_A']}Å)" for p in pairs[:8])
                lines.append(f"- **Critical CB-CB pairs (6–9 Å)**: {p_str}")
            apo_cavs = self.pocket.get("apo_cavities", [])
            if apo_cavs:
                lines.append("- **Detected Apo Putative Cavities**:")
                for ci, cav in enumerate(apo_cavs[:3], start=1):
                    lines.append(
                        f"  - Cavity {ci}: vol≈{cav['approx_volume_A3']} Å³, burial={cav['mean_burial']}, "
                        f"lining={cav['lining_residues'][:12]}"
                    )

        return "\n".join(lines)


@dataclass
class EnsembleDiagnosticReport:
    """Inference-time diagnostic summary of a guided sampling round (strictly zero-leakage)."""

    target_id: str
    num_samples: int
    rmsf_hotspots: list[dict[str, Any]]
    rmsf_global_mean: float
    rmsf_pocket_fraction: Optional[float]
    pca_summary: dict[str, Any]
    target_achievement: dict[str, Any]
    physical_health: dict[str, Any]
    smc_health: dict[str, Any]
    pocket_evolution: dict[str, Any] = field(default_factory=dict)
    confidence_evolution: dict[str, Any] = field(default_factory=dict)
    anm_overlap: dict[str, Any] = field(default_factory=dict)
    diagnostic_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_markdown(self) -> str:
        lines = [
            f"## Ensemble Diagnostic Report: `{self.target_id}` (n={self.num_samples})",
            "",
            f"- **Global Cα RMSF**: {self.rmsf_global_mean:.2f} Å"
            + (
                f" | **Pocket RMSF share**: {self.rmsf_pocket_fraction:.2f}"
                if self.rmsf_pocket_fraction is not None
                else ""
            ),
            f"- **Physical Health**: pass_rate={self.physical_health.get('pass_rate', 0):.2f}, "
            f"clash_rate={self.physical_health.get('clash_rate', 0):.2f}, "
            f"break_rate={self.physical_health.get('break_rate', 0):.2f}, "
            f"plddt_drop_rate={self.physical_health.get('plddt_drop_rate', 0):.2f}",
            f"- **SMC Health**: min_ess={self.smc_health.get('min_ess')}, "
            f"total_resamples={self.smc_health.get('total_resamples', 0)}",
        ]
        if self.diagnostic_flags:
            lines.append(f"- **Detected Flags**: `{', '.join(self.diagnostic_flags)}`")

        if self.pca_summary:
            vr = self.pca_summary.get("explained_variance_pct", [])
            vr_str = ", ".join(f"PC{i+1}={v:.1f}%" for i, v in enumerate(vr[:3]))
            lines.append(
                f"- **PCA**: {vr_str} | PC1_beta_monotonicity={self.pca_summary.get('pc1_beta_spearman')}"
            )
            if self.anm_overlap:
                lines.append(
                    f"- **PC1 vs ANM overlap**: max_cos={self.anm_overlap.get('max_cosine_overlap', 0):.3f} "
                    f"(best_mode={self.anm_overlap.get('best_mode_index')})"
                )

        if self.rmsf_hotspots:
            lines.append("")
            lines.append("### Top RMSF Hotspot Segments")
            for h in self.rmsf_hotspots[:5]:
                dist_str = f", dist_to_lig={h['min_dist_to_ligand']:.1f}Å" if h.get("min_dist_to_ligand") is not None else ""
                lines.append(
                    f"- Residues `{h['start_res']}–{h['end_res']}` (len={h['length']}): "
                    f"mean_RMSF={h['mean_rmsf']:.2f} Å, peak={h['peak_rmsf']:.2f} Å, "
                    f"SS={h['ss_counts']}{dist_str}"
                )

        if self.target_achievement:
            lines.append("")
            lines.append("### Target Achievement & Quality per Beta")
            has_affinity = any(
                ("affinity_probability_binary" in c or "affinity_pred_value" in c)
                for c in self.confidence_evolution.values()
            )
            if has_affinity:
                lines.append(
                    "| Target β | Actual Mean ± Std | Achievement | Mean PC1 | Pass | pLDDT | ipTM | Openness | Aff Prob | Aff Val |"
                )
                lines.append(
                    "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
                )
            else:
                lines.append("| Target β | Actual Mean ± Std | Achievement | Mean PC1 | Pass | pLDDT | ipTM | Openness |")
                lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            pc1_by_b = self.pca_summary.get("by_beta", {})
            health_by_b = self.physical_health.get("by_beta", {})
            open_by_b = self.pocket_evolution.get("openness_by_beta", {})
            for b_key, info in self.target_achievement.items():
                pc1_val = pc1_by_b.get(b_key, {}).get("pc1_mean")
                pc1_s = f"{pc1_val:.2f}" if pc1_val is not None else "N/A"
                pr_val = health_by_b.get(b_key, {}).get("pass_rate")
                pr_s = f"{pr_val:.2f}" if pr_val is not None else "N/A"
                c_info = self.confidence_evolution.get(b_key, {})
                pl_val = c_info.get("complex_plddt")
                pl_s = f"{pl_val:.3f}" if pl_val is not None else "N/A"
                ip_val = c_info.get("ligand_iptm") if "ligand_iptm" in c_info else c_info.get("iptm")
                ip_s = f"{ip_val:.3f}" if ip_val is not None else "N/A"
                op_val = open_by_b.get(b_key)
                op_s = f"{op_val:.2f}" if op_val is not None else "N/A"
                if has_affinity:
                    ap_val = c_info.get("affinity_probability_binary")
                    ap_s = f"{ap_val:.3f}" if ap_val is not None else "N/A"
                    av_val = c_info.get("affinity_pred_value")
                    av_s = f"{av_val:.3f}" if av_val is not None else "N/A"
                    lines.append(
                        f"| `{b_key}` | `{info['mean']:.2f} ± {info['std']:.2f}` | "
                        f"`{info['achievement_ratio']:.2f}` | `{pc1_s}` | `{pr_s}` | `{pl_s}` | `{ip_s}` | `{op_s}` | `{ap_s}` | `{av_s}` |"
                    )
                else:
                    lines.append(
                        f"| `{b_key}` | `{info['mean']:.2f} ± {info['std']:.2f}` | "
                        f"`{info['achievement_ratio']:.2f}` | `{pc1_s}` | `{pr_s}` | `{pl_s}` | `{ip_s}` | `{op_s}` |"
                    )

        if self.pocket_evolution:
            lines.append("")
            lines.append("### Pocket Evolution")
            for k, v in self.pocket_evolution.items():
                lines.append(f"- `{k}`: {v}")

        return "\n".join(lines)
