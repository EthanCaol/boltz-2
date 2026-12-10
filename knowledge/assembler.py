"""ContextAssembler: builds the complete LLM prompt context from perception, playbook, memory, and cases."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from knowledge.case_base import CaseBase, CaseEntry
from knowledge.domain_knowledge import (
    GOOGLE_SCIENTIFIC_PLUGINS_INDEX,
    render_domain_knowledge_markdown,
)
from knowledge.memory import WorkingMemory
from knowledge.playbook import DiagnosticPlaybook, PlaybookRule
from perception.report import EnsembleDiagnosticReport, StaticAnatomyReport


@dataclass
class AgentContextBundle:
    """Complete structured context delivered to the reasoning Agent before each decision round."""

    target_id: str
    motion_class: str
    static_anatomy: StaticAnatomyReport
    latest_ensemble: Optional[EnsembleDiagnosticReport]
    matched_rules: list[PlaybookRule] = field(default_factory=list)
    recalled_cases: list[tuple[CaseEntry, float]] = field(default_factory=list)
    working_memory_md: str = ""
    domain_knowledge_md: str = ""
    include_plugin_index: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "motion_class": self.motion_class,
            "static_anatomy": self.static_anatomy.to_dict(),
            "latest_ensemble": self.latest_ensemble.to_dict() if self.latest_ensemble is not None else None,
            "matched_rules": [r.to_dict() for r in self.matched_rules],
            "recalled_cases": [
                {"similarity": sim, "case": entry.to_dict()} for entry, sim in self.recalled_cases
            ],
            "external_plugins": GOOGLE_SCIENTIFIC_PLUGINS_INDEX if self.include_plugin_index else [],
        }

    def to_markdown(self) -> str:
        sections = [
            self.static_anatomy.to_markdown(),
        ]
        if self.latest_ensemble is not None:
            sections.append(self.latest_ensemble.to_markdown())
        if self.working_memory_md:
            sections.append(self.working_memory_md)
        sections.append(DiagnosticPlaybook().render_markdown(self.matched_rules))
        sections.append(CaseBase(include_seeds=False).render_markdown(self.recalled_cases))
        sections.append(self.domain_knowledge_md)
        if self.include_plugin_index:
            plugin_lines = ["## Available External Scientific Plugins (Google Official)", ""]
            for p in GOOGLE_SCIENTIFIC_PLUGINS_INDEX:
                plugin_lines.append(
                    f"- **`{p['plugin']}`** (`{p['wsl_path']}`): {', '.join(p['skills'])}"
                )
            sections.append("\n".join(plugin_lines))
        return "\n\n---\n\n".join(sections)


class ContextAssembler:
    """Assembles domain knowledge, matched playbook rules, working memory, and recalled cases."""

    def __init__(
        self,
        playbook: Optional[DiagnosticPlaybook] = None,
        case_base: Optional[CaseBase] = None,
    ) -> None:
        self.playbook = playbook if playbook is not None else DiagnosticPlaybook()
        self.case_base = case_base if case_base is not None else CaseBase(include_seeds=True)

    def build_context(
        self,
        anatomy: StaticAnatomyReport,
        ensemble: Optional[EnsembleDiagnosticReport] = None,
        working_memory: Optional[WorkingMemory] = None,
        top_k_cases: int = 2,
        include_plugin_index: bool = False,
        exclude_self_case: bool = True,
    ) -> AgentContextBundle:
        motion_class = str(anatomy.anm.get("dominant_motion_class", "local_loop"))
        matched = self.playbook.match(anatomy=anatomy, ensemble=ensemble)
        recalled = self.case_base.retrieve(
            anatomy=anatomy,
            top_k=top_k_cases,
            exclude_target_id=anatomy.target_id if exclude_self_case else None,
        )
        mem_md = working_memory.to_markdown() if working_memory is not None else ""
        dom_md = render_domain_knowledge_markdown(motion_class=motion_class)

        return AgentContextBundle(
            target_id=anatomy.target_id,
            motion_class=motion_class,
            static_anatomy=anatomy,
            latest_ensemble=ensemble,
            matched_rules=matched,
            recalled_cases=recalled,
            working_memory_md=mem_md,
            domain_knowledge_md=dom_md,
            include_plugin_index=include_plugin_index,
        )
