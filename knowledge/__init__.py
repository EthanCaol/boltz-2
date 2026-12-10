"""Knowledge module ([Context]): static domain physics, diagnostic playbook, working memory, and case base."""

from knowledge.assembler import AgentContextBundle, ContextAssembler
from knowledge.case_base import CaseBase, CaseEntry, CaseFingerprint
from knowledge.domain_knowledge import (
    BOLTZ2_PHYSICS_GUIDE,
    CONFORMATIONAL_MOTION_PRINCIPLES,
    GOOGLE_SCIENTIFIC_PLUGINS_INDEX,
    render_domain_knowledge_markdown,
)
from knowledge.memory import RoundRecord, WorkingMemory
from knowledge.playbook import DiagnosticPlaybook, PlaybookRule

__all__ = [
    "AgentContextBundle",
    "BOLTZ2_PHYSICS_GUIDE",
    "CONFORMATIONAL_MOTION_PRINCIPLES",
    "CaseBase",
    "CaseEntry",
    "CaseFingerprint",
    "ContextAssembler",
    "DiagnosticPlaybook",
    "GOOGLE_SCIENTIFIC_PLUGINS_INDEX",
    "PlaybookRule",
    "RoundRecord",
    "WorkingMemory",
    "render_domain_knowledge_markdown",
]
