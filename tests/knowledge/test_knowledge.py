"""Unit tests for knowledge/ ([Context]): playbook, working memory, case base, and context assembler."""

from __future__ import annotations

from pathlib import Path

from actions.schema import Rationale, SamplingAction
from engine.config import CVSpec, PotentialFormSpec, SteeringConfig
from knowledge.assembler import ContextAssembler
from knowledge.case_base import CaseBase, CaseEntry, CaseFingerprint, distill_case_from_round
from knowledge.memory import WorkingMemory
from knowledge.playbook import DiagnosticPlaybook
from perception.report import EnsembleDiagnosticReport, StaticAnatomyReport


def _make_hinge_anatomy() -> StaticAnatomyReport:
    return StaticAnatomyReport(
        target_id="TEST_KINASE",
        num_protein_residues=480,
        num_ligand_atoms=0,
        ss_summary={"H": 190, "E": 95, "C": 195, "structured_fraction": 0.59},
        ss_segments=[],
        domains=[
            {"domain_id": 1, "start_res": 1, "end_res": 220, "length": 220, "mean_plddt": 0.94},
            {"domain_id": 2, "start_res": 221, "end_res": 480, "length": 260, "mean_plddt": 0.93},
        ],
        pae_blocks=[{"domain_a": 1, "domain_b": 2, "mean_pae": 14.5, "max_pae": 22.0}],
        ligand_domain_location="inter_domain_interface",
        confidence_baseline={"complex_plddt": 0.94},
        flexible_loop_regions=[],
        anm={
            "dominant_motion_class": "domain_hinge",
            "modes": [{"mode_index": 1, "collectivity": 0.55, "variance_weight": 0.6, "motion_type_hint": "domain_hinge", "top_mobile_segments": []}],
        },
        pocket={"has_pocket_center": False, "center_source": "none"},
    )


def _make_buried_pocket_anatomy() -> StaticAnatomyReport:
    return StaticAnatomyReport(
        target_id="TEST_CRYPTIC",
        num_protein_residues=210,
        num_ligand_atoms=22,
        ss_summary={"H": 90, "E": 45, "C": 75, "structured_fraction": 0.64},
        ss_segments=[],
        domains=[{"domain_id": 1, "start_res": 1, "end_res": 210, "length": 210, "mean_plddt": 0.91}],
        pae_blocks=[],
        ligand_domain_location="intra_domain",
        confidence_baseline={"complex_plddt": 0.91, "iptm": 0.85},
        flexible_loop_regions=[],
        anm={
            "dominant_motion_class": "cavity_breathing",
            "modes": [{"mode_index": 1, "collectivity": 0.30, "variance_weight": 0.5, "motion_type_hint": "cavity_breathing", "top_mobile_segments": []}],
        },
        pocket={
            "has_pocket_center": True,
            "center_source": "ligand",
            "pocket_state_hint": "closed_buried",
            "ray_cast": {"burial_fraction": 0.84, "openness_score": 0.16},
        },
    )


def _make_ensemble_report(flags: list[str], rmsf: float = 1.0, pass_rate: float = 0.9, spearman: float = 0.9) -> EnsembleDiagnosticReport:
    return EnsembleDiagnosticReport(
        target_id="TEST_KINASE",
        num_samples=20,
        rmsf_hotspots=[],
        rmsf_global_mean=rmsf,
        rmsf_pocket_fraction=None,
        pca_summary={"explained_variance_pct": [75.0, 15.0], "pc1_beta_spearman": spearman, "by_beta": {}},
        target_achievement={"4": {"cv_name": "rmsd_ss", "target_beta": 4.0, "mean": 3.8, "std": 0.2, "achievement_ratio": 0.95}},
        physical_health={"pass_rate": pass_rate, "clash_rate": 1.0 - pass_rate, "break_rate": 0.0, "plddt_drop_rate": 0.0},
        smc_health={"min_ess": 3.2, "total_resamples": 2},
        diagnostic_flags=flags,
    )


def test_playbook_matches_domain_hinge_and_collapse_rules():
    pb = DiagnosticPlaybook()
    hinge_anat = _make_hinge_anatomy()

    # Initial round on hinge kinase triggers PB02
    matched_init = [r.rule_id for r in pb.match(anatomy=hinge_anat, ensemble=None)]
    assert "PB02_DOMAIN_HINGE_MASK" in matched_init

    # Collapsed + under-achieved round triggers PB03, PB04, PB05
    ens_bad = _make_ensemble_report(
        flags=["low_physical_pass_rate", "under_achieved_beta", "smc_particle_degeneracy"],
        rmsf=0.8,
        pass_rate=0.4,
    )
    matched_bad = [r.rule_id for r in pb.match(anatomy=hinge_anat, ensemble=ens_bad)]
    assert "PB03_PHYSICAL_COLLAPSE" in matched_bad
    assert "PB04_UNDER_ACHIEVED_LARGE_PROTEIN" in matched_bad
    assert "PB05_SMC_DEGENERACY" in matched_bad

    # Buried pocket init triggers PB07
    buried = _make_buried_pocket_anatomy()
    matched_buried = [r.rule_id for r in pb.match(anatomy=buried, ensemble=None)]
    assert "PB07_BURIED_POCKET_INIT" in matched_buried


def test_working_memory_tracks_duplicates_oscillation_and_stagnation(tmp_path: Path):
    mem = WorkingMemory(target_id="TEST_KINASE")

    def _act(alpha: float) -> SamplingAction:
        return SamplingAction(
            rationale=Rationale(diagnosis="Testing alpha response.", hypothesis="Adjust alpha.", expected_effect="Shift RMSF."),
            steering=SteeringConfig(mode="tds_backprop", alpha=alpha, num_sampling_steps=40, tstart=40, tstop=0),
            cvs=[CVSpec(name="rmsd_ss", cv_type="rmsd", potential=PotentialFormSpec(kind="harmonic", beta=3.0))],
        )

    a1 = _act(20.0)
    a2 = _act(50.0)
    a3 = _act(20.0)  # oscillates and duplicates round 1

    mem.record_round(1, a1, _make_ensemble_report([], rmsf=1.0, pass_rate=0.9))
    assert mem.has_seen_action(a1)
    assert not mem.has_seen_action(a2)

    mem.record_round(2, a2, _make_ensemble_report([], rmsf=1.05, pass_rate=0.85))
    mem.record_round(3, a3, _make_ensemble_report([], rmsf=1.02, pass_rate=0.85))

    warns = mem.detect_warnings()
    assert any("duplicate_action" in w for w in warns)
    assert any("alpha_oscillation" in w for w in warns)
    assert any("stagnation" in w for w in warns)

    md = mem.to_markdown()
    assert "Working Memory Trajectory" in md and "Trajectory Alerts" in md

    save_p = tmp_path / "memory.json"
    mem.save(save_p)
    loaded = WorkingMemory.load(save_p)
    assert len(loaded.rounds) == 3
    assert loaded.target_id == "TEST_KINASE"


def test_case_base_retrieval_and_context_assembler(tmp_path: Path):
    cb = CaseBase(include_seeds=True)

    # Hinge anatomy should recall Q27686_pyruvate_kinase_hinge as Top-1
    hinge_recalled = cb.retrieve(_make_hinge_anatomy(), top_k=2)
    assert hinge_recalled[0][0].case_id == "Q27686_pyruvate_kinase_hinge"
    assert hinge_recalled[0][1] > 0.85

    # Buried pocket complex should recall local_gating_loop_coreshell as Top-1 (no specialized CV leak)
    cryptic_recalled = cb.retrieve(_make_buried_pocket_anatomy(), top_k=2)
    assert cryptic_recalled[0][0].case_id == "local_gating_loop_coreshell"

    # Persistence round-trip
    cb.add_case(
        CaseEntry(
            case_id="custom_case_1",
            protein_name="Custom test",
            fingerprint=CaseFingerprint.from_anatomy(_make_hinge_anatomy()),
            effective_strategy={"alpha": 45.0},
            outcome_summary="Worked well.",
        )
    )
    cb_path = tmp_path / "cases.json"
    cb.save(cb_path)
    cb_loaded = CaseBase.load(cb_path)
    assert len(cb_loaded.cases) == len(cb.cases)

    # Full ContextAssembler check
    assembler = ContextAssembler(case_base=cb)
    mem = WorkingMemory(target_id="TEST_KINASE")
    ens = _make_ensemble_report(flags=[], rmsf=2.8, pass_rate=0.92, spearman=0.95)
    bundle = assembler.build_context(
        anatomy=_make_hinge_anatomy(),
        ensemble=ens,
        working_memory=mem,
        top_k_cases=2,
        include_plugin_index=True,
    )
    md = bundle.to_markdown()
    assert "Static & Dynamic Anatomy Report" in md
    assert "Ensemble Diagnostic Report" in md
    assert "Matched Playbook Rules" in md
    assert "Recalled Historical Cases" in md
    assert "Available External Scientific Plugins" in md
    d = bundle.to_dict()
    assert d["motion_class"] == "domain_hinge"
    assert len(d["external_plugins"]) == 5


def test_case_base_auto_distillation_and_prefix_exclusion(tmp_path: Path):
    anat = _make_buried_pocket_anatomy()
    anat.target_id = "P62593"
    act = SamplingAction(
        rationale=Rationale(
            diagnosis="Buried pocket.",
            hypothesis="Opening lid-wall caliper opens cavity cleanly.",
            expected_effect="Monotonic cavity breathing.",
        ),
        steering=SteeringConfig(mode="hybrid", alpha=30.0, num_sampling_steps=40, tstart=40, tstop=4),
        cvs=[CVSpec(name="rmsd_ss", cv_type="rmsd", potential=PotentialFormSpec(kind="harmonic", beta=2.0))],
        beta_values=[-1.5, 1.5],
    )
    # Failing gate (low pass rate) -> None
    ens_bad = _make_ensemble_report(flags=["low_physical_pass_rate"], rmsf=1.2, pass_rate=0.5)
    assert distill_case_from_round(anat, act, ens_bad) is None

    # Passing gate -> distilled CaseEntry
    ens_good = _make_ensemble_report(flags=[], rmsf=0.9, pass_rate=0.95, spearman=0.92)
    entry = distill_case_from_round(anat, act, ens_good)
    assert entry is not None
    assert entry.case_id == "P62593_rmsd"

    cb_path = tmp_path / "case_base.json"
    cb = CaseBase.load_or_create(cb_path, include_seeds=True)
    cb.add_case(entry)
    cb.save(cb_path)

    # Reload via load_or_create and verify zero self-leakage for variant target ID P62593_aff
    cb2 = CaseBase.load_or_create(cb_path, include_seeds=True)
    anat_variant = _make_buried_pocket_anatomy()
    anat_variant.target_id = "P62593_aff"
    recalled = cb2.retrieve(anat_variant, top_k=5, exclude_target_id=anat_variant.target_id)
    assert all("P62593" not in c.case_id for c, _ in recalled)

    # WorkingMemory renders Relay Candidate Structures when best_cifs_by_beta is provided
    mem = WorkingMemory(target_id="P62593")
    mem.record_round(
        1,
        act,
        ens_good,
        best_cifs_by_beta={"-1.5": "/tmp/b_neg.cif", "1.5": "/tmp/b_pos.cif"},
    )
    md = mem.to_markdown()
    assert "Relay Candidate Structures" in md
    assert "/tmp/b_neg.cif" in md and "/tmp/b_pos.cif" in md
