"""Unit tests for custom_cvs/ store and agent/ orchestration + self-healing retry loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from actions.schema import CustomCVPluginSpec, Rationale
from agent.config import AgentLoopConfig, LLMConfig
from agent.llm_client import LLMResponse, _extract_json_object, _is_loopback_url
from agent.orchestrator import AdaptiveSamplingAgent
from custom_cvs.store import CustomCVStore
from engine.config import PotentialFormSpec, SamplingResult
from engine.context import build_protein_context
from engine.runner import TrunkCache
from perception.anatomy import analyze_static_anatomy
from tests.engine.test_cv_and_context import _make_synthetic_protein_ligand_feats


def test_custom_cv_store_save_list_reload(tmp_path: Path):
    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=14, n_lig_atoms=3, pad_atoms=4)
    ctx = build_protein_context(feats, ref_coords=ref_coords, lining_cutoff=6.0)

    store = CustomCVStore(root_dir=tmp_path / "custom_cvs")
    code = """
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    ca = ctx.ca_idx.to(dev)
    diff = coords[:, ca[-1], :] - coords[:, ca[0], :]
    return torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)
"""
    spec = CustomCVPluginSpec(
        name="terminal_span",
        description="End-to-end C-alpha span.",
        source_code=code,
        potential=PotentialFormSpec(kind="harmonic", beta=15.0),
    )
    rat = Rationale(
        diagnosis="Compact initial conformation.",
        hypothesis="Extending end-to-end span opens the fold.",
        expected_effect="Span reaches 15 A.",
    )
    rec = store.save_cv(
        target_id="TEST_PROT",
        round_idx=1,
        spec=spec,
        rationale=rat,
        model="group/deepseek-flash",
        beta_values=[12.0, 15.0],
        validation_report={"ref_cv_value": 10.5, "grad_norm": 1.4},
    )
    assert Path(rec.file_path).exists()
    listed = store.list_cvs("TEST_PROT")
    assert len(listed) == 1
    assert listed[0].cv_name == "terminal_span"

    wrapper, val_rep = store.load_and_compile(rec.file_path, ctx=ctx)
    assert val_rep["grad_norm"] > 0.0
    assert "ref_cv_value" in val_rep
    assert wrapper.name == "round_01_terminal_span"

    store.update_outcome("TEST_PROT", 1, "terminal_span", {"pass_rate": 0.95})
    assert store.list_cvs("TEST_PROT")[0].outcome_metrics["pass_rate"] == 0.95


def test_llm_client_helpers():
    assert _is_loopback_url("http://127.0.0.1:3425/v1")
    assert _is_loopback_url("http://localhost:8000/v1")
    assert not _is_loopback_url("https://api.deepseek.com/v1")

    parsed = _extract_json_object('Here is the JSON:\n```json\n{"stop": false, "a": 1}\n```')
    assert parsed == {"stop": False, "a": 1}


class _StubLLMClient:
    """Deterministic stub client simulating: (1) sandbox error -> self-repair, (2) stop."""

    def __init__(self) -> None:
        self.calls: list[list[dict[str, Any]]] = []
        self._responses = [
            # Attempt 1 (Round 1): intentionally bad code with forbidden `import os`
            {
                "rationale": {
                    "diagnosis": "Pocket appears compact in initial default prediction.",
                    "hypothesis": "A custom distance CV will probe pocket opening.",
                    "expected_effect": "Pocket span increases smoothly.",
                },
                "steering": {
                    "mode": "hybrid",
                    "num_sampling_steps": 10,
                    "num_particles": 2,
                    "alpha": 10.0,
                    "tstart": 10,
                    "tstop": 1,
                    "fk_ll_weight": 0.0,
                },
                "cvs": [],
                "custom_cv": {
                    "name": "bad_import_cv",
                    "description": "Should be rejected by AST sandbox.",
                    "source_code": "import os\ndef custom_cv(coords, ref_coords, ctx):\n    return coords.sum((-1,-2))",
                    "potential": {"kind": "harmonic", "beta": 1.0},
                },
                "beta_values": [1.0, 2.0],
            },
            # Attempt 2 (Round 1 retry): fixed pure-PyTorch relative pocket-ligand CV
            {
                "rationale": {
                    "diagnosis": "Pocket appears compact in initial default prediction.",
                    "hypothesis": "Relative pocket CB spread around ligand opens the pocket cleanly.",
                    "expected_effect": "Relative spread reaches +1.0 to +2.0 A with clean geometry.",
                },
                "steering": {
                    "mode": "hybrid",
                    "num_sampling_steps": 10,
                    "num_particles": 2,
                    "alpha": 10.0,
                    "tstart": 10,
                    "tstop": 1,
                    "fk_ll_weight": 0.0,
                },
                "cvs": [],
                "custom_cv": {
                    "name": "delta_pocket_spread",
                    "description": "Signed change in mean distance of lining CBs to ligand COM.",
                    "source_code": (
                        "def custom_cv(coords, ref_coords, ctx):\n"
                        "    dev = coords.device\n"
                        "    lin = ctx.lining_idx.to(dev)\n"
                        "    lig = ctx.lig_idx.to(dev)\n"
                        "    def _spread(x):\n"
                        "        c = x[:, lig, :].mean(dim=-2, keepdim=True)\n"
                        "        d = torch.sqrt(((x[:, lin, :] - c) ** 2).sum(dim=-1) + 1e-8)\n"
                        "        return d.mean(dim=-1)\n"
                        "    with torch.no_grad():\n"
                        "        ref_v = _spread(ref_coords.to(dev).unsqueeze(0))\n"
                        "    return _spread(coords) - ref_v\n"
                    ),
                    "potential": {"kind": "harmonic", "beta": 1.0},
                },
                "beta_values": [0.5, 1.5],
            },
            # Round 2: LLM decides to stop
            {
                "rationale": {
                    "diagnosis": "Round 1 achieved target spread with 100% pass rate.",
                    "hypothesis": "Conformational transition is well sampled.",
                    "expected_effect": "Stop cleanly.",
                },
                "stop": True,
                "stop_reason": "Pocket remodeled cleanly with high physical pass rate.",
            },
        ]

    def propose_action(
        self,
        messages: list[dict[str, Any]],
        action_schema: dict[str, Any],  # noqa: ARG002
    ) -> LLMResponse:
        self.calls.append(messages)
        idx = len(self.calls) - 1
        return LLMResponse(
            parsed_action=self._responses[idx],
            model="stub/deepseek-flash",
            usage={"total_tokens": 100},
        )


class _StubRunner:
    """Fast CPU mock runner exercising ActionExecutor + AdaptiveSamplingAgent without GPU."""

    def __init__(self) -> None:
        self.rebuilt_methods: list[str] = []

    def rebuild_trunk_for_method(
        self,
        cache: TrunkCache,
        method: str,
        offload_trunk_to_cpu: bool = True,  # noqa: ARG002
        ref_coords=None,  # noqa: ARG002
    ) -> TrunkCache:
        m = method.strip().lower()
        self.rebuilt_methods.append(m)
        return TrunkCache(
            target_id=cache.target_id,
            feats=cache.feats,
            s=cache.s,
            z=cache.z,
            s_inputs=cache.s_inputs,
            pdistogram=cache.pdistogram,
            diffusion_conditioning=cache.diffusion_conditioning,
            ref_plddt=torch.full((14,), 0.80) if m in ("solution nmr", "md") else cache.ref_plddt,
            method=m,
        )

    def sample_with_cv(
        self,
        cache: TrunkCache,  # noqa: ARG002
        ctx,
        potential,
        config,
        compute_confidence: bool = False,  # noqa: ARG002
        filter_config=None,  # noqa: ARG002
    ) -> SamplingResult:
        P = config.num_particles
        base = ctx.ref_coords.detach().float()
        g = torch.Generator().manual_seed(config.seed or 0)
        coords = base.unsqueeze(0).repeat(P, 1, 1) + 0.25 * torch.randn(
            (P, base.shape[0], 3), generator=g
        )
        cv_vals = {}
        if potential is not None:
            with torch.no_grad():
                raw = potential.compute_cv_values(coords, ctx, ref_coords=ctx.ref_coords)
                cv_vals = {k: v.cpu().numpy() for k, v in raw.items()}
        return SamplingResult(
            coords=coords,
            cv_values=cv_vals,
            filter_report={
                "pass_rate": 1.0,
                "clash_rate": 0.0,
                "break_rate": 0.0,
                "plddt_drop_rate": 0.0,
            },
            traces={"ess_trace": np.array([float(P), float(P)]), "resample_steps": np.array([])},
            metadata={"sampling_elapsed_sec": 0.01, "peak_vram_mb": 0.0},
        )

    def score_confidence(self, cache, coords, offload_after: bool = False):  # noqa: ARG002
        P = coords.shape[0]
        return {
            "plddt": torch.full((P, 14), 0.92),
            "complex_plddt": torch.linspace(0.88, 0.94, P),
            "iptm": torch.full((P,), 0.88),
        }

    def score_affinity_for_cache(
        self,
        cache,  # noqa: ARG002
        coords_list,
        work_dir,  # noqa: ARG002
        **kwargs,  # noqa: ARG002
    ) -> list[dict[str, float]]:
        return [
            {
                "affinity_probability_binary": round(0.50 + 0.08 * i, 4),
                "affinity_pred_value": round(-0.40 - 0.25 * i, 4),
            }
            for i in range(len(coords_list))
        ]

    def _set_stage_residency(self, stage: str) -> None:  # noqa: ARG002
        pass


def test_agent_closed_loop_with_sandbox_self_repair(tmp_path: Path):
    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=14, n_lig_atoms=3, pad_atoms=4)
    ctx = build_protein_context(feats, ref_coords=ref_coords, lining_cutoff=6.0)
    anatomy, anm_res = analyze_static_anatomy(ctx, target_id="MOCK_P19491", enrich_ctx=True)

    cache = TrunkCache(
        target_id="MOCK_P19491",
        feats=feats,
        s=torch.zeros(1),
        z=torch.zeros(1),
        s_inputs=torch.zeros(1),
        pdistogram=torch.zeros(1),
        diffusion_conditioning={},
    )

    stub_llm = _StubLLMClient()
    agent = AdaptiveSamplingAgent(
        runner=_StubRunner(),  # type: ignore[arg-type]
        llm_client=stub_llm,  # type: ignore[arg-type]
        loop_config=AgentLoopConfig(
            max_rounds=3,
            max_retries_per_round=2,
            compute_confidence=False,
            save_cifs=False,
            custom_cv_root=str(tmp_path / "custom_cvs"),
            case_base_path=str(tmp_path / "case_base.json"),
        ),
    )

    res = agent.run_on_prepared_target(
        cache=cache,
        ctx=ctx,
        anatomy=anatomy,
        anm_result=anm_res,
        out_dir=tmp_path / "run_out",
        target_id="MOCK_P19491",
    )

    # Round 1 had 1 retry (rejected import os -> repaired), Round 2 stopped cleanly
    assert len(res.rounds) == 2
    assert res.rounds[0].retries_used == 1
    assert res.rounds[0].cv_names == ["delta_pocket_spread"]
    assert res.rounds[0].custom_cv_file is not None
    assert Path(res.rounds[0].custom_cv_file).exists()
    assert res.rounds[0].coords_npz_path is not None
    assert Path(res.rounds[0].coords_npz_path).exists()
    assert res.rounds[1].stopped is True
    assert len(res.designed_cvs) == 1
    assert Path(res.working_memory_path).exists()
    assert Path(res.summary_path).exists()


def test_agent_closed_loop_with_affinity_scoring(tmp_path: Path):
    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=14, n_lig_atoms=3, pad_atoms=4)
    ctx = build_protein_context(feats, ref_coords=ref_coords, lining_cutoff=6.0)
    anatomy, anm_res = analyze_static_anatomy(ctx, target_id="MOCK_AFF", enrich_ctx=True)

    cache = TrunkCache(
        target_id="MOCK_AFF",
        feats=feats,
        s=torch.zeros(1),
        z=torch.zeros(1),
        s_inputs=torch.zeros(1),
        pdistogram=torch.zeros(1),
        diffusion_conditioning={},
    )

    stub_llm = _StubLLMClient()
    agent = AdaptiveSamplingAgent(
        runner=_StubRunner(),  # type: ignore[arg-type]
        llm_client=stub_llm,  # type: ignore[arg-type]
        loop_config=AgentLoopConfig(
            max_rounds=2,
            max_retries_per_round=2,
            compute_confidence=True,
            enable_affinity_scoring=True,
            save_cifs=False,
            custom_cv_root=str(tmp_path / "custom_cvs"),
            case_base_path=str(tmp_path / "case_base_aff.json"),
        ),
    )

    out_dir = tmp_path / "run_aff"
    res = agent.run_on_prepared_target(
        cache=cache,
        ctx=ctx,
        anatomy=anatomy,
        anm_result=anm_res,
        out_dir=out_dir,
        target_id="MOCK_AFF",
    )

    assert res.static_anatomy.affinity_baseline is not None
    assert "affinity_probability_binary" in res.static_anatomy.affinity_baseline
    assert res.rounds[0].affinity_by_beta is not None
    assert set(res.rounds[0].affinity_by_beta.keys()) == {"0.5", "1.5"}
    assert (out_dir / "round_01" / "affinity_by_beta.json").exists()
    rep_md = (out_dir / "round_01" / "ensemble_report.md").read_text(encoding="utf-8")
    assert "Aff Prob" in rep_md and "Aff Val" in rep_md
    # Round 2 prompt should receive the affinity-enriched report from Round 1
    assert "Aff Prob" in stub_llm.calls[-1][-1]["content"]


def test_action_executor_dynamic_method_switch_and_cache(tmp_path: Path):
    from actions.executor import ActionExecutor
    from actions.schema import BoltzNativeKnobs, SamplingAction
    from engine.config import CVSpec, SteeringConfig

    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=14, n_lig_atoms=3, pad_atoms=4)
    ctx = build_protein_context(feats, ref_coords=ref_coords, lining_cutoff=6.0)
    cache = TrunkCache(
        target_id="MOCK_METHOD",
        feats=feats,
        s=torch.zeros(1),
        z=torch.zeros(1),
        s_inputs=torch.zeros(1),
        pdistogram=torch.zeros(1),
        diffusion_conditioning={},
        method="x-ray diffraction",
    )
    runner = _StubRunner()
    executor = ActionExecutor(
        runner=runner,  # type: ignore[arg-type]
        out_root=tmp_path / "exec_method",
        compute_confidence=False,
        save_cifs=False,
    )

    def _make_act(method: str | None) -> SamplingAction:
        return SamplingAction(
            rationale=Rationale(
                diagnosis="High-pLDDT rigid X-ray basin.",
                hypothesis="Switch conditioning to NMR prior.",
                expected_effect="Soften conformational barrier.",
            ),
            steering=SteeringConfig(mode="tds_backprop", alpha=10.0, num_sampling_steps=10, num_particles=2, tstart=10, tstop=1),
            cvs=[CVSpec(name="rmsd_ss", cv_type="rmsd", potential=PotentialFormSpec(kind="harmonic", beta=1.5))],
            native_knobs=BoltzNativeKnobs(method=method),
        )

    # Round 1: switch to solution nmr -> rebuild called once
    executor.execute(1, _make_act("solution nmr"), cache=cache, ctx=ctx)
    assert runner.rebuilt_methods == ["solution nmr"]
    # Round 2: reuse solution nmr -> cached, no second rebuild
    executor.execute(2, _make_act("solution nmr"), cache=cache, ctx=ctx)
    assert runner.rebuilt_methods == ["solution nmr"]
    # Round 3: switch to md -> rebuild called once more
    executor.execute(3, _make_act("md"), cache=cache, ctx=ctx)
    assert runner.rebuilt_methods == ["solution nmr", "md"]
