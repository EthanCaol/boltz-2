"""Unit tests for actions/ ([Output]): schema, validator, AST sandbox, and action compilation."""

from __future__ import annotations

import pytest
import torch

from actions.executor import compile_action
from actions.sandbox import SandboxSecurityError, audit_custom_cv_ast, compile_and_validate_custom_cv
from actions.schema import (
    BoltzNativeKnobs,
    CustomCVPluginSpec,
    Rationale,
    SamplingAction,
    get_action_json_schema,
)
from actions.validator import validate_action
from engine.config import CVSpec, PotentialFormSpec, SteeringConfig
from engine.context import build_protein_context
from perception.anatomy import analyze_static_anatomy
from tests.engine.test_cv_and_context import _make_synthetic_protein_ligand_feats


def test_action_json_roundtrip_and_schema():
    schema = get_action_json_schema()
    assert schema["title"] == "SamplingAction"
    assert "rationale" in schema["required"]

    action = SamplingAction(
        rationale=Rationale(
            diagnosis="Default prediction is in apo-closed state with buried pocket.",
            hypothesis="Pushing pocket lining Rg and reducing contacts will open the cryptic pocket.",
            expected_effect="Lining Rg increases by +1.5 A with pass_rate >= 0.8.",
        ),
        steering=SteeringConfig(mode="hybrid", alpha=20.0, num_sampling_steps=40, tstart=40, tstop=5),
        native_knobs=BoltzNativeKnobs(use_native_physical_potentials=True, num_gd_steps=10),
        cvs=[
            CVSpec(
                name="rmsd_ss",
                cv_type="rmsd",
                params={"structured_only": True},
                potential=PotentialFormSpec(kind="harmonic", beta=3.0),
                weight=1.0,
            )
        ],
        beta_values=[1.5, 3.0, 4.5],
    )
    raw_json = action.to_json()
    restored = SamplingAction.from_json(raw_json)
    assert restored.rationale.hypothesis == action.rationale.hypothesis
    assert restored.beta_values == [1.5, 3.0, 4.5]
    assert restored.signature() == action.signature()


def test_validator_catches_invalid_actions_and_accepts_valid():
    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=16, n_lig_atoms=4, pad_atoms=4)
    ctx = build_protein_context(feats, ref_coords=ref_coords, lining_cutoff=6.0)

    # Missing rationale & out-of-range residue ID
    bad_action = SamplingAction(
        rationale=Rationale(diagnosis="ok", hypothesis="", expected_effect=""),
        steering=SteeringConfig(mode="tds_backprop", alpha=600.0, num_sampling_steps=40, tstart=40, tstop=0),
        native_knobs=BoltzNativeKnobs(method="invalid_method_xyz"),
        cvs=[
            CVSpec(
                name="bad_rmsd",
                cv_type="rmsd",
                params={"subset_residues": [1, 2, 999]},
                potential=PotentialFormSpec(kind="flat_bottom", low=5.0, high=2.0),
            )
        ],
    )
    res_bad = validate_action(bad_action, ctx=ctx)
    assert not res_bad.valid
    assert any("rationale" in e for e in res_bad.errors)
    assert any("alpha" in e for e in res_bad.errors)
    assert any("invalid_method_xyz" in e for e in res_bad.errors)
    assert any("out-of-range" in e for e in res_bad.errors)
    assert any("flat_bottom" in e for e in res_bad.errors)

    good_action = SamplingAction(
        rationale=Rationale(
            diagnosis="Ligand sits in a compact helix pocket.",
            hypothesis="Pushing structured RMSD will explore alternative pocket geometry.",
            expected_effect="RMSD reaches 3.0 A while maintaining clash-free backbone.",
        ),
        steering=SteeringConfig(mode="hybrid", alpha=20.0, num_sampling_steps=40, tstart=40, tstop=4),
        cvs=[
            CVSpec(
                name="rmsd_ss",
                cv_type="rmsd",
                params={"structured_only": True, "subset_residues": [2, 3, 4, 5]},
                potential=PotentialFormSpec(kind="harmonic", beta=3.0),
            )
        ],
    )
    res_good = validate_action(good_action, ctx=ctx)
    assert res_good.valid, res_good.errors


def test_sandbox_blocks_unsafe_code_and_compiles_valid_anm_cv():
    # Forbidden import
    with pytest.raises(SandboxSecurityError, match="Imports are forbidden"):
        audit_custom_cv_ast("import os\ndef custom_cv(coords, ref_coords, ctx):\n    return coords.sum((-1,-2))")

    # Forbidden dunder escape
    with pytest.raises(SandboxSecurityError, match="Forbidden attribute"):
        audit_custom_cv_ast("def custom_cv(coords, ref_coords, ctx):\n    x = ().__class__.__bases__\n    return coords.sum((-1,-2))")

    # Forbidden builtin call
    with pytest.raises(SandboxSecurityError, match="Forbidden identifier"):
        audit_custom_cv_ast("def custom_cv(coords, ref_coords, ctx):\n    eval('1+1')\n    return coords.sum((-1,-2))")

    # Wrong signature
    with pytest.raises(SandboxSecurityError, match="3 positional arguments"):
        audit_custom_cv_ast("def custom_cv(coords, ref_coords):\n    return coords.sum((-1,-2))")

    # Valid custom CV projecting aligned Cα displacement onto ANM mode 1
    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=16, n_lig_atoms=4, pad_atoms=4)
    ctx = build_protein_context(feats, ref_coords=ref_coords, lining_cutoff=6.0)
    analyze_static_anatomy(ctx, target_id="ANM_CV_TEST", enrich_ctx=True)
    assert ctx.anm_modes is not None

    valid_code = """
def custom_cv(coords, ref_coords, ctx):
    aligned = differentiable_rigid_align(coords, ref_coords, align_mask=ctx.ss_mask)
    ca_disp = aligned[:, ctx.ca_idx, :] - ref_coords[ctx.ca_idx, :].unsqueeze(0)
    mode0 = ctx.anm_modes[0].to(coords.device)
    proj = (ca_disp * mode0.unsqueeze(0)).sum(dim=(-1, -2))
    return proj
"""
    wrapper, report = compile_and_validate_custom_cv(valid_code, ctx=ctx, name="anm_mode1_proj")
    assert report["shape"] == (2,)
    assert report["grad_norm"] > 0.0
    assert wrapper.name == "anm_mode1_proj"


def test_compile_action_combines_builtin_and_custom_cv():
    feats, ref_coords = _make_synthetic_protein_ligand_feats(n_prot=16, n_lig_atoms=4, pad_atoms=4)
    ctx = build_protein_context(feats, ref_coords=ref_coords, lining_cutoff=6.0)
    analyze_static_anatomy(ctx, target_id="COMPILE_TEST", enrich_ctx=True)

    custom_code = """
def custom_cv(coords, ref_coords, ctx):
    p0 = coords[:, ctx.ca_idx[0], :]
    p1 = coords[:, ctx.ca_idx[-1], :]
    return torch.sqrt(((p1 - p0) ** 2).sum(dim=-1) + 1e-8)
"""
    action = SamplingAction(
        rationale=Rationale(
            diagnosis="Need simultaneous global RMSD and end-to-end extension.",
            hypothesis="Composite CV guides extension without destroying secondary structure.",
            expected_effect="Both CVs move smoothly toward targets.",
        ),
        steering=SteeringConfig(mode="hybrid", alpha=15.0, num_sampling_steps=30, tstart=30, tstop=3),
        native_knobs=BoltzNativeKnobs(use_native_physical_potentials=True, num_gd_steps=8),
        cvs=[
            CVSpec(
                name="rmsd_ss",
                cv_type="rmsd",
                params={"structured_only": True},
                potential=PotentialFormSpec(kind="harmonic", beta=2.5),
            )
        ],
        custom_cv=CustomCVPluginSpec(
            name="e2e_dist",
            source_code=custom_code,
            potential=PotentialFormSpec(kind="linear_push", sign=1.0),
            weight=0.25,
        ),
        beta_values=[1.5, 3.0],
    )
    plan = compile_action(action, ctx=ctx)
    assert plan.potential is not None
    assert len(plan.potential.terms) == 2
    assert plan.steering_config.num_gd_steps == 8
    assert plan.custom_cv_report is not None and plan.custom_cv_report["grad_norm"] > 0.0

    # Verify compiled potential evaluates cleanly with gradients
    x = ref_coords.unsqueeze(0).repeat(2, 1, 1) + 0.2 * torch.randn(2, ctx.num_atoms, 3)
    x.requires_grad_(True)
    energy, vals = plan.potential.evaluate(x, plan.ctx_for_run, steering_t=0.8)
    assert set(vals.keys()) == {"rmsd_ss", "e2e_dist"}
    grad = torch.autograd.grad(energy.sum(), x)[0]
    assert torch.isfinite(grad).all()
