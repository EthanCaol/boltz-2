"""Restricted AST-audited sandbox for compiling & validating Agent-generated custom_cv plugins."""

from __future__ import annotations

import ast
import math
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from engine.alignment import differentiable_rigid_align
from engine.context import ProteinContext
from engine.cv import CustomCVFn, CustomCVWrapper

_FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "object",
        "super",
        "memoryview",
        "os",
        "sys",
        "subprocess",
        "shutil",
        "pathlib",
        "socket",
        "urllib",
        "requests",
        "pickle",
        "ctypes",
    }
)

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "round": round,
    "sorted": sorted,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "ValueError": ValueError,
    "RuntimeError": RuntimeError,
}


class SandboxSecurityError(ValueError):
    """Raised when Agent-provided custom_cv code violates AST safety rules."""


def audit_custom_cv_ast(source_code: str) -> ast.Module:
    """Parse and strictly audit ``source_code`` before compilation."""
    try:
        tree = ast.parse(source_code, mode="exec")
    except SyntaxError as exc:
        msg = f"Syntax error in custom_cv source_code: {exc}"
        raise SandboxSecurityError(msg) from exc

    found_custom_cv = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            msg = "Imports are forbidden inside custom_cv sandbox (use pre-injected `torch`, `F`, `math`, `differentiable_rigid_align`)."
            raise SandboxSecurityError(msg)
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            msg = f"Forbidden identifier `{node.id}` in custom_cv sandbox."
            raise SandboxSecurityError(msg)
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("__") or node.attr in _FORBIDDEN_NAMES
        ):
            msg = f"Forbidden attribute access `.{node.attr}` in custom_cv sandbox."
            raise SandboxSecurityError(msg)
        if isinstance(node, ast.FunctionDef) and node.name == "custom_cv":
            if len(node.args.args) != 3:
                msg = (
                    f"`custom_cv` must accept exactly 3 positional arguments "
                    f"(coords, ref_coords, ctx), got {len(node.args.args)}."
                )
                raise SandboxSecurityError(msg)
            found_custom_cv = True

    if not found_custom_cv:
        msg = "custom_cv source_code must define `def custom_cv(coords, ref_coords, ctx):`."
        raise SandboxSecurityError(msg)

    return tree


def compile_custom_cv(
    source_code: str,
    name: str = "custom_cv",
    max_step_ms: float = 500.0,
) -> CustomCVWrapper:
    """Audit and compile ``source_code`` into a ``CustomCVWrapper`` inside a restricted namespace."""
    tree = audit_custom_cv_ast(source_code)
    code_obj = compile(tree, filename=f"<custom_cv:{name}>", mode="exec")

    sandbox_globals: dict[str, Any] = {
        "__builtins__": dict(_SAFE_BUILTINS),
        "torch": torch,
        "F": F,
        "math": math,
        "Tensor": Tensor,
        "ProteinContext": ProteinContext,
        "differentiable_rigid_align": differentiable_rigid_align,
    }
    sandbox_locals: dict[str, Any] = {}
    exec(code_obj, sandbox_globals, sandbox_locals)  # noqa: S102

    fn = sandbox_locals.get("custom_cv")
    if not callable(fn):
        msg = "Compiled custom_cv object is not callable."
        raise SandboxSecurityError(msg)

    typed_fn: CustomCVFn = fn
    return CustomCVWrapper(name=name, fn=typed_fn, max_step_ms=max_step_ms)


def compile_and_validate_custom_cv(
    source_code: str,
    ctx: ProteinContext,
    name: str = "custom_cv",
    sample_coords: Optional[Tensor] = None,
    max_step_ms: float = 500.0,
) -> tuple[CustomCVWrapper, dict[str, Any]]:
    """Compile custom_cv in the sandbox and immediately execute shape/grad/latency self-check."""
    wrapper = compile_custom_cv(source_code=source_code, name=name, max_step_ms=max_step_ms)
    if sample_coords is None:
        if ctx.ref_coords is not None:
            base = ctx.ref_coords.detach().float()
            sample_coords = torch.stack([base + 0.1 * torch.randn_like(base) for _ in range(2)], dim=0)
        else:
            sample_coords = torch.randn((2, ctx.num_atoms, 3), device=ctx.device, dtype=torch.float32)

    report = wrapper.validate(sample_coords=sample_coords, ref_coords=ctx.ref_coords, ctx=ctx)
    return wrapper, report
