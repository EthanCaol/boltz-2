"""Command-line interface for Boltz-2 ConforMix guided sampling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import click
import yaml

from engine.config import CVSpec, PotentialFormSpec, SteeringConfig
from engine.cv import RMSDCollectiveVariable, build_potential_from_specs
from engine.runner import Boltz2GuidedRunner


def _parse_betas(betas_str: str) -> list[float]:
    return [float(x.strip()) for x in betas_str.split(",") if x.strip()]


@click.command()
@click.argument("data", type=click.Path(exists=True))
@click.option(
    "--out_dir",
    type=click.Path(),
    default="./boltz_guided_results",
    show_default=True,
    help="Output directory for processed inputs, structures, and metadata.",
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True),
    default=None,
    help="Optional YAML/JSON config file containing `steering` and/or `cvs` specs.",
)
@click.option(
    "--mode",
    type=click.Choice(["tds_backprop", "direct_x0", "hybrid"]),
    default=None,
    help="Guided sampling mode (overrides config file).",
)
@click.option(
    "--betas",
    type=str,
    default="0.0,2.0,4.0",
    show_default=True,
    help="Comma-separated harmonic RMSD targets (Angstroms) for beta sweep when no custom `cvs` config is provided.",
)
@click.option("--alpha", type=float, default=None, help="Primary guidance strength.")
@click.option("--num_particles", type=int, default=None, help="Number of SMC particles P.")
@click.option("--sampling_steps", type=int, default=None, help="Number of diffusion steps T.")
@click.option("--step_scale", type=float, default=None, help="Reverse diffusion step scale.")
@click.option("--tstart", type=int, default=None, help="Guidance start reverse step.")
@click.option("--tstop", type=int, default=None, help="Guidance stop reverse step.")
@click.option("--micro_batch_size", type=int, default=None, help="Micro-batch size for VRAM control.")
@click.option("--recycling_steps", type=int, default=3, show_default=True, help="Trunk recycling steps.")
@click.option("--ref_cif", type=click.Path(exists=True), default=None, help="Optional reference mmCIF/PDB.")
@click.option("--structured_only/--all_protein_atoms", default=True, show_default=True)
@click.option("--use_msa_server", is_flag=True, default=False)
@click.option("--no_kernels", is_flag=True, default=False)
@click.option("--checkpoint", type=click.Path(exists=True), default=None)
@click.option("--cache", type=click.Path(), default=None)
@click.option("--output_format", type=click.Choice(["mmcif", "pdb"]), default="mmcif", show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
def main(
    data: str,
    out_dir: str,
    config_path: Optional[str],
    mode: Optional[str],
    betas: str,
    alpha: Optional[float],
    num_particles: Optional[int],
    sampling_steps: Optional[int],
    step_scale: Optional[float],
    tstart: Optional[int],
    tstop: Optional[int],
    micro_batch_size: Optional[int],
    recycling_steps: int,
    ref_cif: Optional[str],
    structured_only: bool,
    use_msa_server: bool,
    no_kernels: bool,
    checkpoint: Optional[str],
    cache: Optional[str],
    output_format: str,
    seed: Optional[int],
) -> None:
    """Run Boltz-2 ConforMix guided sampling on a single protein / complex input."""
    raw_cfg: dict = {}
    if config_path is not None:
        p = Path(config_path)
        text = p.read_text(encoding="utf-8")
        raw_cfg = (yaml.safe_load(text) or {}) if p.suffix.lower() in (".yaml", ".yml") else json.loads(text)

    steering_dict = dict(raw_cfg.get("steering", raw_cfg if "mode" in raw_cfg else {}))
    cfg = SteeringConfig.from_dict(steering_dict) if steering_dict else SteeringConfig()

    # Apply CLI overrides
    if mode is not None:
        cfg.mode = mode  # type: ignore[assignment]
    if alpha is not None:
        cfg.alpha = alpha
    if num_particles is not None:
        cfg.num_particles = num_particles
    if sampling_steps is not None:
        cfg.num_sampling_steps = sampling_steps
        if tstart is None and cfg.tstart > sampling_steps:
            cfg.tstart = sampling_steps
        if tstop is None and cfg.tstop >= sampling_steps:
            cfg.tstop = max(0, sampling_steps // 10)
    if step_scale is not None:
        cfg.step_scale = step_scale
    if tstart is not None:
        cfg.tstart = tstart
    if tstop is not None:
        cfg.tstop = tstop
    if micro_batch_size is not None:
        cfg.micro_batch_size = micro_batch_size
    if seed is not None:
        cfg.seed = seed

    out_root = Path(out_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)

    runner = Boltz2GuidedRunner(
        checkpoint_path=checkpoint,
        cache_dir=cache,
        use_kernels=not no_kernels,
        recycling_steps=recycling_steps,
    )

    click.echo(f"[engine] Preparing inputs from {data}...")
    batch, processed = runner.prepare_inputs(
        data_path=data,
        work_dir=out_root,
        use_msa_server=use_msa_server,
    )

    click.echo("[engine] Computing trunk + diffusion conditioning cache...")
    cache_obj, ctx, ref_result = runner.prepare_target(
        batch=batch,
        processed=processed,
        recycling_steps=recycling_steps,
        ref_cif_path=ref_cif,
        generate_reference=(ref_cif is None),
        ref_sampling_steps=cfg.num_sampling_steps,
        ref_seed=cfg.seed,
        offload_trunk_to_cpu=cfg.offload_trunk_to_cpu,
    )

    if ref_result is not None:
        runner.save_results(
            ref_result,
            cache_obj,
            out_dir=out_root / "guided",
            tag="reference",
            output_format=output_format,  # type: ignore[arg-type]
        )

    cv_specs_raw = raw_cfg.get("cvs")
    if cv_specs_raw:
        specs = [CVSpec.from_dict(item) for item in cv_specs_raw]
        potential = build_potential_from_specs(specs)
        click.echo(f"[engine] Sampling with {len(specs)} configured CV(s) in mode={cfg.mode}...")
        res = runner.sample_with_cv(cache=cache_obj, ctx=ctx, potential=potential, config=cfg)
        saved = runner.save_results(
            res,
            cache_obj,
            out_dir=out_root / "guided",
            tag="custom_cv",
            output_format=output_format,  # type: ignore[arg-type]
        )
        click.echo(f"[engine] Saved custom CV results to {saved}")
    else:
        beta_list = _parse_betas(betas)
        cv = RMSDCollectiveVariable(name="rmsd_ss", structured_only=structured_only)
        click.echo(
            f"[engine] Sweeping beta={beta_list} in mode={cfg.mode} "
            f"(P={cfg.num_particles}, T={cfg.num_sampling_steps}, alpha={cfg.alpha})..."
        )
        sweep_results = runner.sweep_betas(
            cache=cache_obj,
            ctx=ctx,
            cv=cv,
            beta_values=beta_list,
            config=cfg,
        )
        summary_all = {}
        for beta_val, res in sweep_results.items():
            tag = f"beta_{beta_val:.2f}".replace(".", "p")
            runner.save_results(
                res,
                cache_obj,
                out_dir=out_root / "guided",
                tag=tag,
                output_format=output_format,  # type: ignore[arg-type]
            )
            rmsd_vals = res.cv_values.get("rmsd_ss", [])
            summary_all[str(beta_val)] = {
                "mean_rmsd": float(rmsd_vals.mean()) if len(rmsd_vals) > 0 else None,
                "pass_rate": res.filter_report.get("pass_rate"),
                "peak_vram_mb": res.metadata.get("peak_vram_mb"),
                "elapsed_sec": res.metadata.get("sampling_elapsed_sec"),
            }
        (out_root / "guided" / "sweep_summary.json").write_text(
            json.dumps(summary_all, indent=2), encoding="utf-8"
        )
        click.echo(f"[engine] Sweep summary:\n{json.dumps(summary_all, indent=2)}")


if __name__ == "__main__":
    main()
