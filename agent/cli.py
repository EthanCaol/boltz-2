"""Command-line interface for running the Boltz-2 LLM Adaptive Sampling Agent."""

from __future__ import annotations

import json
from typing import Optional

import click

from agent.config import AgentLoopConfig, LLMConfig
from agent.orchestrator import AdaptiveSamplingAgent
from engine.runner import Boltz2GuidedRunner


@click.command()
@click.argument("data", type=click.Path(exists=True))
@click.option("--target_id", type=str, default=None, help="Target protein identifier (e.g. P19491).")
@click.option("--out_dir", type=click.Path(), default="./agent_runs/run", show_default=True)
@click.option("--custom_cv_root", type=click.Path(), default="custom_cvs", show_default=True)
@click.option("--base_url", type=str, default="http://127.0.0.1:3425/v1", show_default=True)
@click.option("--api_key", type=str, default="magpie", show_default=True)
@click.option("--model", type=str, default="group/deepseek-flash", show_default=True)
@click.option("--reasoning_effort", type=str, default="high", show_default=True)
@click.option("--max_rounds", type=int, default=3, show_default=True)
@click.option("--sampling_steps", type=int, default=50, show_default=True)
@click.option("--num_particles", type=int, default=5, show_default=True)
@click.option("--micro_batch_size", type=int, default=2, show_default=True)
@click.option("--recycling_steps", type=int, default=3, show_default=True)
@click.option("--use_msa_server", is_flag=True, default=False)
@click.option("--score_affinity", is_flag=True, default=False, help="Enable serial boltz2_aff.ckpt affinity scoring per beta on protein-ligand complexes.")
@click.option("--affinity_sampling_steps", type=int, default=200, show_default=True)
@click.option("--affinity_diffusion_samples", type=int, default=3, show_default=True)
@click.option("--no_kernels", is_flag=True, default=False)
@click.option("--seed", type=int, default=42, show_default=True)
def main(
    data: str,
    target_id: Optional[str],
    out_dir: str,
    custom_cv_root: str,
    base_url: str,
    api_key: str,
    model: str,
    reasoning_effort: Optional[str],
    max_rounds: int,
    sampling_steps: int,
    num_particles: int,
    micro_batch_size: int,
    recycling_steps: int,
    use_msa_server: bool,
    score_affinity: bool,
    affinity_sampling_steps: int,
    affinity_diffusion_samples: int,
    no_kernels: bool,
    seed: int,
) -> None:
    """Run the zero-leakage LLM adaptive conformational sampling agent on a single protein."""
    llm_cfg = LLMConfig(
        base_url=base_url,
        api_key=api_key,
        model=model,
        reasoning_effort=reasoning_effort if reasoning_effort and reasoning_effort.lower() != "none" else None,
    )
    loop_cfg = AgentLoopConfig(
        max_rounds=max_rounds,
        default_sampling_steps=sampling_steps,
        default_num_particles=num_particles,
        default_micro_batch_size=micro_batch_size,
        enable_affinity_scoring=score_affinity,
        affinity_sampling_steps=affinity_sampling_steps,
        affinity_diffusion_samples=affinity_diffusion_samples,
        custom_cv_root=custom_cv_root,
        seed=seed,
    )

    runner = Boltz2GuidedRunner(
        use_kernels=not no_kernels,
        recycling_steps=recycling_steps,
    )
    agent = AdaptiveSamplingAgent(
        runner=runner,
        llm_config=llm_cfg,
        loop_config=loop_cfg,
    )
    result = agent.run(
        data_path=data,
        out_dir=out_dir,
        target_id=target_id,
        use_msa_server=use_msa_server,
        recycling_steps=recycling_steps,
        ref_sampling_steps=sampling_steps,
    )
    click.echo("\n[agent] Completed run summary:")
    click.echo(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
