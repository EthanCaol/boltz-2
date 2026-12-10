"""Boltz2GuidedRunner: trunk caching, 16 GB VRAM offloading, beta sweeps, and output writing."""

from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import numpy as np
import torch
from torch import Tensor

from boltz.data import const
from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
from boltz.data.types import AffinityInfo, Coords, Interface, Manifest, Record, StructureV2
from boltz.data.write.writer import BoltzWriter
from boltz.main import (
    Boltz2DiffusionParams,
    BoltzProcessedInput,
    BoltzSteeringParams,
    MSAModuleArgs,
    PairformerArgsV2,
    check_inputs,
    download_boltz2,
    get_cache_path,
    process_inputs,
)
from boltz.model.models.boltz2 import Boltz2
from engine.config import PotentialFormSpec, SamplingResult, SteeringConfig
from engine.context import ProteinContext, build_protein_context
from engine.cv import CollectiveVariable, CompositePotential, WeightedCVTerm
from engine.filtering import FilterConfig, evaluate_physical_filters
from engine.sampler import GuidedAtomDiffusionSampler
from engine.schedules import ConstantSchedule


def _move_to_device(obj: Any, device: torch.device) -> Any:
    """Recursively move tensors in nested dicts/lists/tuples to ``device``."""
    if isinstance(obj, Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_to_device(v, device) for v in obj)
    return obj


@dataclass
class TrunkCache:
    """Cached single-protein Boltz-2 trunk + diffusion conditioning tensors."""

    target_id: str
    s_inputs: Tensor
    s: Tensor
    z: Tensor
    pdistogram: Tensor
    diffusion_conditioning: dict[str, Any]
    feats: dict[str, Any]
    record: Optional[Record] = None
    structure: Optional[StructureV2] = None
    processed_dir: Optional[Path] = None
    processed: Optional[BoltzProcessedInput] = None
    ref_plddt: Optional[Tensor] = None
    method: str = "x-ray diffraction"

    def to(self, device: torch.device) -> TrunkCache:
        return TrunkCache(
            target_id=self.target_id,
            s_inputs=self.s_inputs.to(device),
            s=self.s.to(device),
            z=self.z.to(device),
            pdistogram=self.pdistogram.to(device),
            diffusion_conditioning=_move_to_device(self.diffusion_conditioning, device),
            feats=_move_to_device(self.feats, device),
            record=self.record,
            structure=self.structure,
            processed_dir=self.processed_dir,
            processed=self.processed,
            ref_plddt=self.ref_plddt.to(device) if self.ref_plddt is not None else None,
            method=self.method,
        )


class Boltz2GuidedRunner:
    """High-level runner managing Boltz-2 weights, trunk caching, VRAM offloading, and writing."""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        cache_dir: Optional[str | Path] = None,
        device: str = "cuda",
        use_kernels: bool = True,
        recycling_steps: int = 3,
        step_scale: float = 1.5,
        subsample_msa: bool = True,
        num_subsampled_msa: int = 1024,
    ) -> None:
        self.cache_dir = Path(cache_dir or get_cache_path()).expanduser()
        self.checkpoint_path = (
            Path(checkpoint_path).expanduser()
            if checkpoint_path is not None
            else self.cache_dir / "boltz2_conf.ckpt"
        )
        self.device = torch.device(
            device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        )
        self.use_kernels = bool(use_kernels) and (
            self.device.type == "cuda"
            and torch.cuda.get_device_properties(self.device).major >= 8
        )
        self.recycling_steps = int(recycling_steps)
        self.step_scale = float(step_scale)
        self.subsample_msa = bool(subsample_msa)
        self.num_subsampled_msa = int(num_subsampled_msa)
        self.model: Optional[Boltz2] = None

    def load_model(self) -> Boltz2:
        """Load ``boltz2_conf.ckpt`` onto CPU, freeze weights, and return the model."""
        if self.model is not None:
            return self.model

        for key in ("CUEQ_DEFAULT_CONFIG", "CUEQ_DISABLE_AOT_TUNING"):
            os.environ[key] = os.environ.get(key, "1")

        if not self.checkpoint_path.exists():
            download_boltz2(self.cache_dir)

        diffusion_params = Boltz2DiffusionParams(step_scale=self.step_scale)
        pairformer_args = PairformerArgsV2()
        msa_args = MSAModuleArgs(
            subsample_msa=self.subsample_msa,
            num_subsampled_msa=self.num_subsampled_msa,
            use_paired_feature=True,
        )
        steering_args = BoltzSteeringParams(
            fk_steering=False,
            physical_guidance_update=False,
            contact_guidance_update=False,
        )
        predict_args = {
            "recycling_steps": self.recycling_steps,
            "sampling_steps": 200,
            "diffusion_samples": 1,
            "max_parallel_samples": 1,
            "write_confidence_summary": True,
            "write_full_pae": False,
            "write_full_pde": False,
        }

        model = Boltz2.load_from_checkpoint(
            str(self.checkpoint_path),
            strict=True,
            predict_args=predict_args,
            map_location="cpu",
            diffusion_process_args=asdict(diffusion_params),
            ema=False,
            use_kernels=self.use_kernels,
            pairformer_args=asdict(pairformer_args),
            msa_args=asdict(msa_args),
            steering_args=asdict(steering_args),
        )
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self.model = model
        return model

    def unload_model(self) -> None:
        """Release the loaded Boltz-2 model and clear CUDA cache."""
        if self.model is not None:
            self.model.to("cpu")
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _set_stage_residency(
        self,
        stage: Literal["trunk", "diffusion", "confidence", "cpu"],
    ) -> None:
        """Move only the active submodules to GPU to stay comfortably within 16 GB VRAM."""
        assert self.model is not None
        cpu = torch.device("cpu")
        gpu = self.device

        if gpu.type == "cpu":
            return

        if stage == "cpu":
            self.model.to(cpu)
            torch.cuda.empty_cache()
            return

        trunk_attrs = [
            "input_embedder",
            "s_init",
            "z_init_1",
            "z_init_2",
            "rel_pos",
            "token_bonds",
            "token_bonds_type",
            "contact_conditioning",
            "s_norm",
            "z_norm",
            "s_recycle",
            "z_recycle",
            "template_module",
            "msa_module",
            "pairformer_module",
            "distogram_module",
            "diffusion_conditioning",
            "bfactor_module",
        ]

        if stage == "trunk":
            self.model.structure_module.to(cpu)
            if hasattr(self.model, "confidence_module"):
                self.model.confidence_module.to(cpu)
            torch.cuda.empty_cache()
            for attr in trunk_attrs:
                mod = getattr(self.model, attr, None)
                if mod is not None:
                    mod.to(gpu)
        elif stage == "diffusion":
            for attr in trunk_attrs:
                mod = getattr(self.model, attr, None)
                if mod is not None:
                    mod.to(cpu)
            if hasattr(self.model, "confidence_module"):
                self.model.confidence_module.to(cpu)
            torch.cuda.empty_cache()
            self.model.structure_module.to(gpu)
        elif stage == "confidence":
            for attr in trunk_attrs:
                mod = getattr(self.model, attr, None)
                if mod is not None:
                    mod.to(cpu)
            self.model.structure_module.to(cpu)
            torch.cuda.empty_cache()
            if hasattr(self.model, "confidence_module"):
                self.model.confidence_module.to(gpu)

    def prepare_inputs(
        self,
        data_path: str | Path,
        work_dir: str | Path,
        use_msa_server: bool = False,
        msa_server_url: str = "https://api.colabfold.com",
        msa_pairing_strategy: str = "greedy",
        method: Optional[str] = None,
        preprocessing_threads: int = 1,
        max_msa_seqs: int = 8192,
    ) -> tuple[dict[str, Any], BoltzProcessedInput]:
        """Preprocess a YAML/FASTA input and build the Boltz-2 batch dict."""
        data_path = Path(data_path).expanduser()
        work_dir = Path(work_dir).expanduser()
        work_dir.mkdir(parents=True, exist_ok=True)

        mol_dir = self.cache_dir / "mols"
        ccd_path = self.cache_dir / "ccd.pkl"
        if not mol_dir.exists():
            download_boltz2(self.cache_dir)

        data_files = check_inputs(data_path)
        process_inputs(
            data=data_files,
            out_dir=work_dir,
            ccd_path=ccd_path,
            mol_dir=mol_dir,
            use_msa_server=use_msa_server,
            msa_server_url=msa_server_url,
            msa_pairing_strategy=msa_pairing_strategy,
            boltz2=True,
            preprocessing_threads=preprocessing_threads,
            max_msa_seqs=max_msa_seqs,
        )

        processed_dir = work_dir / "processed"
        manifest = Manifest.load(processed_dir / "manifest.json")
        if not manifest.records:
            msg = (
                f"No valid inputs were processed from {data_path}. "
                "If your input omits MSA paths, pass use_msa_server=True or `msa: empty`."
            )
            raise RuntimeError(msg)
        processed = BoltzProcessedInput(
            manifest=manifest,
            targets_dir=processed_dir / "structures",
            msa_dir=processed_dir / "msa",
            constraints_dir=(
                processed_dir / "constraints"
                if (processed_dir / "constraints").exists()
                else None
            ),
            template_dir=(
                processed_dir / "templates"
                if (processed_dir / "templates").exists()
                else None
            ),
            extra_mols_dir=(
                processed_dir / "mols" if (processed_dir / "mols").exists() else None
            ),
        )

        data_module = Boltz2InferenceDataModule(
            manifest=processed.manifest,
            target_dir=processed.targets_dir,
            msa_dir=processed.msa_dir,
            mol_dir=mol_dir,
            num_workers=0,
            constraints_dir=processed.constraints_dir,
            template_dir=processed.template_dir,
            extra_mols_dir=processed.extra_mols_dir,
            override_method=method,
        )
        data_module.setup("predict")
        loader = data_module.predict_dataloader()
        batch = next(iter(loader))
        return batch, processed

    def prepare_target(
        self,
        batch: dict[str, Any],
        processed: Optional[BoltzProcessedInput] = None,
        recycling_steps: Optional[int] = None,
        ref_cif_path: Optional[str | Path] = None,
        generate_reference: bool = True,
        ref_sampling_steps: int = 200,
        ref_seed: Optional[int] = None,
        lining_cutoff: float = 5.0,
        offload_trunk_to_cpu: bool = True,
    ) -> tuple[TrunkCache, ProteinContext, Optional[SamplingResult]]:
        """Run trunk + DiffusionConditioning once, optionally generate baseline reference, and build ``ProteinContext``."""
        model = self.load_model()
        rec_steps = self.recycling_steps if recycling_steps is None else int(recycling_steps)

        record: Optional[Record] = None
        structure: Optional[StructureV2] = None
        target_id = "target"
        if "record" in batch and batch["record"]:
            record = batch["record"][0]
            target_id = record.id
            if processed is not None:
                struct_path = processed.targets_dir / f"{record.id}.npz"
                if struct_path.exists():
                    structure = StructureV2.load(struct_path).remove_invalid_chains()

        # Stage 1: Trunk + Conditioning in bf16-mixed
        if offload_trunk_to_cpu:
            self._set_stage_residency("trunk")
        else:
            model.to(self.device)

        feats_gpu = _move_to_device(batch, self.device)
        use_bf16 = self.device.type == "cuda"
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ),
        ):
            trunk_out = model.compute_trunk_and_conditioning(
                feats=feats_gpu,
                recycling_steps=rec_steps,
            )

        cache = TrunkCache(
            target_id=target_id,
            s_inputs=trunk_out["s_inputs"].detach().float(),
            s=trunk_out["s"].detach().float(),
            z=trunk_out["z"].detach(),
            pdistogram=trunk_out["pdistogram"].detach(),
            diffusion_conditioning=_move_to_device(
                trunk_out["diffusion_conditioning"], self.device
            ),
            feats=feats_gpu,
            record=record,
            structure=structure,
            processed_dir=processed.targets_dir if processed is not None else None,
            processed=processed,
        )

        # Free trunk modules immediately so diffusion has maximum VRAM headroom
        if offload_trunk_to_cpu:
            self._set_stage_residency("diffusion")

        ref_result: Optional[SamplingResult] = None
        ref_coords: Optional[Tensor] = None

        if ref_cif_path is None and generate_reference:
            ref_cfg = SteeringConfig(
                mode="tds_backprop",
                num_sampling_steps=ref_sampling_steps,
                num_particles=1,
                step_scale=self.step_scale,
                alpha=0.0,
                use_fk_resampling=False,
                use_native_physical_potentials=False,
                micro_batch_size=1,
                inference_checkpointing=False,
                offload_trunk_to_cpu=offload_trunk_to_cpu,
                record_traces=False,
                seed=ref_seed,
            )
            sampler = GuidedAtomDiffusionSampler(model.structure_module)
            ref_result = sampler.sample(
                atom_mask=cache.feats["atom_pad_mask"].float(),
                network_condition_kwargs={
                    "s_trunk": cache.s,
                    "s_inputs": cache.s_inputs,
                    "feats": cache.feats,
                    "diffusion_conditioning": cache.diffusion_conditioning,
                },
                ctx=None,
                potential=None,
                config=ref_cfg,
            )
            ref_coords = ref_result.coords[0].detach()
            ref_conf = self.score_confidence(
                cache,
                ref_result.coords,
                offload_after=offload_trunk_to_cpu,
            )
            ref_result.confidence = ref_conf
            if "plddt" in ref_conf:
                cache.ref_plddt = ref_conf["plddt"][0].detach()

        ctx = build_protein_context(
            feats=cache.feats,
            ref_coords=ref_coords,
            structure=structure,
            ref_cif_path=ref_cif_path,
            lining_cutoff=lining_cutoff,
        )
        if ref_result is not None:
            ref_result.filter_report = evaluate_physical_filters(
                coords=ref_result.coords,
                ctx=ctx,
                plddt=ref_result.confidence.get("plddt"),
                ref_plddt=cache.ref_plddt,
            )

        return cache, ctx, ref_result

    def rebuild_trunk_for_method(
        self,
        cache: TrunkCache,
        method: str,
        recycling_steps: Optional[int] = None,
        offload_trunk_to_cpu: bool = True,
        ref_coords: Optional[Tensor] = None,
    ) -> TrunkCache:
        """Recompute ``TrunkCache`` under a different Boltz-2 experimental method conditioning prior.

        When ``ref_coords`` is provided, also recomputes ``ref_plddt`` under the new method trunk
        so physical pLDDT-drop filtering compares apples-to-apples (e.g. NMR baseline ~0.80 vs
        X-ray baseline ~0.95) instead of falsely flagging ``plddt_collapse``.
        """
        method_key = method.strip().lower()
        if method_key not in const.method_types_ids:
            msg = (
                f"Unsupported Boltz-2 method '{method}'. "
                f"Supported: {sorted(const.method_types_ids.keys())}"
            )
            raise ValueError(msg)
        if cache.method.strip().lower() == method_key:
            return cache

        model = self.load_model()
        rec_steps = self.recycling_steps if recycling_steps is None else int(recycling_steps)
        if offload_trunk_to_cpu:
            self._set_stage_residency("trunk")
        else:
            model.to(self.device)

        method_id = int(const.method_types_ids[method_key])
        new_feats = dict(cache.feats)
        mf = cache.feats["method_feature"]
        new_mf = torch.zeros_like(mf)
        if "token_pad_mask" in cache.feats:
            pad_mask = cache.feats["token_pad_mask"] > 0.5
            new_mf[pad_mask] = method_id
        else:
            new_mf.fill_(method_id)
        new_feats["method_feature"] = new_mf
        feats_gpu = _move_to_device(new_feats, self.device)

        use_bf16 = self.device.type == "cuda"
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ),
        ):
            trunk_out = model.compute_trunk_and_conditioning(
                feats=feats_gpu,
                recycling_steps=rec_steps,
            )

        new_cache = TrunkCache(
            target_id=cache.target_id,
            s_inputs=trunk_out["s_inputs"].detach().float(),
            s=trunk_out["s"].detach().float(),
            z=trunk_out["z"].detach(),
            pdistogram=trunk_out["pdistogram"].detach(),
            diffusion_conditioning=_move_to_device(
                trunk_out["diffusion_conditioning"], self.device
            ),
            feats=feats_gpu,
            record=cache.record,
            structure=cache.structure,
            processed_dir=cache.processed_dir,
            processed=cache.processed,
            ref_plddt=None,
            method=method_key,
        )
        if ref_coords is not None:
            rc = ref_coords.detach()
            if rc.ndim == 2:
                rc = rc.unsqueeze(0)
            ref_conf = self.score_confidence(
                new_cache,
                rc,
                offload_after=offload_trunk_to_cpu,
            )
            if "plddt" in ref_conf:
                new_cache.ref_plddt = ref_conf["plddt"][0].detach()
        elif offload_trunk_to_cpu:
            self._set_stage_residency("diffusion")
        return new_cache

    def score_confidence(
        self,
        cache: TrunkCache,
        coords: Tensor,
        offload_after: bool = True,
    ) -> dict[str, Any]:
        """Run Boltz-2 ``confidence_module`` sequentially on sampled coordinates ``[P, M, 3]``."""
        model = self.load_model()
        if not getattr(model, "confidence_prediction", False):
            return {}

        if offload_after:
            self._set_stage_residency("confidence")
        else:
            model.confidence_module.to(self.device)

        P = int(coords.shape[0])
        use_bf16 = self.device.type == "cuda"
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ),
        ):
            conf_out = model.confidence_module(
                s_inputs=cache.s_inputs.detach(),
                s=cache.s.detach(),
                z=cache.z.detach(),
                x_pred=coords.detach().to(self.device),
                feats=cache.feats,
                pred_distogram_logits=cache.pdistogram[:, :, :, 0].detach(),
                multiplicity=P,
                run_sequentially=True,
                use_kernels=model.use_kernels,
            )

        # Compute Boltz-2 composite confidence_score matching Boltz2.predict_step
        iptm = conf_out.get("iptm")
        ptm = conf_out.get("ptm")
        if iptm is not None and ptm is not None and "complex_plddt" in conf_out:
            iptm_or_ptm = (
                iptm
                if not torch.allclose(iptm, torch.zeros_like(iptm))
                else ptm
            )
            conf_out["confidence_score"] = (4.0 * conf_out["complex_plddt"] + iptm_or_ptm) / 5.0

        conf_cpu = _move_to_device(conf_out, torch.device("cpu"))

        if offload_after:
            self._set_stage_residency("diffusion")

        return conf_cpu

    def sample_with_cv(
        self,
        cache: TrunkCache,
        ctx: ProteinContext,
        potential: Optional[CompositePotential],
        config: SteeringConfig,
        compute_confidence: bool = True,
        filter_config: Optional[FilterConfig] = None,
    ) -> SamplingResult:
        """Execute guided sampling reusing ``TrunkCache`` without rerunning Trunk."""
        model = self.load_model()
        if config.offload_trunk_to_cpu:
            self._set_stage_residency("diffusion")
        else:
            model.structure_module.to(self.device)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        t0 = time.perf_counter()

        sampler = GuidedAtomDiffusionSampler(model.structure_module)
        result = sampler.sample(
            atom_mask=cache.feats["atom_pad_mask"].float(),
            network_condition_kwargs={
                "s_trunk": cache.s,
                "s_inputs": cache.s_inputs,
                "feats": cache.feats,
                "diffusion_conditioning": cache.diffusion_conditioning,
            },
            ctx=ctx,
            potential=potential,
            config=config,
        )

        elapsed_s = time.perf_counter() - t0
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
            if self.device.type == "cuda"
            else 0.0
        )
        result.metadata["sampling_elapsed_sec"] = round(elapsed_s, 3)
        result.metadata["peak_vram_mb"] = round(peak_vram_mb, 2)

        if compute_confidence:
            result.confidence = self.score_confidence(
                cache,
                result.coords,
                offload_after=config.offload_trunk_to_cpu,
            )

        result.filter_report = evaluate_physical_filters(
            coords=result.coords,
            ctx=ctx,
            plddt=result.confidence.get("plddt") if result.confidence else None,
            ref_plddt=cache.ref_plddt,
            config=filter_config,
        )
        return result

    def sweep_betas(
        self,
        cache: TrunkCache,
        ctx: ProteinContext,
        cv: CollectiveVariable,
        beta_values: Sequence[float],
        config: SteeringConfig,
        compute_confidence: bool = True,
        filter_config: Optional[FilterConfig] = None,
    ) -> dict[float, SamplingResult]:
        """Sweep harmonic target values ``beta`` reusing ``TrunkCache`` with batched confidence scoring."""
        results: dict[float, SamplingResult] = {}

        # Stage A: sample all beta targets while keeping structure_module resident on GPU
        for idx, beta in enumerate(beta_values):
            beta_f = float(beta)
            pot = CompositePotential(
                [
                    WeightedCVTerm(
                        cv=cv,
                        potential_form=PotentialFormSpec(kind="harmonic", beta=beta_f),
                        weight_schedule=ConstantSchedule(1.0),
                    )
                ]
            )
            step_cfg = replace(
                config,
                seed=(config.seed + idx if config.seed is not None else None),
            )
            res = self.sample_with_cv(
                cache=cache,
                ctx=ctx,
                potential=pot,
                config=step_cfg,
                compute_confidence=False,
                filter_config=filter_config,
            )
            res.metadata["beta"] = beta_f
            results[beta_f] = res

        # Stage B: move confidence_module to GPU once and evaluate all beta ensembles
        if compute_confidence:
            for beta_f, res in results.items():
                res.confidence = self.score_confidence(
                    cache,
                    res.coords,
                    offload_after=False,
                )
                res.filter_report = evaluate_physical_filters(
                    coords=res.coords,
                    ctx=ctx,
                    plddt=res.confidence.get("plddt"),
                    ref_plddt=cache.ref_plddt,
                    config=filter_config,
                )
            if config.offload_trunk_to_cpu:
                self._set_stage_residency("diffusion")

        return results

    def save_results(
        self,
        result: SamplingResult,
        cache: TrunkCache,
        out_dir: str | Path,
        tag: str = "guided",
        output_format: Literal["mmcif", "pdb"] = "mmcif",
        write_full_pae: bool = False,
        write_full_pde: bool = False,
    ) -> Path:
        """Write structures via upstream ``BoltzWriter`` plus ``steering_metadata.json``."""
        out_path = Path(out_dir).expanduser() / tag
        out_path.mkdir(parents=True, exist_ok=True)

        if cache.record is not None and cache.processed_dir is not None:
            writer = BoltzWriter(
                data_dir=str(cache.processed_dir),
                output_dir=str(out_path),
                output_format=output_format,
                boltz2=True,
            )
            pred_dict: dict[str, Any] = {
                "exception": False,
                "coords": result.coords.detach().cpu(),
                "masks": cache.feats["atom_pad_mask"].detach().cpu(),
                "s": cache.s.detach().cpu(),
                "z": cache.z.detach().cpu(),
            }
            if result.confidence:
                for key in (
                    "plddt",
                    "confidence_score",
                    "ptm",
                    "iptm",
                    "ligand_iptm",
                    "protein_iptm",
                    "complex_plddt",
                    "complex_iplddt",
                    "complex_pde",
                    "complex_ipde",
                    "pair_chains_iptm",
                ):
                    if key in result.confidence:
                        pred_dict[key] = result.confidence[key]
                if write_full_pae and "pae" in result.confidence:
                    pred_dict["pae"] = result.confidence["pae"]
                if write_full_pde and "pde" in result.confidence:
                    pred_dict["pde"] = result.confidence["pde"]

            batch_for_writer = {"record": [cache.record]}
            writer.write_on_batch_end(
                trainer=None,  # type: ignore[arg-type]
                pl_module=None,  # type: ignore[arg-type]
                prediction=pred_dict,
                batch_indices=[0],
                batch=batch_for_writer,
                batch_idx=0,
                dataloader_idx=0,
            )

        meta_path = out_path / "steering_metadata.json"
        meta_path.write_text(
            json.dumps(result.summary_dict(), indent=2),
            encoding="utf-8",
        )
        return out_path

    def score_affinity_for_cache(
        self,
        cache: TrunkCache,
        coords_list: Sequence[Tensor],
        work_dir: str | Path,
        affinity_mw_correction: bool = False,
        sampling_steps_affinity: int = 200,
        diffusion_samples_affinity: int = 3,
    ) -> list[dict[str, float]]:
        """Unload ``boltz2_conf`` cleanly and score binding affinity on a batch of conformations."""
        if cache.processed is None or cache.record is None:
            msg = "TrunkCache.processed and TrunkCache.record are required for affinity scoring."
            raise ValueError(msg)
        self.unload_model()
        return score_affinity_batch(
            processed=cache.processed,
            coords_list=coords_list,
            record=cache.record,
            work_dir=work_dir,
            cache_dir=self.cache_dir,
            device=str(self.device),
            affinity_mw_correction=affinity_mw_correction,
            sampling_steps_affinity=sampling_steps_affinity,
            diffusion_samples_affinity=diffusion_samples_affinity,
            use_kernels=self.use_kernels,
        )


def _ensure_record_affinity(
    record: Record,
    base_struct: StructureV2,
    cache_path: Path,
) -> Record:
    """Populate ``record.affinity`` automatically for FASTA/YAML protein-ligand records lacking it."""
    if record.affinity is not None:
        return record
    lig_chains = [
        c for c in record.chains if int(c.mol_type) == int(const.chain_type_ids["NONPOLYMER"])
    ]
    if not lig_chains:
        msg = f"Record '{record.id}' has no NONPOLYMER ligand chain for affinity scoring."
        raise ValueError(msg)
    lig_chain = lig_chains[0]
    mw = 300.0
    try:
        from rdkit.Chem import Descriptors
        from boltz.data.mol import load_molecules

        res_start = int(base_struct.chains[lig_chain.chain_id]["res_idx"])
        ccd_name = str(base_struct.residues[res_start]["name"]).strip()
        mols = load_molecules(cache_path / "mols", [ccd_name])
        if ccd_name in mols:
            mw = float(Descriptors.MolWt(mols[ccd_name]))
    except Exception:
        n_heavy = int(base_struct.chains[lig_chain.chain_id]["atom_num"])
        mw = float(max(n_heavy, 1) * 13.5)

    return replace(record, affinity=AffinityInfo(chain_id=int(lig_chain.chain_id), mw=mw))


def score_affinity(
    processed: BoltzProcessedInput,
    coords: Tensor,
    record: Record,
    work_dir: str | Path,
    cache_dir: Optional[str | Path] = None,
    affinity_checkpoint: Optional[str | Path] = None,
    device: str = "cuda",
    affinity_mw_correction: bool = False,
    sampling_steps_affinity: int = 200,
    diffusion_samples_affinity: int = 3,
    use_kernels: bool = True,
) -> dict[str, float]:
    """Serially load ``boltz2_aff.ckpt`` to score binding affinity on a single conformation.

    Call ``runner.unload_model()`` before invoking on 16 GB GPUs so ``boltz2_conf``
    and ``boltz2_aff`` do not reside simultaneously in VRAM.
    """
    return score_affinity_batch(
        processed=processed,
        coords_list=[coords],
        record=record,
        work_dir=work_dir,
        cache_dir=cache_dir,
        affinity_checkpoint=affinity_checkpoint,
        device=device,
        affinity_mw_correction=affinity_mw_correction,
        sampling_steps_affinity=sampling_steps_affinity,
        diffusion_samples_affinity=diffusion_samples_affinity,
        use_kernels=use_kernels,
    )[0]


def score_affinity_batch(
    processed: BoltzProcessedInput,
    coords_list: Sequence[Tensor],
    record: Record,
    work_dir: str | Path,
    cache_dir: Optional[str | Path] = None,
    affinity_checkpoint: Optional[str | Path] = None,
    device: str = "cuda",
    affinity_mw_correction: bool = False,
    sampling_steps_affinity: int = 200,
    diffusion_samples_affinity: int = 3,
    use_kernels: bool = True,
) -> list[dict[str, float]]:
    """Load ``boltz2_aff.ckpt`` ONCE and serially score binding affinity on multiple conformations.

    Designed for 16 GB GPUs: call ``runner.unload_model()`` beforehand, score all candidate
    conformations in a single checkpoint load, and unload completely in ``finally:``.
    """
    cache_path = Path(cache_dir or get_cache_path()).expanduser()
    aff_ckpt = (
        Path(affinity_checkpoint).expanduser()
        if affinity_checkpoint is not None
        else cache_path / "boltz2_aff.ckpt"
    )
    if not aff_ckpt.exists():
        download_boltz2(cache_path)

    work_dir = Path(work_dir).expanduser()
    base_struct = StructureV2.load(processed.targets_dir / f"{record.id}.npz").remove_invalid_chains()
    aff_record = _ensure_record_affinity(record, base_struct, cache_path)
    n_atoms = len(base_struct.atoms)

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    diffusion_params = Boltz2DiffusionParams()
    pairformer_args = PairformerArgsV2()
    msa_args = MSAModuleArgs(use_paired_feature=True)
    steering_args = BoltzSteeringParams(
        fk_steering=False,
        physical_guidance_update=False,
        contact_guidance_update=False,
    )
    predict_affinity_args = {
        "recycling_steps": 5,
        "sampling_steps": sampling_steps_affinity,
        "diffusion_samples": diffusion_samples_affinity,
        "max_parallel_samples": 1,
        "write_confidence_summary": False,
        "write_full_pae": False,
        "write_full_pde": False,
    }

    aff_model = Boltz2.load_from_checkpoint(
        str(aff_ckpt),
        strict=True,
        predict_args=predict_affinity_args,
        map_location="cpu",
        diffusion_process_args=asdict(diffusion_params),
        ema=False,
        use_kernels=bool(use_kernels) and dev.type == "cuda",
        pairformer_args=asdict(pairformer_args),
        msa_args=asdict(msa_args),
        steering_args=asdict(steering_args),
        affinity_mw_correction=affinity_mw_correction,
    )
    aff_model.eval()
    aff_model.to(dev)

    outputs: list[dict[str, float]] = []
    try:
        for idx, coords in enumerate(coords_list):
            pred_dir = work_dir / f"affinity_staging_{idx:03d}"
            struct_dir = pred_dir / aff_record.id
            struct_dir.mkdir(parents=True, exist_ok=True)

            atoms = base_struct.atoms.copy()
            coord_np = coords.detach().cpu().numpy().astype(np.float32)
            if coord_np.ndim == 3:
                coord_np = coord_np[0]
            coord_unpad = coord_np[:n_atoms]
            atoms["coords"] = coord_unpad
            atoms["is_present"] = True
            residues = base_struct.residues.copy()
            residues["is_present"] = True
            coords_table = np.array([(x,) for x in coord_unpad], dtype=Coords)
            staged_struct = replace(
                base_struct,
                atoms=atoms,
                residues=residues,
                interfaces=np.array([], dtype=Interface),
                coords=coords_table,
            )
            np.savez_compressed(struct_dir / f"pre_affinity_{aff_record.id}.npz", **asdict(staged_struct))

            aff_manifest = Manifest([aff_record])
            data_module = Boltz2InferenceDataModule(
                manifest=aff_manifest,
                target_dir=pred_dir,
                msa_dir=processed.msa_dir,
                mol_dir=cache_path / "mols",
                num_workers=0,
                constraints_dir=processed.constraints_dir,
                template_dir=processed.template_dir,
                extra_mols_dir=processed.extra_mols_dir,
                override_method="other",
                affinity=True,
            )
            data_module.setup("predict")
            batch = next(iter(data_module.predict_dataloader()))
            batch_dev = _move_to_device(batch, dev)
            with (
                torch.no_grad(),
                torch.autocast(
                    device_type=dev.type,
                    dtype=torch.bfloat16,
                    enabled=(dev.type == "cuda"),
                ),
            ):
                pred = aff_model.predict_step(batch_dev, batch_idx=0)
            summary: dict[str, float] = {}
            for k in (
                "affinity_pred_value",
                "affinity_probability_binary",
                "affinity_pred_value1",
                "affinity_probability_binary1",
                "affinity_pred_value2",
                "affinity_probability_binary2",
            ):
                if k in pred:
                    val = pred[k]
                    summary[k] = round(float(val.detach().cpu().mean().item()), 4)
            outputs.append(summary)
        return outputs
    finally:
        aff_model.to("cpu")
        del aff_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
