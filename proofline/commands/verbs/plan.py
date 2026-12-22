"""Proofline plan command support."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from proofline.commands.application import (
    _is_llm_like,
    _parse_gpu_spec,
    _parse_single_gpu_spec,
)
from proofline.commands.options import CommandParser
from proofline.commands.targets import Target, resolve_target
from proofline.commands.verbs.blueprint import _run_blueprint, _validate_mem_budget_mb
from proofline.config import settings

if TYPE_CHECKING:
    from torch.nn import Module

    from proofline.graph.meta_inputs import TensorInputs
    from proofline.hardware.devices import GPU
    from proofline.serving.models import LLMConfig


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p: CommandParser = CommandParser(
        section="plan",
        prog="proofline plan",
        description="Plan full training saturation, LoRA/QLoRA, GRPO post-training, Diffusion, or multi-GPU parallelism.",
    )
    p.add_argument("target", help="Model spec or LLM preset / HF config.json")
    p.add_argument(
        "--mode", choices=("lora", "grpo", "train", "diffusion", "parallel", "fuse"), setting="mode"
    )
    p.add_argument("--input", default=None)
    p.add_argument("--gpu", setting="gpu")
    p.add_argument("--dtype", setting="dtype")
    p.add_argument(
        "--base-quant",
        default=None,
        help="Base weight quant for --mode lora or rollout quant for --mode grpo (default dtype)",
    )
    p.add_argument(
        "--lora-rank",
        type=int,
        default=None,
        help="LoRA rank (positive for --mode lora, optional for --mode grpo)",
    )
    p.add_argument(
        "--batch-size", type=int, default=None, help="Batch size / prompts_per_batch for --mode lora|grpo"
    )
    p.add_argument(
        "--seq-len", type=int, default=None, help="Sequence length (splits prompt/gen for --mode grpo)"
    )
    p.add_argument("--prompt-len", type=int, default=None, help="Prompt length for --mode grpo")
    p.add_argument("--gen-len", type=int, default=None, help="Generation length for --mode grpo")
    p.add_argument("--group-size", type=int, default=None, help="GRPO group size for --mode grpo")
    p.add_argument("--steps", type=int, default=None, help="Denoising steps for --mode diffusion")
    p.add_argument(
        "--world-size", type=int, default=None, help="Cluster GPU count (>= 1) for --mode grpo|parallel"
    )
    p.add_argument("--train", action="store_true", help="plan in training mode for --mode fuse")
    p.add_argument(
        "--backward", action="store_true", help="include joint forward+backward blueprint for --mode fuse"
    )
    p.add_argument(
        "--recompute",
        choices=("auto", "store_all", "recompute_cheap"),
        default=None,
        help="activation rematerialization policy for --mode fuse --backward",
    )
    p.add_argument(
        "--mem-budget-mb",
        type=float,
        default=None,
        help="saved-activation memory budget in MB (> 0) for --mode fuse --backward",
    )
    p.add_argument("--max-regs", type=int, default=None, help="per-thread register ceiling for --mode fuse")
    p.add_argument(
        "--emit-tensorlean", action="store_true", help="emit Lean 4 KernelSpec skeleton for --mode fuse"
    )
    p.add_argument("--online", action="store_true")
    p.add_argument("--json", action="store_true")
    return p.parse_args(argv)


@dataclass(frozen=True, slots=True, kw_only=True)
class PlanRequest:
    """Shared CLI/MCP training plan. Resolve only the active mode's defaults."""

    mode: str
    target: str
    gpu: str
    dtype: str
    input_spec: str | None = None
    base_quant: str | None = None
    lora_rank: int | None = None
    world_size: int | None = None
    group_size: int | None = None
    batch_size: int | None = None
    seq_len: int | None = None
    prompt_len: int | None = None
    gen_len: int | None = None
    steps: int | None = None
    online: bool = False

    def _integer(self, key: str, *, minimum: int = 1) -> int:
        value: int | None = getattr(self, key)
        if value is None:
            value = settings(f"plan_{self.mode}")[key]
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ValueError(
                f"--{key.replace('_', '-')} must be >= {minimum} for --mode {self.mode}, got {value}"
            )
        return value

    def _grpo(self, target: Target, gpu: GPU, count: int) -> dict[str, Any]:
        from proofline.fleet.training_and_concurrency import analyze_grpo_step
        from proofline.serving.models import resolve_llm_config

        prompt: int
        generated: int
        if self.seq_len is None:
            prompt = self._integer("prompt_len")
            generated = self._integer("gen_len")
        else:
            if self.prompt_len is not None or self.gen_len is not None:
                raise ValueError(
                    "--seq-len cannot be combined with --prompt-len or --gen-len for --mode grpo"
                )
            total: int = self._integer("seq_len", minimum=2)
            prompt = total // 2
            generated = total - prompt
        return analyze_grpo_step(
            resolve_llm_config(target.spec, allow_hub=self.online),
            gpu,
            num_gpus=count,
            prompt_len=prompt,
            gen_len=generated,
            group_size=self._integer("group_size"),
            prompts_per_batch=self._integer("batch_size"),
            quant_rollout=self.dtype if self.base_quant is None else self.base_quant,
            train_dtype=self.dtype,
            lora_rank=self._integer("lora_rank", minimum=0),
        )

    def _module(self, target: Target) -> tuple[Module, TensorInputs]:
        if not target.inputs:
            raise ValueError(f"--input required for --mode {self.mode} with PyTorch modules")
        from torch.nn import Module

        from proofline.commands.models import _instantiate_model, parse_input_spec

        inputs: TensorInputs = parse_input_spec(target.inputs, default_dtype=self.dtype)
        model: object
        _, model = _instantiate_model(target.spec, meta_init=True)
        if not isinstance(model, Module):
            raise ValueError(f"{target.spec!r} must produce a torch.nn.Module for --mode {self.mode}")
        return model, inputs

    def execute(self) -> dict[str, Any]:
        from proofline.serving.models import resolve_llm_config

        target: Target = resolve_target(self.target, self.input_spec)
        gpu: GPU
        if self.mode in ("grpo", "parallel"):
            count: int
            gpu, count = _parse_gpu_spec(self.gpu)
            if self.world_size is not None or (self.mode == "parallel" and count == 1):
                count = self._integer("world_size")
            if self.mode == "grpo":
                return self._grpo(target, gpu, count)

            from proofline.fleet.distributed import recommend_optimal_parallelism

            cfg: LLMConfig | None = None
            module: Module | None = None
            inputs: TensorInputs | None = None
            if _is_llm_like(target.spec):
                cfg = resolve_llm_config(target.spec, allow_hub=self.online)
            else:
                module, inputs = self._module(target)
            return recommend_optimal_parallelism(
                llm_config=cfg,
                model=module,
                example_input=inputs,
                gpu=gpu,
                world_size=count,
                dtype=self.dtype,
                phase="train",
            )

        gpu = _parse_single_gpu_spec(self.gpu, command=f"proofline plan --mode {self.mode}")
        if self.mode == "lora":
            from proofline.fleet.training_and_concurrency import analyze_lora_training

            subject: Module | LLMConfig
            sample: TensorInputs | None = None
            if _is_llm_like(target.spec):
                subject = resolve_llm_config(target.spec, allow_hub=self.online)
            else:
                subject, sample = self._module(target)
            quant: str = settings("plan_lora")["base_quant"] if self.base_quant is None else self.base_quant
            return analyze_lora_training(
                subject,
                gpu,
                example_input=sample,
                dtype=self.dtype,
                base_quant=quant,
                rank=self._integer("lora_rank"),
                batch_size=self._integer("batch_size"),
                seq_len=self._integer("seq_len"),
            )
        model: Module
        example: TensorInputs
        model, example = self._module(target)
        if self.mode == "diffusion":
            from proofline.fleet.training_and_concurrency import (
                analyze_diffusion_generation,
            )

            return analyze_diffusion_generation(
                model,
                example,
                gpu=gpu,
                num_steps=self._integer("steps"),
                dtype=self.dtype,
            )
        if self.mode == "train":
            from proofline.fleet.training_and_concurrency import (
                analyze_training_saturation,
            )

            return analyze_training_saturation(model, example, gpu=gpu, dtype=self.dtype)
        raise ValueError(f"Unknown planning mode: {self.mode}")


def _validate_options(a: argparse.Namespace) -> None:
    _validate_mem_budget_mb(a.mem_budget_mb)
    if a.target.strip().lower().endswith(".gguf"):
        raise ValueError("GGUF targets are supported by check/fit/advise, not 'proofline plan'")

    # Strict mode-specific option validation (never silently drop incompatible flags!)
    mode_arg_rules: list[tuple[str, bool, tuple[str, ...]]] = [
        ("--base-quant", a.base_quant is not None, ("lora", "grpo")),
        ("--lora-rank", a.lora_rank is not None, ("lora", "grpo")),
        ("--batch-size", a.batch_size is not None, ("lora", "grpo")),
        ("--seq-len", a.seq_len is not None, ("lora", "grpo")),
        ("--prompt-len", a.prompt_len is not None, ("grpo",)),
        ("--gen-len", a.gen_len is not None, ("grpo",)),
        ("--group-size", a.group_size is not None, ("grpo",)),
        ("--steps", a.steps is not None, ("diffusion",)),
        ("--world-size", a.world_size is not None, ("grpo", "parallel")),
        ("--train", bool(a.train), ("fuse",)),
        ("--backward", bool(a.backward), ("fuse",)),
        ("--recompute", a.recompute is not None, ("fuse",)),
        ("--mem-budget-mb", a.mem_budget_mb is not None, ("fuse",)),
        ("--max-regs", a.max_regs is not None, ("fuse",)),
        ("--emit-tensorlean", bool(a.emit_tensorlean), ("fuse",)),
    ]
    for flag_name, was_given, allowed_modes in mode_arg_rules:
        if was_given and a.mode not in allowed_modes:
            raise ValueError(
                f"{flag_name} is only supported with --mode {'|'.join(allowed_modes)}, got --mode {a.mode}"
            )
    if a.max_regs is not None and a.max_regs < 16:
        raise ValueError(f"--max-regs must be >= 16, got {a.max_regs}")


def _cmd_plan(argv: list[str]) -> None:
    a: argparse.Namespace = _parse_args(argv)
    _validate_options(a)
    if a.mode == "fuse":
        _run_blueprint(
            argparse.Namespace(
                target=a.target,
                input=a.input,
                gpu=a.gpu,
                dtype=a.dtype,
                train=a.train,
                backward=a.backward,
                recompute=a.recompute,
                mem_budget_mb=a.mem_budget_mb,
                emit_tensorlean=a.emit_tensorlean,
                json=a.json,
                force_eval=False,
                max_regs=settings("blueprint")["max_regs"] if a.max_regs is None else a.max_regs,
                html=None,
                d2k=False,
                mermaid=False,
            )
        )
        return
    request: PlanRequest = PlanRequest(
        mode=a.mode,
        target=a.target,
        gpu=a.gpu,
        dtype=a.dtype,
        input_spec=a.input,
        base_quant=a.base_quant,
        lora_rank=a.lora_rank,
        world_size=a.world_size,
        group_size=a.group_size,
        batch_size=a.batch_size,
        seq_len=a.seq_len,
        prompt_len=a.prompt_len,
        gen_len=a.gen_len,
        steps=a.steps,
        online=a.online,
    )
    with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
        rep: dict[str, Any] = request.execute()
    from proofline.commands.summaries import (
        _print_distributed_summary,
        _print_train_saturation_summary,
    )

    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        return

    if a.mode == "lora":
        print(
            f"[{rep['mode']}] {rep['model']} on {rep['device']} (rank={rep['lora_rank']}, base={rep['base_quant']}): "
            f"trainable={rep['trainable_params_M']:.2f}M ({rep['trainable_ratio_pct']:.3f}%)"
        )
        print(
            f"  VRAM={rep['vram_total_GiB']:.2f} GiB vs Full-FT={rep['vram_full_ft_GiB']:.1f} GiB "
            f"({rep['vram_savings_vs_full_ft_x']:.1f}x smaller) | fits={rep['fits_vram']} | "
            f"step={rep['T_step_ms']:.2f} ms ({rep['tokens_per_sec_ceiling']:.0f} tok/s, {rep['binding']})"
        )
    elif a.mode == "grpo":
        pb: dict[str, Any] = rep["phase_breakdown_ms"]
        print(
            f"[GRPO] {rep['model']} on {rep['num_gpus']}x{rep['device']} (B={rep['prompts_per_batch']}xG={rep['group_size']}): "
            f"step={rep['T_step_total_ms']:.1f} ms | rollout={pb['rollout_gen_ms']:.1f}ms ({rep['rollout_share_pct']:.1f}%) | "
            f"ref={pb['ref_logprob_fwd_ms']:.1f}ms | train={pb['policy_train_ms']:.1f}ms"
        )
        print(
            f"  Peak VRAM={rep['vram_peak_cluster_GiB']:.1f}/{rep['usable_vram_cluster_GiB']:.1f} GiB | fits={rep['fits_vram']}"
        )
        for tip in rep["advice"]:
            print(f"  -> {tip}")
    elif a.mode == "diffusion":
        print(
            f"[Diffusion] {rep['model']} on {rep['device']} ({rep['num_steps']} steps x CFG={rep['cfg_multiplier']}): "
            f"E2E={rep['T_e2e_stage_ms']:.2f} ms (abs={rep['T_e2e_abs_ms']:.2f} ms) | "
            f"per_step={rep['T_per_step_stage_ms']:.2f} ms | binding={rep['step_binding']}"
        )
    elif a.mode == "parallel":
        _print_distributed_summary(a.target, rep, is_recommend=True)
    else:
        _print_train_saturation_summary(a.target, rep)
