"""MCP schema and request adapter for proofline_bench."""

from __future__ import annotations

import math
from typing import Any

from proofline.commands.mcp.schema import _INT64_MAX, _b, _i, _n, _s
from proofline.config import effective_settings


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("bench")
    return {
        "description": (
            "Optional paired idle-GPU (or CPU) benchmark with L2 flush, interleaved A/B-B/A 95% bootstrap CI, "
            "and FP32 numerical parity gate turning UNMEASURED speedups into MEASURED evidence."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline": _s("Baseline PyTorch spec ('file.py:Class(k=v)')"),
                "candidate": _s("Candidate PyTorch spec ('file.py:Class(k=v)')"),
                "input_spec": _s("Input shape/spec e.g. '1,256,512'"),
                "dtype": _s(default=policy["dtype"]),
                "backend": _s(enum=["cuda", "cpu", "mps"]),
                "warmup": _i(0, default=policy["warmup"]),
                "iters": _i(1, default=policy["iters"]),
                "flush_l2": _b(default=True),
                "allow_shared_gpu": _b(default=False),
                "check_parity": _b(default=True),
                "rtol": _n(0.0),
                "atol": _n(0.0),
                "seed": _i(0, _INT64_MAX, default=policy["seed"]),
                "max_regression_pct": _n(),
            },
            "required": ["baseline", "candidate", "input_spec"],
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    import torch

    from proofline.cli import _instantiate_model, parse_input_spec
    from proofline.experiments.bench import _isolated_rng_context, benchmark_pair

    policy: dict[str, Any] = effective_settings("bench")

    for req_k in ("baseline", "candidate", "input_spec"):
        if not isinstance(args.get(req_k), str) or not str(args.get(req_k)).strip():
            raise ValueError(f"proofline_bench requires non-empty string '{req_k}'")
    seed_raw = args.get("seed", policy["seed"])
    if isinstance(seed_raw, bool) or not isinstance(seed_raw, int) or seed_raw < 0 or seed_raw > (2**63 - 1):
        raise ValueError("seed must be an integer in [0, 2^63-1]")
    dtype = args.get("dtype", policy["dtype"])
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError("dtype must be a non-empty string")
    if "backend" in args and (
        not isinstance(args["backend"], str) or args["backend"] not in ("cuda", "cpu", "mps")
    ):
        raise ValueError("backend must be one of 'cuda', 'cpu', 'mps'")
    for bk in ("flush_l2", "allow_shared_gpu", "check_parity"):
        if bk in args and not isinstance(args[bk], bool):
            raise ValueError(f"{bk} must be a boolean")
    warmup_v = args.get("warmup", policy["warmup"])
    iters_v = args.get("iters", policy["iters"])
    if isinstance(warmup_v, bool) or not isinstance(warmup_v, int) or warmup_v < 0:
        raise ValueError("warmup must be an integer >= 0")
    if isinstance(iters_v, bool) or not isinstance(iters_v, int) or iters_v < 1:
        raise ValueError("iters must be an integer >= 1")
    for fk in ("rtol", "atol", "max_regression_pct"):
        if fk in args:
            fv = args[fk]
            if isinstance(fv, bool) or not isinstance(fv, (int, float)) or not math.isfinite(float(fv)):
                raise ValueError(f"{fk} must be a finite number")
            if fk in ("rtol", "atol") and float(fv) < 0.0:
                raise ValueError(f"{fk} must be >= 0")
    # Isolate CPU + ALL initialized CUDA/MPS/Python/NumPy RNG across instantiation, input creation, AND benchmark!
    # Both baseline and candidate receive an IDENTICAL full RNG stream (Python random + NumPy + Torch CPU + CUDA/MPS).
    from proofline.commands.verbs.random_state import _seed_all_rngs_for_init

    cpu_dev = torch.device("cpu")
    with _isolated_rng_context(cpu_dev, 0, seed=None):
        _seed_all_rngs_for_init(seed_raw)
        lb, base_mod = _instantiate_model(args["baseline"], meta_init=False)
        _seed_all_rngs_for_init(seed_raw)
        lc, cand_mod = _instantiate_model(args["candidate"], meta_init=False)
        _seed_all_rngs_for_init(seed_raw)
        inp = parse_input_spec(args["input_spec"], default_dtype=dtype)
        return benchmark_pair(
            base_mod,
            cand_mod,
            inp,
            dtype=dtype,
            backend=args.get("backend"),
            warmup=warmup_v,
            iters=iters_v,
            flush_l2=args.get("flush_l2", True),
            allow_shared_gpu=args.get("allow_shared_gpu", False),
            check_parity=args.get("check_parity", True),
            rtol=args.get("rtol"),
            atol=args.get("atol"),
            seed=seed_raw,
            max_regression_pct=args.get("max_regression_pct"),
            label_baseline=lb,
            label_candidate=lc,
        )
