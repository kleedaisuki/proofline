"""Reproduce the algorithm-discovery comparison with an isolated Python tree."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any


def fixtures() -> dict[str, Any]:
    from proofline import (
        EGRAPH_PRESETS,
        SEMIRING_KINDS,
        analyze_semiring_and_recurrence,
        check_algebraic_stability,
        discover_egraph_rewrites,
        solve_einsum_and_hbl_io,
    )

    results: dict[str, Any] = {}
    for preset in EGRAPH_PRESETS:
        results[preset] = discover_egraph_rewrites(preset, "h100", verify_numeric=True)
    for family in SEMIRING_KINDS:
        results[family] = analyze_semiring_and_recurrence(family, "h100")
    for algorithm in (
        "direct",
        "variance_two_pass",
        "one_pass_variance",
        "winograd_f2x2_3x3",
        "strassen_matmul",
    ):
        for dtype in ("fp64", "fp32", "fp16", "bf16", "fp8", "fp8_e4m3", "fp8_e5m2", "tf32"):
            results[f"{algorithm}:{dtype}"] = check_algebraic_stability(algorithm, dtype)

    # Include unary, diagonal, private axes, a hyperedge, output permutations
    # and the greedy fallback, as well as deterministic random hypergraphs.
    equations: list[str] = [
        "ii->",
        "mk,kn->nm",
        "ii,ij,jk->k",
        "i,j,k->",
        "ab,bc,cd,de,ef,fg,gh,hi,ij,jk,kl->la",
        "td,dh,sc,ch->ts",
        "ijk,jr,kr->ir",
        "bqd,bkd,bkv->bqv",
        "ij,jk,kl->l",
        "i,i,i->",
    ]
    rng: random.Random = random.Random(107)
    for _ in range(50):
        args: list[str] = [
            "".join(rng.choices("abcdefg", k=rng.randint(1, 4))) for _ in range(rng.randint(3, 8))
        ]
        available: list[str] = sorted(set("".join(args)))
        output: str = "".join(rng.sample(available, rng.randint(0, len(available))))
        equations.append(",".join(args) + "->" + output)
    for equation in equations:
        dims: dict[str, int] = {c: rng.randint(2, 120) for c in sorted(set(equation)) if c.isalpha()}
        results[equation] = solve_einsum_and_hbl_io(equation, dims, "h100")
    return results


def benchmark(repeats: int) -> None:
    from proofline import solve_einsum_and_hbl_io

    names: str = "abcdefghijk"
    dims: dict[str, int] = {c: 128 if i % 2 else 512 for i, c in enumerate(names)}
    for size in (2, 4, 8, 10):
        pairs: str = ",".join(names[i : i + 2] for i in range(size))
        equation: str = f"{pairs}->{names[0]}{names[size]}"
        samples: list[float] = []
        solve_einsum_and_hbl_io(equation, dims, "h100")
        for _ in range(repeats):
            start: float = time.process_time()
            solve_einsum_and_hbl_io(equation, dims, "h100")
            samples.append((time.process_time() - start) * 1e3)
        print(f"{size:2} operands: {statistics.median(samples):.3f} ms CPU")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--reports", type=Path, help="write the differential fixtures as sorted JSON")
    parser.add_argument("--repeats", type=int, default=7)
    args: argparse.Namespace = parser.parse_args()
    if not (args.source / "proofline" / "__init__.py").is_file() or args.repeats < 1:
        parser.error("pass a source tree containing proofline and a positive repeat count")
    sys.path.insert(0, str(args.source.resolve()))
    if args.reports is not None:
        results: dict[str, Any] = fixtures()
        args.reports.write_text(json.dumps(results, allow_nan=False, sort_keys=True), encoding="utf-8")
        print(f"Saved {len(results)} reports")
    benchmark(args.repeats)


if __name__ == "__main__":
    main()
