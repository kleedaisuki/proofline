"""CLI adapter for the program language shared by Python and MCP."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .bindings import Number
from .program import CompiledProgram, compile_program
from .schema import program_schema


def _overrides(items: list[str]) -> dict[str, Number | list[Number]]:
    result: dict[str, Number | list[Number]] = {}
    item: str
    for item in items:
        key: str
        sep: str
        text: str
        key, sep, text = item.partition("=")
        key = key.strip()
        if not key or not sep or key in result:
            raise ValueError(f"--set {item!r}: expected a unique NAME=VALUE")
        try:
            result[key] = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"--set {item!r}: expected a number or JSON array of numbers"
            ) from exc
    return result


def _duration(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:.6g} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.6g} ms"
    if 0 < seconds < 1e-6:
        return f"{seconds * 1e9:.6g} ns"
    return f"{seconds * 1e6:.6g} µs"


def _print_result(result: dict[str, Any]) -> None:
    print(
        f"{result['name']}: {result['feasible']}/{result['evaluated']} feasible · "
        f"{len(result['frontier'])} Pareto-optimal"
    )
    for name, count in result["rejected"].items():
        if count:
            print(f"  {name}: {count} rejected")
    row: dict[str, Any]
    for row in result["rows"]:
        context: str = " / ".join(
            name for name in (row["device"], row["dtype"], row.get("case")) if name
        )
        arguments: str = ", ".join(
            f"{key}={value:g}" for key, value in row["inputs"].items()
        )
        cost: str = _duration(row["metrics"]["latency_s"])
        by: str = row["binding_resource"] or " → ".join(row["critical_path"]) or "idle"
        goals: str = ", ".join(
            f"{key}={value:.6g}"
            for key, value in row["objective_values"].items()
            if key != "latency_s"
        )
        print(
            f"  #{row['id']}  {context}  {arguments}  {cost}  "
            f"binding: {by}" + (f"  {goals}" if goals else "")
        )


def main(argv: list[str] | None = None) -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        prog="proofline solve",
        description="Solve a configured resource DAG and rank feasible settings.",
    )
    parser.add_argument(
        "program",
        nargs="?",
        help="TOML/JSON document; defaults to the current [program]",
    )
    parser.add_argument("--gpu", help="override program.device")
    parser.add_argument("--dtype", help="override program.dtype")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="replace an input with a number or a JSON array, repeatable",
    )
    parser.add_argument(
        "--frontier", action="store_true", help="return only nondominated witnesses"
    )
    parser.add_argument(
        "--json", action="store_true", help="emit all rows as JSON by default"
    )
    parser.add_argument(
        "--schema", action="store_true", help="print the program JSON schema and exit"
    )
    args: argparse.Namespace = parser.parse_args(argv)
    if args.schema:
        print(json.dumps(program_schema(), indent=2))
        return
    plan: CompiledProgram = compile_program(
        args.program, device=args.gpu, dtype=args.dtype
    )
    result: dict[str, Any] = plan.solve(
        _overrides(args.overrides), frontier_only=args.frontier or not args.json
    )
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False))
    else:
        _print_result(result)
    if not result["feasible"]:
        raise SystemExit(1)
