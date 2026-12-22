"""Executable law: bound = max(longest dependency path, busiest resource).

Generated tiered checkpoint DAGs use dyadic quantities, so every operation in
the direct model is exact. Random declaration order, skipped branches, shared
links and duplicate objective values exercise the whole language-to-kernel path.
"""

from __future__ import annotations

import itertools
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any

from proofline import CompiledProgram, compile_program


@dataclass(frozen=True)
class Stage:
    name: str
    predecessors: tuple[str, ...]
    compute: int
    transfer: int
    serial: int
    repeated: bool
    selective: bool

    def declaration(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "after": list(self.predecessors),
            "latency": f"{self.serial} / 1024",
            "demand": {
                "cpu": f"{self.compute} * n",
                "network": f"{self.transfer} * packed",
            },
            "repeat": "copies" if self.repeated else 1,
            "when": "compress > 0" if self.selective else True,
        }


def make_graph(rng: random.Random) -> list[Stage]:
    nodes: list[Stage] = []
    i: int
    for i in range(rng.randrange(1, 11)):
        parents: tuple[str, ...] = tuple(s.name for s in nodes if rng.random() < 0.35)
        nodes.append(
            Stage(
                f"s{i}",
                parents,
                rng.randrange(17),
                rng.randrange(11),
                rng.randrange(6),
                rng.random() < 0.4,
                rng.random() < 0.25,
            )
        )
    return nodes


def test_resource_programs_match_independent_reduction() -> None:
    rng: random.Random = random.Random(7634503)
    tiers: dict[str, dict[str, int]] = {
        "shared": {"flops": 256, "b": 128, "price": 2},
        "reserved": {"price": 4, "b": 512, "flops": 512},
        "spot": {"b": 256, "price": 3, "flops": 256},
    }
    axes: dict[str, list[int]] = {
        "n": [1, 4, 8, 16],
        "copies": [0, 1, 2],
        "compress": [0, 1],
    }
    case: int
    for case in range(512):
        graph: list[Stage] = make_graph(rng)
        stages: list[dict[str, Any]] = [s.declaration() for s in graph]
        rng.shuffle(stages)
        max_s: int = rng.randint(1, 7)
        data: dict[str, Any] = {
            "cases": tiers,
            "inputs": axes,
            "let": {"packed": "n / 2 if compress else n"},
            "require": {"useful": "n * copies <= 24"},
            "resources": {"cpu": "flops", "network": "b"},
            "stages": stages,
            "metrics": {"bill": "latency_s * price", "work_done": "n * (copies + 1)"},
            "constraints": {"deadline": f"latency_s <= {max_s}"},
            "objectives": {"latency_s": "min", "bill": "min", "work_done": "max"},
        }
        plan: CompiledProgram = compile_program(data)
        full: dict[str, Any] = plan.solve()
        best: dict[str, Any] = plan.solve(frontier_only=True)
        objective: dict[int, tuple[float, float, float]] = {}
        failures: Counter[str] = Counter(useful=0, deadline=0)
        idx: int
        label: str
        n: int
        copies: int
        compress: int
        for idx, (label, n, copies, compress) in enumerate(
            itertools.product(tiers, axes["n"], axes["copies"], axes["compress"])
        ):
            record: dict[str, Any] = full["rows"][idx]
            assert record["case"] == label and record["id"] == idx
            if n * copies > 24:
                assert record["violations"] == ["useful"] and "metrics" not in record
                failures["useful"] += 1
                continue
            tier: dict[str, int] = tiers[label]
            end: dict[str, float] = {}
            cpu: float = 0.0
            net: float = 0.0
            serial: float = 0.0
            node: Stage
            for node in graph:
                times: int = copies if node.repeated else 1
                if node.selective and not compress:
                    times = 0
                compute_s: float = times * n * node.compute / tier["flops"]
                network_s: float = (
                    times * n * node.transfer / tier["b"] / (2 if compress else 1)
                )
                cpu += compute_s
                net += network_s
                cost: float = max(compute_s, network_s, node.serial * times / 1024)
                serial += cost
                end[node.name] = (
                    max((end[k] for k in node.predecessors), default=0.0) + cost
                )
            latency: float = max(max(end.values()), cpu, net)
            assert (
                record["metrics"]["latency_s"] == latency
                and record["metrics"]["serial_s"] == serial
            )
            assert record["metrics"]["bill"] == latency * tier["price"]
            if latency > max_s:
                failures["deadline"] += 1
                assert record["violations"] == ["deadline"]
            else:
                objective[idx] = (latency, latency * tier["price"], -n * (copies + 1))
        expected: list[int] = [
            i
            for i, p in objective.items()
            if not any(
                p != q and all(b <= a for a, b in zip(p, q)) for q in objective.values()
            )
        ]
        assert full["frontier"] == best["frontier"] == expected, (case, data)
        assert full["rejected"] == dict(failures)
        assert best["rows"] == [full["rows"][i] for i in expected]
        assert best["evaluated"] == full["evaluated"] == len(full["rows"])
