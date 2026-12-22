"""Source export vocabulary shared by configuration, CLI and MCP adapters."""

from __future__ import annotations

CHOICES: dict[str, tuple[str, ...]] = {
    "backend": ("python", "triton", "cuda", "auto"),
    "mode": ("inference", "training"),
    "semantics": ("exact", "algebraic", "numerical"),
    "objective": ("latency", "training-throughput", "memory"),
    "specialize": ("aot", "jit", "hybrid"),
}
