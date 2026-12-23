"""The registry is shared by tools/list and tools/call; schemas follow the active configuration."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Protocol, cast


class Tool(Protocol):
    def description(self) -> dict[str, Any]: ...
    def invoke(self, args: dict[str, Any]) -> dict[str, Any]: ...


# Only load a handler on demand. Initialize and ping stay independent of all
# applications, and direct calls do not pay for unrelated schema builders.
_MODULES: tuple[str, ...] = (
    "check",
    "fit",
    "diff",
    "advise",
    "plan",
    "lint_triton",
    "blueprint",
    "verify_ptx",
    "optimize",
    "compile",
    "schedule",
    "reconcile",
    "bench",
    "autoloop",
    "locate_error",
    "cluster",
    "forge",
    "discover",
    "autoopt",
    "pareto",
    "solve",
)
TOOLS: dict[str, str] = {f"proofline_{module}": module for module in _MODULES}


def _load(name: str) -> Tool:
    if name not in TOOLS:
        raise KeyError(f"unknown tool: {name}")
    return cast(Tool, import_module(f".{TOOLS[name]}", __package__))


def describe_tools() -> list[dict[str, Any]]:
    return [{"name": name, **_load(name).description()} for name in TOOLS]


def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Route and check keys against the declaration returned by tools/list.

    Action tools use _act_branch; schedule uses a family discriminator. Value
    decoding stays with the tool, including application-specific invariants.
    """
    from proofline.commands.mcp.arguments import _reject_unknown_keys, _req_nonempty_str

    tool: Tool = _load(name)
    schema: dict[str, Any] = tool.description()["inputSchema"]
    label: str = name
    if "allOf" in schema:
        action: str = _req_nonempty_str(args, "action")
        cases: dict[str, dict[str, Any]] = {
            branch["if"]["properties"]["action"]["const"]: branch["then"] for branch in schema["allOf"]
        }
        if action not in cases:
            raise ValueError(f"unsupported {name} action={action!r}")
        schema = cases[action]
        label = f"{name}({action})"
    elif "properties" not in schema:
        family: str = _req_nonempty_str(args, "family")
        families: dict[str, dict[str, Any]] = {
            branch["properties"]["family"]["const"]: branch for branch in schema["oneOf"]
        }
        if family not in families:
            raise ValueError(f"family must be one of {tuple(families)}")
        schema = families[family]
        label = f"{name}(family={family!r})"
    _reject_unknown_keys(args, set(schema["properties"]), label)
    return tool.invoke(args)
