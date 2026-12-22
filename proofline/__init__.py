"""Proofline: Zero-GPU Roofline profiler & low-level GPU optimization planner for PyTorch."""

from __future__ import annotations

import os

from ._api import EXPORTS as _EXPORTS
from ._api import expose as _expose

__version__ = "2.2.0"

# Legacy paths remain lazily importable (including by pickle and python -m).
# Only this package's search path is extended; there is no process-wide import hook.
__path__.append(os.path.join(os.path.dirname(__file__), "_compat"))

_EXPORTS_BY_MOD: dict[str, tuple[str, ...]] = {
    path.rsplit(".", 1)[-1]: names for path, names in _EXPORTS.items()
}
__all__, __getattr__, __dir__ = _expose(globals())
__all__.insert(0, "__version__")
