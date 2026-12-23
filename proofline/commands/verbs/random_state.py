"""Proofline random-state command support."""

from __future__ import annotations

import contextlib
from collections.abc import Generator


def _seed_all_rngs_for_init(seed: int) -> None:
    """Seed Python `random`, NumPy (if available), PyTorch CPU, and initialized CUDA/MPS RNGs identically."""
    import random as _random

    import torch

    _random.seed(seed)
    try:
        import numpy as _np

        _np.random.seed(int(seed) % (2**32))
    except Exception:
        pass
    torch.default_generator.manual_seed(seed)
    try:
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    try:
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
    except Exception:
        pass


@contextlib.contextmanager
def _isolated_rng_context_for_autoloop(seed: int) -> Generator[None, None, None]:
    import torch

    from proofline.experiments.bench import _isolated_rng_context

    with _isolated_rng_context(torch.device("cpu"), 0, seed=None):
        _seed_all_rngs_for_init(seed)
        yield
