"""Compatibility alias for proofline.graph.formal_prover."""

import sys

from proofline.graph import formal_prover as _impl

sys.modules[__name__] = _impl
