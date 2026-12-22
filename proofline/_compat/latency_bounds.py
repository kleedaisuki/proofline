"""Compatibility alias for proofline.graph.latency_bounds."""

import sys

from proofline.graph import latency_bounds as _impl

sys.modules[__name__] = _impl
