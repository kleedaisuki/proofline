"""Compatibility alias for proofline.graph.meter."""

import sys

from proofline.graph import meter as _impl

sys.modules[__name__] = _impl
