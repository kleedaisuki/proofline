"""Compatibility alias for proofline.graph.auto_custom."""

import sys

from proofline.graph import auto_custom as _impl

sys.modules[__name__] = _impl
