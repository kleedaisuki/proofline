"""Compatibility alias for proofline.graph.custom_ops."""

import sys

from proofline.graph import custom_ops as _impl

sys.modules[__name__] = _impl
