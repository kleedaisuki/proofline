"""Compatibility alias for proofline.graph.lean_utils."""

import sys

from proofline.graph import lean_utils as _impl

sys.modules[__name__] = _impl
