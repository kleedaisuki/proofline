"""Compatibility alias for proofline.graph.autodiff_bounds."""

import sys

from proofline.graph import autodiff_bounds as _impl

sys.modules[__name__] = _impl
