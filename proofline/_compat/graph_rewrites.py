"""Compatibility alias for proofline.compiler.graph_rewrites."""

import sys

from proofline.compiler import graph_rewrites as _impl

sys.modules[__name__] = _impl
