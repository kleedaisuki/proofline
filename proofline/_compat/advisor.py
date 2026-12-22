"""Compatibility alias for proofline.compiler.advisor."""

import sys

from proofline.compiler import advisor as _impl

sys.modules[__name__] = _impl
