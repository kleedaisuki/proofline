"""Compatibility alias for proofline.compiler.op_autoopt."""

import sys

from proofline.compiler import op_autoopt as _impl

sys.modules[__name__] = _impl
