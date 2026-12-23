"""Compatibility alias for proofline.compiler.kernel_forge."""

import sys

from proofline.compiler import kernel_forge as _impl

sys.modules[__name__] = _impl
