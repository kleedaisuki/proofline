"""Compatibility alias for proofline.compiler.megakernel."""

import sys

from proofline.compiler import megakernel as _impl

sys.modules[__name__] = _impl
