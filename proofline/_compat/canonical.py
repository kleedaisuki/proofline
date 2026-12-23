"""Compatibility alias for proofline.compiler.canonical."""

import sys

from proofline.compiler import canonical as _impl

sys.modules[__name__] = _impl
