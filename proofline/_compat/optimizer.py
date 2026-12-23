"""Compatibility alias for proofline.compiler.optimizer."""

import sys

from proofline.compiler import optimizer as _impl

sys.modules[__name__] = _impl
