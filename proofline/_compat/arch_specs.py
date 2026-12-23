"""Compatibility alias for proofline.hardware.arch_specs."""

import sys

from proofline.hardware import arch_specs as _impl

sys.modules[__name__] = _impl
