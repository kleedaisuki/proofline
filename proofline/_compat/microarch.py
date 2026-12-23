"""Compatibility alias for proofline.hardware.microarch."""

import sys

from proofline.hardware import microarch as _impl

sys.modules[__name__] = _impl
