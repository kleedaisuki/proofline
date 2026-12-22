"""Compatibility alias for proofline.hardware.devices."""

import sys

from proofline.hardware import devices as _impl

sys.modules[__name__] = _impl
