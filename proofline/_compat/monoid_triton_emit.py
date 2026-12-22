"""Compatibility alias for proofline.discovery.monoid_triton_emit."""

import sys

from proofline.discovery import monoid_triton_emit as _impl

sys.modules[__name__] = _impl
