"""Compatibility alias for proofline.discovery.loop_ir."""

import sys

from proofline.discovery import loop_ir as _impl

sys.modules[__name__] = _impl
