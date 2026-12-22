"""Compatibility alias for proofline.discovery.precision."""

import sys

from proofline.discovery import precision as _impl

sys.modules[__name__] = _impl
