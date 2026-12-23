"""Compatibility alias for proofline.host.serving."""

import sys

from proofline.host import serving as _impl

sys.modules[__name__] = _impl
