"""Compatibility alias for proofline.host.analysis."""

import sys

from proofline.host import analysis as _impl

sys.modules[__name__] = _impl
