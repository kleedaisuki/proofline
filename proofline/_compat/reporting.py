"""Compatibility alias for proofline.presentation.reporting."""

import sys

from proofline.presentation import reporting as _impl

sys.modules[__name__] = _impl
