"""Compatibility alias for proofline.presentation.ecosystem."""

import sys

from proofline.presentation import ecosystem as _impl

sys.modules[__name__] = _impl
