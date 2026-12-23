"""Compatibility alias for proofline.evidence.recurrent_and_gap."""

import sys

from proofline.evidence import recurrent_and_gap as _impl

sys.modules[__name__] = _impl
