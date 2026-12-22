"""Compatibility alias for proofline.discovery.monoid_synth."""

import sys

from proofline.discovery import monoid_synth as _impl

sys.modules[__name__] = _impl
