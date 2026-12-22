"""Compatibility alias for proofline.scheduling.layout_analyzer."""

import sys

from proofline.scheduling import layout_analyzer as _impl

sys.modules[__name__] = _impl
