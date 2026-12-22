"""Compatibility alias for proofline.scheduling.schedule_solver."""

import sys

from proofline.scheduling import schedule_solver as _impl

sys.modules[__name__] = _impl
