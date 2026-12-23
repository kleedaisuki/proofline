"""Compatibility alias for proofline.discovery.accuracy_pareto."""

import sys

from proofline.discovery import accuracy_pareto as _impl

sys.modules[__name__] = _impl
