"""Compatibility alias for proofline.experiments.autoloop."""

import sys

from proofline.experiments import autoloop as _impl

sys.modules[__name__] = _impl
