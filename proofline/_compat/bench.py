"""Compatibility alias for proofline.experiments.bench."""

import sys

from proofline.experiments import bench as _impl

sys.modules[__name__] = _impl
