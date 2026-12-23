"""Compatibility alias for proofline.fleet.cluster_scale."""

import sys

from proofline.fleet import cluster_scale as _impl

sys.modules[__name__] = _impl
