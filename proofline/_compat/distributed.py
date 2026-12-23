"""Compatibility alias for proofline.fleet.distributed."""

import sys

from proofline.fleet import distributed as _impl

sys.modules[__name__] = _impl
