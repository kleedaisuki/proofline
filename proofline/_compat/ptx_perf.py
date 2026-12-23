"""Compatibility alias for proofline.evidence.ptx_perf."""

import sys

from proofline.evidence import ptx_perf as _impl

sys.modules[__name__] = _impl
