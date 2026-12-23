"""Compatibility alias for proofline.evidence.ptx_verify."""

import sys

from proofline.evidence import ptx_verify as _impl

sys.modules[__name__] = _impl
