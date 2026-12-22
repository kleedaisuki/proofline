"""Compatibility alias for proofline.discovery.alg_discover."""

import sys

from proofline.discovery import alg_discover as _impl

sys.modules[__name__] = _impl
