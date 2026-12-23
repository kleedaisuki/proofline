"""Compatibility alias for proofline.evidence.hw_evidence."""

import sys

from proofline.evidence import hw_evidence as _impl

sys.modules[__name__] = _impl
