"""Compatibility alias for proofline.evidence._fp_bounds."""

import sys

from proofline.evidence import _fp_bounds as _impl

sys.modules[__name__] = _impl
