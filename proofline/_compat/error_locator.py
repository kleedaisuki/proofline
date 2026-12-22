"""Compatibility alias for proofline.experiments.error_locator."""

import sys

from proofline.experiments import error_locator as _impl

sys.modules[__name__] = _impl
