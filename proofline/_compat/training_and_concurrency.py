"""Compatibility alias for proofline.fleet.training_and_concurrency."""

import sys

from proofline.fleet import training_and_concurrency as _impl

sys.modules[__name__] = _impl
