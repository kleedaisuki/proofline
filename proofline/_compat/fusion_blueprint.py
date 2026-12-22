"""Compatibility alias for proofline.compiler.fusion_blueprint."""

import sys

from proofline.compiler import fusion_blueprint as _impl

sys.modules[__name__] = _impl
