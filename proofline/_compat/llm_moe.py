"""Compatibility alias for proofline.serving.llm_moe."""

import sys

from proofline.serving import llm_moe as _impl

sys.modules[__name__] = _impl
