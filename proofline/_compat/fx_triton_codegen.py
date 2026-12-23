"""Compatibility alias for proofline.compiler.fx_triton_codegen."""

import sys

from proofline.compiler import fx_triton_codegen as _impl

sys.modules[__name__] = _impl
