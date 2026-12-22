"""Compatibility alias for proofline.scheduling.non_gemm_solvers."""

import sys

from proofline.scheduling import non_gemm_solvers as _impl

sys.modules[__name__] = _impl
