"""Compatibility alias for proofline.hardware.calibrate."""

import sys

from proofline.hardware import calibrate as _impl

if __name__ == "__main__":
    _impl.main()
else:
    sys.modules[__name__] = _impl
