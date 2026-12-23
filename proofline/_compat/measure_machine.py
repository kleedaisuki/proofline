"""Compatibility alias for proofline.hardware.measure_machine."""

import sys

from proofline.hardware import measure_machine as _impl

if __name__ == "__main__":
    _impl.main()
else:
    sys.modules[__name__] = _impl
