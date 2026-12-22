"""Compatibility alias for proofline.commands.subcommands."""

import sys

from proofline.commands import subcommands as _impl

sys.modules[__name__] = _impl
