"""Configuration front end: inputs resolve to scoped, immutable snapshots."""

from .documents import ConfigError, to_plain
from .runtime import (
    Catalog,
    Configuration,
    catalog,
    current_config,
    effective_settings,
    invocation_config,
    load_config,
    settings,
    use_config,
)
from .validation import validate_config

__all__ = [
    "Catalog",
    "ConfigError",
    "Configuration",
    "catalog",
    "current_config",
    "effective_settings",
    "invocation_config",
    "load_config",
    "settings",
    "to_plain",
    "use_config",
    "validate_config",
]
