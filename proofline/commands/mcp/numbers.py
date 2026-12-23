"""Project a shared numeric domain onto an MCP field name."""

from __future__ import annotations

from typing import Any


class NumericFields:
    """Fields share one configured key and one range for both schema and decoding."""

    def __init__(self, section: str, *common: str, **wire_to_setting: str) -> None:
        self.section: str = section
        self.fields: dict[str, str] = {key: key for key in common} | wire_to_setting

    def schema(self, policy: dict[str, Any]) -> dict[str, Any]:
        from proofline.config.domains import numeric_domain

        return {
            wire: numeric_domain(self.section, key).schema(default=policy[key])
            for wire, key in self.fields.items()
        }

    def decode(self, args: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
        from proofline.config.domains import numeric_domain

        # A supplied null is an invalid number. Only omission inherits policy,
        # whose values are already validated when its configuration is loaded.
        return {
            wire: numeric_domain(self.section, key).parse(args[wire], wire) if wire in args else policy[key]
            for wire, key in self.fields.items()
        }
