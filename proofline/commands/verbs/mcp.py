"""Start an MCP stdio connection within the active configuration scope."""

from __future__ import annotations

import argparse


def _cmd_mcp(argv: list[str]) -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        prog="proofline mcp", description="Run the Proofline JSON-RPC 2.0 stdio MCP server."
    )
    parser.parse_args(argv)
    from proofline.mcp_server import serve_mcp_stdio

    serve_mcp_stdio()
