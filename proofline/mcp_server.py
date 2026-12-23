"""MCP JSON-RPC transport over stdio (NDJSON and Content-Length framing)."""

from __future__ import annotations

import contextlib
import json
import math
import sys
from typing import TYPE_CHECKING, Any

from proofline import __version__
from proofline.commands.mcp.registry import TOOLS, describe_tools, dispatch

MCP_PROTOCOL_VERSION = "2024-11-05"

__all__ = ["MCP_PROTOCOL_VERSION", "MCP_TOOLS", "handle_mcp_message", "serve_mcp_stdio"]

if TYPE_CHECKING:
    MCP_TOOLS: list[dict[str, Any]]


def __getattr__(name: str) -> Any:
    # Preserve the exported list while respecting request-scoped policy defaults.
    if name == "MCP_TOOLS":
        return describe_tools()
    raise AttributeError(name)


def _execute_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return dispatch(name, args)


def _reject_nonfinite_json(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def _has_lone_surrogate(text: str) -> bool:
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in text)


def handle_mcp_message(msg: Any) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP request dict and return the response dict (or None for notifications)."""
    if not isinstance(msg, dict):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
        }

    has_id = "id" in msg
    raw_id = msg.get("id")
    if (
        has_id
        and raw_id is not None
        and (
            isinstance(raw_id, bool)
            or not isinstance(raw_id, (str, int))
            or (isinstance(raw_id, str) and _has_lone_surrogate(raw_id))
        )
    ):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request: invalid 'id'"},
        }
    req_id = raw_id if has_id else None

    if msg.get("jsonrpc") != "2.0":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32600, "message": "Invalid Request: 'jsonrpc' must be '2.0'"},
        }

    method = msg.get("method")
    if not isinstance(method, str) or not method or _has_lone_surrogate(method):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32600, "message": "Invalid Request: 'method' must be a non-empty string"},
        }

    is_notification = not has_id
    if method.startswith("notifications/") and (is_notification or req_id is None):
        return None

    if "params" in msg and not isinstance(msg["params"], dict):
        if is_notification:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": "Invalid params: expected JSON object"},
        }
    params: dict[str, Any] = msg.get("params") or {}

    if method == "initialize":
        if is_notification:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "proofline", "version": __version__},
            },
        }

    if method == "ping":
        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": describe_tools()}}

    if method == "tools/call":
        tname = params.get("name")
        if not isinstance(tname, str) or not tname.strip():
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'name' must be a non-empty string"},
            }
        if "arguments" in params and not isinstance(params["arguments"], dict):
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'arguments' must be an object"},
            }
        if tname not in TOOLS:
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {tname}"},
            }
        targs: dict[str, Any] = params.get("arguments") or {}
        try:
            with contextlib.redirect_stdout(sys.stderr):
                res = _execute_tool(tname, targs)
            if is_notification:
                return None
            # A valid RPC may still carry an incomplete trace. Keep the structured
            # diagnostics, but signal a tool error instead of presenting it as a valid estimate.
            is_err: bool = bool(res.get("trace_error") or res.get("trace_errors"))
            if tname == "proofline_check":
                from proofline.graph.trace import report_error

                is_err = report_error(res) is not None
            text = json.dumps(res, indent=2, ensure_ascii=False, default=str, allow_nan=False)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": text}],
                    "isError": is_err,
                },
            }
        except (Exception, SystemExit) as exc:
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                },
            }

    if is_notification:
        return None

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_mcp_stdio() -> None:
    """Run the Proofline MCP server over stdin/stdout (supports both NDJSON and Content-Length framing)."""
    stdin_buf = sys.stdin.buffer
    stdout_buf = sys.stdout.buffer
    use_content_length = False

    def _send(obj: dict[str, Any]) -> None:
        try:
            raw = json.dumps(obj, ensure_ascii=False, default=str, allow_nan=False).encode("utf-8")
        except UnicodeEncodeError:
            raw = json.dumps(obj, ensure_ascii=True, default=str, allow_nan=False).encode("ascii")
        if use_content_length:
            hdr = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
            stdout_buf.write(hdr + raw)
        else:
            stdout_buf.write(raw + b"\n")
        stdout_buf.flush()

    max_content_length = 32 * 1024 * 1024
    max_header_line_bytes = 64 * 1024

    while True:
        line = stdin_buf.readline(max_content_length + 1)
        if not line:
            break
        if len(line) > max_content_length:
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {
                        "code": -32600,
                        "message": f"Invalid Request: line exceeds maximum ({max_content_length} bytes); closing framing stream",
                    },
                }
            )
            break
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            use_content_length = True
            if len(line) > max_header_line_bytes:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": f"Invalid Request: header line exceeds maximum ({max_header_line_bytes} bytes); closing framing stream",
                        },
                    }
                )
                break
            try:
                length = int(stripped.split(b":", 1)[1].strip())
            except ValueError as exc:
                hdr_overflow = False
                while True:
                    h = stdin_buf.readline(max_header_line_bytes + 1)
                    if len(h) > max_header_line_bytes:
                        hdr_overflow = True
                        break
                    if not h or h in (b"\r\n", b"\n"):
                        break
                if hdr_overflow:
                    _send(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {
                                "code": -32600,
                                "message": f"Invalid Request: header line exceeds maximum ({max_header_line_bytes} bytes); closing framing stream",
                            },
                        }
                    )
                    break
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    }
                )
                continue
            # Drain remaining header lines until blank line
            hdr_overflow = False
            while True:
                h = stdin_buf.readline(max_header_line_bytes + 1)
                if len(h) > max_header_line_bytes:
                    hdr_overflow = True
                    break
                if not h or h in (b"\r\n", b"\n"):
                    break
            if hdr_overflow:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": f"Invalid Request: header line exceeds maximum ({max_header_line_bytes} bytes); closing framing stream",
                        },
                    }
                )
                break
            if length < 0:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": f"Invalid Request: negative Content-Length ({length})",
                        },
                    }
                )
                continue
            if length == 0:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Parse error: empty Content-Length body"},
                    }
                )
                continue
            if length > max_content_length:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": f"Invalid Request: Content-Length ({length}) exceeds maximum ({max_content_length}); closing framing stream",
                        },
                    }
                )
                break
            try:
                body = stdin_buf.read(length)
            except (OverflowError, MemoryError, OSError) as exc:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": f"Invalid Request: failed reading body ({type(exc).__name__}: {exc})",
                        },
                    }
                )
                continue
            if not body:
                break
        else:
            body = stripped

        def _parse_finite_json_float(tok: str) -> float:
            fv = float(tok)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite JSON float literal {tok!r} is not allowed")
            return fv

        try:
            msg = json.loads(
                body.decode("utf-8"),
                parse_constant=_reject_nonfinite_json,
                parse_float=_parse_finite_json_float,
            )
        except Exception as exc:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
            continue
        try:
            resp = handle_mcp_message(msg)
        except (Exception, SystemExit) as exc:
            safe_id = (
                msg.get("id") if isinstance(msg, dict) and isinstance(msg.get("id"), (str, int)) else None
            )
            resp = {
                "jsonrpc": "2.0",
                "id": safe_id,
                "error": {"code": -32603, "message": f"Internal error: {type(exc).__name__}: {exc}"},
            }
        if resp is not None:
            _send(resp)
