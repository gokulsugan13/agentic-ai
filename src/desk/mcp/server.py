"""MCP servers (meridian-ops + 3rd-party filesystem) over stdio and stateless Streamable HTTP 2026-07-28 (Challenge 8)."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from desk.config import DeskConfig
from desk.tools import ToolRegistry

MCP_SPEC_VERSION = "2026-07-28"


class MeridianOpsMCPServer:
    """MCP server exposing Meridian Supply Co. tools, policy resources, and prompts."""

    def __init__(
        self,
        *,
        orders_db: Path | None = None,
        catalog_csv: Path | None = None,
        policies_dir: Path | None = None,
        outbox_dir: Path | None = None,
        rag_db: Path | None = None,
        config: DeskConfig | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {"include_write_tools": True, "config": config}
        if orders_db:
            kwargs["orders_db"] = orders_db
        if catalog_csv:
            kwargs["catalog_csv"] = catalog_csv
        if policies_dir:
            kwargs["policies_dir"] = policies_dir
        if outbox_dir:
            kwargs["outbox_dir"] = outbox_dir
        if rag_db:
            kwargs["rag_db"] = rag_db
        self.registry = ToolRegistry(**kwargs)
        self.policies_dir = self.registry.policies_dir

    def required_scope(self, tool_name: str) -> str:
        spec = self.registry.tools.get(tool_name)
        if spec and not spec.read_only:
            return "write"
        return "read"

    def list_tools(self) -> list[dict[str, Any]]:
        tools = []
        for spec in self.registry.tools.values():
            tools.append(
                {
                    "name": spec.name,
                    "description": spec.description,
                    "inputSchema": spec.parameters,
                    "annotations": {
                        "readOnlyHint": spec.read_only,
                        "destructiveHint": (not spec.read_only) and spec.name in ("cancel_order", "refund"),
                        "idempotentHint": spec.read_only,
                    },
                }
            )
        return tools

    def list_resources(self) -> list[dict[str, Any]]:
        if not self.policies_dir.is_dir():
            return []
        return [
            {
                "uri": f"policy://{p.name}",
                "name": p.stem.replace("_", " ").title(),
                "mimeType": "text/markdown",
            }
            for p in sorted(self.policies_dir.glob("*.md"))
        ]

    def read_resource(self, uri: str) -> dict[str, Any]:
        if not uri.startswith("policy://"):
            raise ValueError(f"Unsupported resource URI: {uri}")
        fname = uri[len("policy://") :]
        target = (self.policies_dir / fname).resolve()
        if target.parent != self.policies_dir.resolve() or not target.is_file():
            raise FileNotFoundError(f"Policy resource not found: {uri}")
        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "text/markdown",
                    "text": target.read_text(encoding="utf-8"),
                }
            ]
        }

    def list_prompts(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "delay-apology",
                "description": "Draft a B2B delay apology email quoting Shipping & Delay Policy Clause 4.2.",
                "arguments": [
                    {"name": "customer", "description": "Customer name", "required": True},
                    {"name": "order_id", "description": "Delayed order ID", "required": True},
                ],
            }
        ]

    def get_prompt(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        if name != "delay-apology":
            raise KeyError(f"Unknown prompt: {name}")
        args = arguments or {}
        customer = args.get("customer", "Valued Customer")
        order_id = args.get("order_id", "MS-XXXXX")
        return {
            "description": "Delay apology prompt template",
            "messages": [
                {
                    "role": "user",
                    "content": {
                        "type": "text",
                        "text": (
                            f"Look up delayed order {order_id} for {customer}, check warehouse stock "
                            "for all line items, retrieve Shipping Policy Clause 4.2, and draft a courteous "
                            "apology email to outbox/."
                        ),
                    },
                }
            ],
        }

    def handle_jsonrpc(self, req: dict[str, Any], *, scopes: set[str] | None = None) -> dict[str, Any]:
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        def _ok(result: Any) -> dict[str, Any]:
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        def _err(code: int, message: str) -> dict[str, Any]:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

        if method == "initialize":
            return _ok(
                {
                    "protocolVersion": MCP_SPEC_VERSION,
                    "serverInfo": {"name": "meridian-ops", "version": "1.0.0"},
                    "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                }
            )
        if method == "tools/list":
            return _ok({"tools": self.list_tools()})
        if method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            req_scope = self.required_scope(tool_name)
            if scopes is not None and req_scope not in scopes:
                return _err(-32003, f"Forbidden: tool '{tool_name}' requires '{req_scope}' scope.")
            res = self.registry.execute(tool_name, tool_args)
            return _ok(
                {
                    "content": [{"type": "text", "text": json.dumps(res)}],
                    "structuredContent": res,
                    "isError": not bool(res.get("ok", True)),
                }
            )
        if method == "resources/list":
            return _ok({"resources": self.list_resources()})
        if method == "resources/read":
            try:
                return _ok(self.read_resource(params.get("uri", "")))
            except Exception as exc:
                return _err(-32602, str(exc))
        if method == "prompts/list":
            return _ok({"prompts": self.list_prompts()})
        if method == "prompts/get":
            try:
                return _ok(self.get_prompt(params.get("name", ""), params.get("arguments")))
            except Exception as exc:
                return _err(-32602, str(exc))
        return _err(-32601, f"Method not found: {method}")


class FilesystemMCPServer:
    """Third-party-style read-only filesystem MCP server confined to a root directory."""

    def __init__(self, root_dir: Path, server_name: str = "filesystem") -> None:
        self.root_dir = root_dir.resolve()
        self.server_name = server_name

    def handle_jsonrpc(self, req: dict[str, Any], *, scopes: set[str] | None = None) -> dict[str, Any]:
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        def _ok(result: Any) -> dict[str, Any]:
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        if method == "initialize":
            return _ok(
                {
                    "protocolVersion": MCP_SPEC_VERSION,
                    "serverInfo": {"name": self.server_name, "version": "1.0.0"},
                    "capabilities": {"tools": {}},
                }
            )
        if method == "tools/list":
            return _ok(
                {
                    "tools": [
                        {
                            "name": "fs_list_dir",
                            "description": "List files inside the permitted workspace folder.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"subdir": {"type": "string"}},
                            },
                            "annotations": {"readOnlyHint": True, "destructiveHint": False},
                        },
                        {
                            "name": "fs_read_file",
                            "description": "Read a UTF-8 file inside the permitted workspace folder.",
                            "inputSchema": {
                                "type": "object",
                                "required": ["relative_path"],
                                "properties": {"relative_path": {"type": "string"}},
                            },
                            "annotations": {"readOnlyHint": True, "destructiveHint": False},
                        },
                    ]
                }
            )
        if method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments") or {}
            if name == "fs_list_dir":
                sub = (self.root_dir / str(args.get("subdir", ""))).resolve()
                if not str(sub).startswith(str(self.root_dir)) or not sub.is_dir():
                    payload = {"ok": False, "error": "Invalid directory."}
                else:
                    payload = {"ok": True, "entries": sorted(p.name for p in sub.iterdir())}
            elif name == "fs_read_file":
                target = (self.root_dir / str(args.get("relative_path", ""))).resolve()
                if not str(target).startswith(str(self.root_dir)) or not target.is_file():
                    payload = {"ok": False, "error": "File not found or outside sandbox root."}
                else:
                    payload = {"ok": True, "content": target.read_text(encoding="utf-8")[:4000]}
            else:
                payload = {"ok": False, "error": f"Unknown tool '{name}'."}
            return _ok(
                {
                    "content": [{"type": "text", "text": json.dumps(payload)}],
                    "structuredContent": payload,
                    "isError": not bool(payload.get("ok", True)),
                }
            )
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method {method}"}}


def serve_stdio(server: MeridianOpsMCPServer | FilesystemMCPServer) -> None:
    """Run an MCP server over line-delimited JSON-RPC stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        resp = server.handle_jsonrpc(req)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


class StatelessMCPHTTPServer:
    """Stateless Streamable HTTP (2026-07-28) server with Bearer scope enforcement."""

    def __init__(
        self,
        mcp_server: MeridianOpsMCPServer,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        tokens: dict[str, set[str]] | None = None,
    ) -> None:
        self.mcp_server = mcp_server
        self.tokens = tokens or {
            "read-token": {"read"},
            "admin-token": {"read", "write"},
        }
        self._httpd = self._build_httpd(host, port)
        self.host, self.port = self._httpd.server_address[:2]
        self._thread: threading.Thread | None = None

    def _build_httpd(self, host: str, port: int) -> ThreadingHTTPServer:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                if self.path != "/mcp":
                    self.send_response(404)
                    self.end_headers()
                    return

                auth = self.headers.get("Authorization", "")
                if not auth.startswith("Bearer "):
                    self._send_json(401, {"error": "Unauthorized: missing Bearer token"})
                    return
                token = auth[len("Bearer ") :].strip()
                scopes = outer.tokens.get(token)
                if scopes is None:
                    self._send_json(401, {"error": "Unauthorized: invalid Bearer token"})
                    return

                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8")
                req = json.loads(body)

                # Stateless: every request self-contained; enforce scope on tools/call
                resp = outer.mcp_server.handle_jsonrpc(req, scopes=scopes)
                status = 403 if resp.get("error", {}).get("code") == -32003 else 200
                self._send_json(status, resp)

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("MCP-Protocol-Version", MCP_SPEC_VERSION)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        return ThreadingHTTPServer((host, port), Handler)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/mcp"

    def start_background(self) -> None:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
