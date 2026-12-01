"""Config-driven MCP client & zero-hardcoded-tool agent runner (Challenge 8)."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from desk.agent.loop import AGENT_SYSTEM_PROMPT, AgentResult, AgentTraceStep
from desk.config import DeskConfig
from desk.llm import call_llm_with_tools
from desk.mcp.server import MCP_SPEC_VERSION


@dataclass(frozen=True)
class MCPServerEndpoint:
    name: str
    transport: str  # "stdio" | "http" | "inprocess"
    command: list[str] | None = None
    url: str | None = None
    urls: list[str] | None = None  # optional round-robin URLs (Stretch)
    bearer_token: str | None = None
    inprocess_server: Any = None


class MCPClientSession:
    """Speaks MCP JSON-RPC 2.0 over stdio subprocess, stateless HTTP, or in-process."""

    def __init__(self, endpoint: MCPServerEndpoint) -> None:
        self.endpoint = endpoint
        self._proc: subprocess.Popen[str] | None = None
        self._req_id = 0
        self._rr_index = 0

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _ensure_stdio(self) -> subprocess.Popen[str]:
        if self._proc is None:
            if not self.endpoint.command:
                raise ValueError(f"stdio MCP endpoint '{self.endpoint.name}' requires command")
            self._proc = subprocess.Popen(
                self.endpoint.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        return self._proc

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = {"jsonrpc": "2.0", "id": self._next_id(), "method": method, "params": params or {}}
        if self.endpoint.transport == "inprocess":
            return self.endpoint.inprocess_server.handle_jsonrpc(payload)
        if self.endpoint.transport == "stdio":
            proc = self._ensure_stdio()
            assert proc.stdin and proc.stdout
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"MCP stdio server '{self.endpoint.name}' closed unexpectedly.")
            return json.loads(line)
        if self.endpoint.transport == "http":
            urls = self.endpoint.urls or ([self.endpoint.url] if self.endpoint.url else [])
            if not urls:
                raise ValueError(f"http MCP endpoint '{self.endpoint.name}' requires url")
            target_url = urls[self._rr_index % len(urls)]
            self._rr_index += 1
            headers = {
                "Content-Type": "application/json",
                "MCP-Protocol-Version": MCP_SPEC_VERSION,
            }
            if self.endpoint.bearer_token:
                headers["Authorization"] = f"Bearer {self.endpoint.bearer_token}"
            req = urllib.request.Request(
                target_url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                return {"jsonrpc": "2.0", "id": payload["id"], "error": {"code": exc.code, "message": body}}
        raise ValueError(f"Unsupported transport '{self.endpoint.transport}'")

    def close(self) -> None:
        if self._proc is not None:
            for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            self._proc.terminate()
            self._proc.wait(timeout=3)
            self._proc = None


class MCPMultiClient:
    """Discovers tools/resources/prompts across multiple configured MCP servers."""

    def __init__(self, endpoints: list[MCPServerEndpoint]) -> None:
        self.sessions: dict[str, MCPClientSession] = {e.name: MCPClientSession(e) for e in endpoints}
        self.tool_to_server: dict[str, str] = {}
        self.discovered_tools: list[dict[str, Any]] = []

    @classmethod
    def from_config_file(cls, path: Path) -> MCPMultiClient:
        raw = json.loads(path.read_text(encoding="utf-8"))
        endpoints = []
        for name, cfg in raw.get("mcpServers", {}).items():
            endpoints.append(
                MCPServerEndpoint(
                    name=name,
                    transport=cfg.get("transport", "stdio"),
                    command=cfg.get("command"),
                    url=cfg.get("url"),
                    urls=cfg.get("urls"),
                    bearer_token=cfg.get("bearerToken"),
                )
            )
        return cls(endpoints)

    def discover(self) -> list[dict[str, Any]]:
        self.tool_to_server.clear()
        self.discovered_tools.clear()
        for srv_name, sess in self.sessions.items():
            sess.request("initialize", {"protocolVersion": MCP_SPEC_VERSION})
            res = sess.request("tools/list")
            for tool in res.get("result", {}).get("tools", []):
                tname = tool["name"]
                self.tool_to_server[tname] = srv_name
                self.discovered_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tname,
                            "description": tool.get("description", ""),
                            "parameters": tool.get("inputSchema", {"type": "object", "properties": {}}),
                        },
                        "_mcp_server": srv_name,
                        "_annotations": tool.get("annotations", {}),
                    }
                )
        return self.discovered_tools

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [{"type": "function", "function": t["function"]} for t in self.discovered_tools]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        srv_name = self.tool_to_server.get(name)
        if not srv_name:
            return {"ok": False, "error": f"Tool '{name}' was not discovered from any MCP server."}
        resp = self.sessions[srv_name].request("tools/call", {"name": name, "arguments": arguments})
        if "error" in resp:
            return {"ok": False, "error": resp["error"].get("message", str(resp["error"]))}
        res = resp.get("result", {})
        if "structuredContent" in res:
            return res["structuredContent"]
        txt = "".join(c.get("text", "") for c in res.get("content", []))
        try:
            return json.loads(txt)
        except Exception:
            return {"ok": not res.get("isError", False), "text": txt}

    def close(self) -> None:
        for sess in self.sessions.values():
            sess.close()


def run_mcp_agent(
    goal: str,
    mcp_client: MCPMultiClient,
    *,
    config: DeskConfig | None = None,
    max_steps: int = 12,
    token_budget: int = 30000,
    max_identical_calls: int = 2,
    tool_transport: Callable | None = None,
) -> AgentResult:
    """Run Desk agent using ONLY MCP-discovered tools (zero hard-coded business tools)."""
    cfg = config or DeskConfig.from_env()
    if not mcp_client.discovered_tools:
        mcp_client.discover()
    schemas = mcp_client.openai_schemas()

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": goal},
    ]
    trace: list[AgentTraceStep] = []
    seen_calls: Counter[tuple[str, str]] = Counter()
    t0 = time.perf_counter()
    total_in = 0
    total_out = 0
    total_cost = 0.0
    steps = 0

    def _finish(ans: str, reason: str) -> AgentResult:
        return AgentResult(
            answer=ans,
            stop_reason=reason,
            steps_taken=steps,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            total_cost_usd=round(total_cost, 6),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            trace=trace,
        )

    while steps < max_steps and (total_in + total_out) < token_budget:
        steps += 1
        turn = call_llm_with_tools(messages, schemas, config=cfg, tool_transport=tool_transport)
        step_tok = turn.input_tokens + turn.output_tokens
        total_in += turn.input_tokens
        total_out += turn.output_tokens
        total_cost += turn.estimated_cost_usd

        if not turn.tool_calls:
            return _finish(turn.text, "completed")

        for tc in turn.tool_calls:
            sig = (tc.name, json.dumps(tc.arguments, sort_keys=True))
            seen_calls[sig] += 1
            if seen_calls[sig] >= max_identical_calls:
                return _finish(f"Stopped on repeated tool call: {tc.name}", "repeated_call")

        messages.append(
            {
                "role": "assistant",
                "content": turn.text,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in turn.tool_calls
                ],
            }
        )

        for tc in turn.tool_calls:
            t_call0 = time.perf_counter()
            res = mcp_client.call_tool(tc.name, tc.arguments)
            serialized = json.dumps(res)
            trace.append(
                AgentTraceStep(
                    step=steps,
                    tool=tc.name,
                    arguments=tc.arguments,
                    result_size=len(serialized.encode("utf-8")),
                    ok=bool(res.get("ok", True)),
                    tokens_used=step_tok,
                    duration_ms=(time.perf_counter() - t_call0) * 1000.0,
                )
            )
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": serialized}
            )

    reason = "max_steps" if steps >= max_steps else "token_budget"
    return _finish(f"Stopped on {reason} after {steps} step(s).", reason)
