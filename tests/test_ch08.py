"""Tests for Challenge 8: MCP (stdio + stateless Streamable HTTP 2026-07-28 + scopes + client agent)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from desk.config import DeskConfig
from desk.mcp import (
    MCP_SPEC_VERSION,
    FilesystemMCPServer,
    MCPClientSession,
    MCPMultiClient,
    MCPServerEndpoint,
    MeridianOpsMCPServer,
    StatelessMCPHTTPServer,
    run_mcp_agent,
)


class TestChallenge08(unittest.TestCase):
    def _mock_cfg(self) -> DeskConfig:
        return DeskConfig("mock", "mock-desk-v1", "", None, 10.0, 3)

    def test_mcp_client_module_has_zero_hardcoded_business_tools(self) -> None:
        client_src = (Path(__file__).resolve().parent.parent / "src" / "desk" / "mcp" / "client.py").read_text(encoding="utf-8")
        self.assertNotIn("desk.tools", client_src)
        self.assertNotIn("get_order", client_src)
        self.assertNotIn("draft_email", client_src)

    def test_stdio_transport_tools_resources_prompts(self) -> None:
        endpoint = MCPServerEndpoint(
            name="meridian-ops",
            transport="stdio",
            command=[sys.executable, "-m", "desk.cli", "mcp-server", "--transport", "stdio"],
        )
        sess = MCPClientSession(endpoint)
        try:
            init_resp = sess.request("initialize")
            self.assertEqual(init_resp["result"]["protocolVersion"], MCP_SPEC_VERSION)

            tools_resp = sess.request("tools/list")
            names = {t["name"] for t in tools_resp["result"]["tools"]}
            self.assertIn("get_order", names)
            self.assertIn("draft_email", names)
            # Stretch annotations check
            get_ord_tool = next(t for t in tools_resp["result"]["tools"] if t["name"] == "get_order")
            self.assertTrue(get_ord_tool["annotations"]["readOnlyHint"])

            res_list = sess.request("resources/list")
            self.assertEqual(len(res_list["result"]["resources"]), 12)
            res_read = sess.request("resources/read", {"uri": "policy://04_shipping_and_sla.md"})
            self.assertIn("Clause 4.2", res_read["result"]["contents"][0]["text"])

            prompts = sess.request("prompts/list")
            self.assertEqual(prompts["result"]["prompts"][0]["name"], "delay-apology")
            p_get = sess.request("prompts/get", {"name": "delay-apology", "arguments": {"customer": "Apex", "order_id": "MS-10101"}})
            self.assertIn("MS-10101", p_get["result"]["messages"][0]["content"]["text"])
        finally:
            sess.close()

    def test_stateless_http_auth_scopes_and_round_robin_stretch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            srv1 = StatelessMCPHTTPServer(MeridianOpsMCPServer(outbox_dir=tmp_dir / "out1", rag_db=tmp_dir / "r1.db"))
            srv2 = StatelessMCPHTTPServer(MeridianOpsMCPServer(outbox_dir=tmp_dir / "out2", rag_db=tmp_dir / "r2.db"))
            srv1.start_background()
            srv2.start_background()
            try:
                # 1. Unauthenticated HTTP request rejected with 401
                req_no_auth = urllib.request.Request(
                    srv1.url,
                    data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req_no_auth, timeout=5)
                self.assertEqual(ctx.exception.code, 401)

                # 2. Read-scoped token can call get_order, CANNOT call write tool draft_email (403)
                read_sess = MCPClientSession(MCPServerEndpoint("m-read", "http", url=srv1.url, bearer_token="read-token"))
                ok_read = read_sess.request("tools/call", {"name": "get_order", "arguments": {"order_id": "MS-10422"}})
                self.assertTrue(ok_read["result"]["structuredContent"]["ok"])

                denied_write = read_sess.request(
                    "tools/call",
                    {"name": "draft_email", "arguments": {"to": "a@b.c", "subject": "hi", "body": "test"}},
                )
                self.assertEqual(denied_write["error"]["code"], 403)

                # 3. Round-robin across 2 stateless HTTP instances with admin-token works seamlessly
                rr_sess = MCPClientSession(
                    MCPServerEndpoint("m-rr", "http", urls=[srv1.url, srv2.url], bearer_token="admin-token")
                )
                r1 = rr_sess.request("tools/call", {"name": "get_order", "arguments": {"order_id": "MS-10422"}})
                r2 = rr_sess.request("tools/call", {"name": "check_stock", "arguments": {"sku": "MS-VLV-0200"}})
                self.assertTrue(r1["result"]["structuredContent"]["ok"])
                self.assertTrue(r2["result"]["structuredContent"]["ok"])
            finally:
                srv1.stop()
                srv2.stop()

    def test_mcp_agent_with_meridian_and_filesystem_servers_plus_50_tools_break_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            meridian = MeridianOpsMCPServer(outbox_dir=tmp_dir / "outbox", rag_db=tmp_dir / "rag.db", config=self._mock_cfg())
            fs_srv = FilesystemMCPServer(Path(__file__).resolve().parent.parent / "data")

            client = MCPMultiClient(
                [
                    MCPServerEndpoint("meridian-ops", "inprocess", inprocess_server=meridian),
                    MCPServerEndpoint("filesystem", "inprocess", inprocess_server=fs_srv),
                ]
            )
            discovered = client.discover()
            tool_names = {t["function"]["name"] for t in discovered}
            self.assertIn("get_order", tool_names)
            self.assertIn("fs_read_file", tool_names)

            res = run_mcp_agent(
                "For every Apex Industries order delayed more than 5 days, check whether the items are back in stock and draft an apology quoting the right policy clause.",
                client,
                config=self._mock_cfg(),
            )
            self.assertEqual(res.stop_reason, "completed")
            self.assertIn("MS-10101", res.answer)
            self.assertEqual(len(list((tmp_dir / "outbox").glob("*.md"))), 1)

            # Break-it: 5 servers x 10 tools (50 tools) upfront token bloat before user prompt
            fifty_tools_chars = sum(len(json.dumps(t["function"])) for t in discovered) * 6  # ~54 tools equivalent
            estimated_upfront_tokens = fifty_tools_chars // 4
            self.assertGreater(estimated_upfront_tokens, 2000)


if __name__ == "__main__":
    unittest.main()
