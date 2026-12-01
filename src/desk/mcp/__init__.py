"""Model Context Protocol (MCP) server and client modules (Challenge 8)."""

from .client import MCPClientSession, MCPMultiClient, MCPServerEndpoint, run_mcp_agent
from .server import (
    MCP_SPEC_VERSION,
    FilesystemMCPServer,
    MeridianOpsMCPServer,
    StatelessMCPHTTPServer,
    serve_stdio,
)

__all__ = [
    "MCP_SPEC_VERSION",
    "FilesystemMCPServer",
    "MCPClientSession",
    "MCPMultiClient",
    "MCPServerEndpoint",
    "MeridianOpsMCPServer",
    "StatelessMCPHTTPServer",
    "run_mcp_agent",
    "serve_stdio",
]
