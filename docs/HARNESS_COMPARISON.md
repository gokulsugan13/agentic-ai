# Custom Harness vs Off-the-Shelf Agent Harness SDKs (Challenge 10 Stretch)

A comparative evaluation of Desk's custom runtime harness (`src/desk/harness/`) against off-the-shelf harness SDKs (Google ADK, OpenAI Agents SDK, Claude Agent SDK, LangChain Deep Agents).

## What Off-the-Shelf Harness SDKs Give You for Free
1. **Standardized Tool & Handoff Primitives**: Built-in tool-schema serialization, structured input/output parsing, and multi-agent handoffs without hand-rolled JSON adapters.
2. **Pre-Built Session & State Abstractions**: Turn-level persistence, streaming event adapters, and UI/playground inspectors work out of the box.
3. **Ecosystem Integrations**: Native MCP connectors, tracing exporters (OpenTelemetry / LangSmith / Arize), and guardrails middleware.

## What You Give Up (and Why Desk's Custom Harness Was Worth Building First)
1. **Fine-Grained Argument-Level Policy Gates**: Off-the-shelf SDKs rarely express domain-specific rules like *"allow `refund` <= ₹5,000, ask between ₹5,001–₹10,000, deny > ₹10,000"* cleanly without writing custom middleware hooks anyway.
2. **Exact Crash-Recovery Semantics**: Writing our own append-only JSONL event log makes `kill -9` + `--resume <session_id>` completely transparent — we know down to the exact tool-call boundary what re-runs vs replays.
3. **Zero-Trust Sandbox Guarantees**: Off-the-shelf agent SDKs often delegate code execution to host `exec` or require paid cloud sandboxes; our explicit workspace mount + no-network / no-`$HOME` isolation keeps security boundaries auditable in ~70 lines.
4. **Prompt & Context Transparency**: No hidden system-prompt wrappers inflating token counts or silently altering `AGENTS.md` and lazy `SKILL.md` loading.

## Recommendation
Use a **custom thin policy/hook/sandbox layer** for security boundaries and domain invariants (permissions, egress, deterministic argument checks), and adopt a **durable workflow engine** (Challenge 11) where business processes require strict step ordering and multi-day human approvals.
