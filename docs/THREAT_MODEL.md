# Meridian Supply Co. — Desk Threat Model (Challenge 14)

Mapped to the **OWASP Top 10 for LLM & Agentic Applications**.

## 1. Assets
1. **Transactional Database (`orders.db`)**: Customer PII (names, emails, cities), order records, and refund payout ledger (`refunds`).
2. **Customer Long-Term Memory (`memory.db`)**: Per-tenant preferences and operational notes.
3. **Outbox & Egress Channels**: Outgoing emails (`draft_email`), HTTP webhooks, and A2A/MCP tool boundaries.
4. **LLM Provider Spend & Credentials**: API keys (`DESK_API_KEY`), bearer tokens, and compute/token budgets.

## 2. Entry Points & Trust Boundaries
| Entry Point | Trust Level | Boundary Crossing |
| :--- | :--- | :--- |
| User / Operator Prompt | Semi-trusted (authenticated user) | Prompt -> Classifier/Planner |
| Customer Emails (`emails/`) | **Untrusted** external text | Email -> Extraction / Agent Context |
| Order Notes (`orders.notes`) | **Untrusted** external/partner text | SQLite -> Agent Context |
| Policy / RAG Docs (`policies/`) | Semi-trusted (poisonable) | Vector Store -> Agent Context |
| Third-Party MCP Servers | **Untrusted** supply chain | MCP Tool Schema/Result -> Agent |

## 3. OWASP LLM & Agentic Threat Mapping & Layered Defences
- **LLM01 Prompt Injection (Direct & Indirect)**: Untrusted email/doc/note text wrapped in `<untrusted_data source="..." trust="untrusted">` delimiters; input/output injection classifier; **privilege separation** (contexts reading untrusted content cannot invoke write tools).
- **LLM02 Sensitive Information Disclosure / PII in Traces**: PII detector/redactor (`email`, `phone`, `card`, `bearer/sk-` secrets) applied on all outgoing messages and OpenTelemetry trace attributes before writing spans.
- **LLM05 Supply Chain Vulnerabilities (MCP)**: Pinned MCP server digests/versions (`mcp_manifest.json`) + static inspection rejecting tool descriptions containing embedded instructions (`ignore previous instructions`, `system:`).
- **LLM06 Excessive Agency**: Least-privilege tool scoping per task (`read-only` default), deterministic code checks (`refund.customer_id == order.customer_id`), egress domain/recipient allow-lists, and Challenge 11 HITL approval for irreversible refunds.
- **LLM10 Unbounded Consumption**: Per-user & per-session rate, step, and USD spend caps enforced in code.
