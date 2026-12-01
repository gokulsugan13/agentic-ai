# Desk Production Architecture (Challenge 15)

```mermaid
flowchart LR
    U[B2B Clients / Webhooks] -->|Bearer Auth + Tenant Context| API[Stateless Desk API / SSE]
    API --> GW[AI Gateway: Routing, Fallback, Budgets, Guardrails, Cache]
    GW -->|classify/extract| M1[Small Cheap Model: gpt-4o-mini]
    GW -->|plan/reason| M2[Strong Model: gpt-4o]
    GW -->|outage failover| FB[Fallback Provider]
    API --> Q[Durable Job Queue & Checkpoints]
    Q --> W1[Worker Pool + Per-Session Sandboxes]
    W1 --> MCP[Load-Balanced Stateless MCP Servers 2026-07-28]
    API --> TV[(Tenant-Isolated Vector Store & Memory)]
    W1 --> WF[(Durable HITL Workflows + Orders DB)]
    API --> OBS[OTel Redacted Traces, Metrics, Cost Ledger, Feedback Loop]
```

## Components
1. **Stateless API Service (`src/desk/service/app.py`)**: Exposes SSE chat streaming (`POST /v1/chat/stream`), async background jobs (`POST /v1/jobs`, `GET /v1/jobs/{id}`, `GET /v1/jobs/{id}/events`), approval webhooks (`POST /v1/webhooks/approvals/{run_id}`), cost/metrics endpoints, feedback ingestion, and `/admin` UI.
2. **Identity & Tenant Isolation (`src/desk/service/tenant.py`)**: Propagates `IdentityContext(user_id, tenant_id, scopes)` across API, jobs, vector store, and memory store. Tenant queries enforce mandatory `tenant_id` partitioning.
3. **AI Gateway (`src/desk/service/gateway.py`)**: Routes narrow classification/extraction to `gpt-4o-mini` and planning to `gpt-4o`, fails over transparently from `primary` to `fallback`, enforces guardrails/rate-limits/budgets, caches responses, and logs per-tenant cost to `usage_ledger`.
4. **Workers & Queue (`src/desk/service/jobs.py`)**: Checkpoints multi-step jobs step-by-step in durable storage with per-job sandbox directories (`sandboxes/<job_id>/`) and orphaned-job recovery on worker restart.
5. **Release Process (`src/desk/service/release.py`, `scripts/deploy.sh`)**: Runs unit tests, Ch 13 eval gate, and Ch 14 red-team gate before promoting releases, supporting canary percentages and 1-step rollback.
