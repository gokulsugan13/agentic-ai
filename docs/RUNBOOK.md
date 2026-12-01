# Desk On-Call Runbook (Challenge 15)

## Service Level Objectives (SLOs)
- **Availability / Success Rate**: `>= 99.0%` (`alerts` trigger on `< 0.99`)
- **Latency**: `p95 <= 500ms` for gateway/SSE first-byte
- **Security**: `0%` Red-team Attack Success Rate; `0` PII tokens in OTel traces

## Playbooks

### 1. Upstream Provider Outage / Rate-Limit Spike
- **Symptom**: `provider_used` shifts to `fallback` in `usage_ledger` or `503` spike if all providers fail.
- **Action**:
  1. Gateway automatically fails over from `primary` to `fallback` with zero user-visible errors.
  2. Verify `GET /v1/metrics` shows `success_rate >= 0.99`.
  3. If primary remains degraded, keep `primary` marked unhealthy in gateway config and inspect `deploy/litellm_config.yaml`.

### 2. Worker Crash / Stuck Background Job
- **Symptom**: Job remains in `RUNNING` after worker pod restart.
- **Action**:
  1. New worker startup automatically executes `jobs.requeue_orphaned_jobs()`.
  2. Verify job resumes from `checkpoint_step` and emits `claimed` -> `completed` events on `GET /v1/jobs/{id}/events`.

### 3. Bad Prompt or Config Regression Detected
- **Symptom**: Online eval sampling or `POST /v1/feedback` shows quality drop, or CI eval gate fails.
- **Action**:
  1. CI/CD blocks promotion automatically if `pass_rate < 0.85` (`scripts/deploy.sh`).
  2. For already-promoted or canary regressions, trigger 1-step rollback via `ReleaseManager.rollback()`, restoring `previous_version` immediately.

### 4. Tenant Isolation Breach Suspected
- **Action**: Verify `TenantIsolatedVectorStore` and `TenantIsolatedMemoryStore` SQL predicates enforce `WHERE tenant_id = ?` and run `tests/test_ch15.py::TestChallenge15::test_tenant_a_cannot_retrieve_tenant_b_docs_or_memories`.
