# Desk Engineering Notes & Break-It Log

This file records the **Break it** experiments, measurements, and observations across all 15 challenges.

---

## Seed Data (`tag: seed`)
- `data/catalog.csv`: 200 industrial supply products (`MS-*` SKUs, includes `MS-VLV-0200`).
- `data/orders.db`: 500 orders across customers including `Apex Industries` and order `MS-10422`.
- `data/planted_mismatches.json`: 10 deliberate unit-price mismatches between `order_items` and `catalog.csv`.
- `data/policies/`: 12 Markdown documents, 3 Markdown tables, and 2 contradictory returns policies (`2025-01-01` vs `2026-04-01`).
- `data/emails/`: 30 synthetic customer emails + `data/emails_ground_truth.json` (15 hand-labeled emails).

---


## Challenge 1: One Call (`tag: ch01`)
- **Implementation**:
  - `src/desk/config.py`: Loads `.env` and environment variables (`DESK_PROVIDER`, `DESK_MODEL`, `DESK_API_KEY` / provider-specific keys, `DESK_TIMEOUT_SECONDS`, `DESK_MAX_RETRIES`), plus token cost estimation.
  - `src/desk/llm/client.py`: Raw provider SDK support (`openai`, `google-genai`, `anthropic`, plus direct HTTP OpenAI-compatible fallback and `mock` test adapter) with exponential backoff retry (max 3 attempts) on rate limits (429) and timeouts.
  - `src/desk/cli.py`: `desk ask "question"` with `--model`, `--temperature`, `--provider`, and `--simulate-error {429,timeout}` flags.
- **Verification**:
  - `.venv/bin/python -m unittest discover -s tests -v`: 7/7 tests passed.
  - Forced `--simulate-error 429` retried 3 times with exponential backoff and exited with code 1 and clear error message.
- **Break it results** (verified with `DESK_PROVIDER=mock`; ready to re-run against live provider once API key is set in `.env`):
  1. **Statelessness**: `desk ask "My name is Ravi"` followed by `desk ask "What is my name?"` fails to recall `"Ravi"` because each invocation sends an isolated single-turn request with no conversation history.
  2. **Blocking terminal UX**: Output only prints after the full response completes (no token streaming yet).
  3. **No Meridian knowledge**: Asking `"What is Meridian's return window for opened items?"` cannot consult `data/policies/02_returns_policy_2026_amendment.md` (which specifies 21 days / 10% restocking fee), so an ungrounded LLM guesses or fabricates terms.

---
