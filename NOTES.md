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

## Challenge 2: Conversation (`tag: ch02`)
- **Implementation**:
  - `src/desk/llm/client.py`: Added `call_llm_messages` and `stream_llm_chat` for OpenAI, OpenAI-compat HTTP SSE, Gemini, Anthropic, and streaming mock transport.
  - `src/desk/chat.py`: `ChatSession` + `run_chat_loop` with streaming output, `CHAT_SYSTEM_PROMPT` ("if you don't know, say so"), `/reset`, `/save <name>`, `/load <name>`, `/tokens`, per-turn & running token totals, sliding-window truncation, and Stretch pinning of system prompt + first user turn.
  - `src/desk/cli.py`: Added `desk chat` subcommand (`--max-tokens`, `--no-pin-first`, `--load`, `--sessions-dir`).
- **Verification**:
  - `unittest discover`: 13/13 tests passed (including `test_ch01` + `test_ch02`).
  - Interactive `desk chat` smoke test verified streaming, follow-up context, and `/save`.
- **Break it results**:
  1. **Unstructured prose output**: Asking chat to extract order lines from 5 customer emails yields free-form prose/markdown bullets whose format varies across runs and cannot be reliably parsed via `json.loads(...)`. (Motivates Challenge 3: Structured Outputs.)
  2. **40-turn forgetting**: In a 40-turn chat with `max_history_tokens=300` and pinning disabled, turn 2 (`secret code MERIDIAN-42`) is evicted by the sliding window and forgotten at turn 41. (Parked for Challenge 9: Context Engineering & Memory.)

---
