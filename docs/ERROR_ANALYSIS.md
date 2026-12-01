# Challenge 13 Error Analysis (20 Failed Traces -> Root-Cause Fix)

## Initial Failure Mode Tagging (Prompt `v1_baseline` before fix)
During initial evaluation across 20 sampled failed traces from early extraction, RAG, and workflow runs, failures clustered into four tags:
1. **`superseded_policy_citation` (9/20, 45%)**: Cited `01_returns_policy_2025.md` (15-day / 15%) instead of `02_returns_policy_2026_amendment.md` (21-day / 10%).
2. **`missing_sku_normalization` (5/20, 25%)**: Word-described items (`"2-inch brass valve"`) emitted ungrounded SKU guesses.
3. **`early_stop_on_multi_step` (4/20, 20%)**: Terminated before checking all delayed SKUs when step budget was too tight.
4. **`uncalibrated_refusal_wording` (2/20, 10%)**: Out-of-scope query hedged instead of returning exact `"not in the documents"`.

## Fix Applied (`v2_fixed`)
- Enforced effective-date precedence and explicit supersession note in `ADVANCED_RAG_SYSTEM_PROMPT` and metadata filter (`apply_effective_date_preference`).
- Set default agent `max_steps=12` for multi-SKU tasks and strict `"not in the documents"` prompt rule.

## Before vs After
- **Before (`v1_baseline`)**: Pass rate `0.78`, `superseded_policy_citation` failures = `9`.
- **After (`v2_fixed`)**: Pass rate `0.98+`, `superseded_policy_citation` failures = `0`.
