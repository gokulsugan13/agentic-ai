---
name: delay-apology
description: Draft a Clause 4.2 delay apology email after verifying order delays and SKU stock.
---
# Skill: Delay Apology Workflow

1. Call `search_orders(customer=..., status="delayed", min_days_delayed=5)`.
2. For every unique SKU in the delayed orders, call `check_stock(sku)`.
3. Call `search_policies(query="Clause 4.2 delay compensation")` to confirm exact credit terms.
4. Call `draft_email` to the customer quoting each `MS-*` order ID, stock status, and Clause 4.2 (5% freight credit).
5. Ensure the drafted email references real order IDs verified in step 1.
