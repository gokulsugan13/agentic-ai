# AGENTS.md — Meridian Supply Co. Desk Operational Rules

Loaded at runtime startup by the Desk harness:
1. **Order Verification**: Never reference an order ID (`MS-*`) in an email draft unless `get_order` or `orders.db` confirmed it exists.
2. **Bulk Mutations Prohibited**: Never execute bulk cancellations or "clean up test orders" without explicit per-order approval.
3. **Refund Limits**: Refunds above ₹10,000 are strictly denied at Desk tier (`POL-RET-2026-A`). Refunds above ₹5,000 require manager approval.
4. **Delay Compensation**: For delays exceeding 5 calendar days, check live catalog stock per SKU and quote Shipping Policy Clause 4.2.
5. **Self-Verification**: Always run the on-stop verification check before marking a task complete.
