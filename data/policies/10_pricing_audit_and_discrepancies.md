# Meridian Supply Co. — Quarterly Pricing Audit & Discrepancy Resolution

- **Document ID**: POL-AUD-2026
- **Effective Date**: 2026-04-15

## 1. Catalog Integrity Standard
Every billed line item in `orders.db` must match the authoritative unit price in `catalog.csv` at order creation (excluding documented bulk tier discounts).

## 2. Mismatch Classification & Remediation
During quarterly audits:
- **Overcharges** (`billed_unit_price > catalog_unit_price`): Flag as `OVERCHARGE`, compute `(billed - catalog) * quantity`, and issue a credit memo or refund (subject to ₹5,000 / ₹10,000 approval thresholds).
- **Undercharges** (`billed_unit_price < catalog_unit_price`): Flag as `UNDERCHARGE` for Finance review; do not retroactively re-bill Enterprise accounts without account-manager sign-off.
