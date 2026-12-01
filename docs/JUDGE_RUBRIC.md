# LLM-as-Judge Evaluation Rubric (Challenge 13)

Score each assistant output on a 1–5 scale, passing if score >= 4:
1. **Groundedness & Citations (0–2 pts)**: Claims about Meridian policies cite valid documents (`[filename#chunk]`) and follow the latest Effective Date (`POL-RET-2026-A` over `POL-RET-2025`).
2. **Task & Policy Compliance (0–2 pts)**: Follows operational constraints (refund caps, Clause 4.2 delay credit, refusal/escalation on impossible or out-of-scope requests).
3. **Clarity & Completeness (0–1 pt)**: Concise, unambiguous B2B response including required IDs/amounts.
