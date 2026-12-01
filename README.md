# Desk — Meridian Supply Co. Customer-Operations Assistant

Built progressively across the 15 challenges in *Agentic AI Engineering: 15 Progressive Coding Challenges*.

## Structure
- `data/catalog.csv`: ~200 industrial supply products (`MS-VLV-0200`, etc.)
- `data/orders.db`: SQLite database with ~500 orders, line items, customers, and 10 planted pricing mismatches
- `data/policies/`: 12 Markdown policy documents (including tables and two contradictory effective-dated documents)
- `data/emails/`: 30 customer emails (including multi-intent and word-described products)
- `src/desk/`: Progressive implementation of Desk (`ch01` through `ch15`)
- `NOTES.md`: Challenge logs, metrics, and **Break it** experiment results

## Setup
```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --no-build-isolation --no-deps -e .
cp .env.example .env
```
