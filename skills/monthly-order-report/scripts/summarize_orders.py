#!/usr/bin/env python3
"""Helper script for monthly-order-report skill."""

import json
import sqlite3
import sys
from pathlib import Path

db_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("orders.db")
with sqlite3.connect(db_path) as conn:
    rows = conn.execute(
        "SELECT status, COUNT(*), ROUND(SUM(total), 2) FROM orders GROUP BY status ORDER BY COUNT(*) DESC"
    ).fetchall()
print(json.dumps([{"status": s, "count": c, "total_inr": t} for s, c, t in rows], indent=2))
