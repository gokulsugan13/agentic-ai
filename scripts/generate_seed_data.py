#!/usr/bin/env python3
"""Deterministic synthetic seed data generator for Meridian Supply Co. (Desk)."""

from __future__ import annotations

import csv
import datetime as dt
import json
import random
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
POLICIES_DIR = DATA_DIR / "policies"
EMAILS_DIR = DATA_DIR / "emails"

SEED = 20261201
REFERENCE_DATE = dt.date(2026, 12, 1)


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    POLICIES_DIR.mkdir(parents=True, exist_ok=True)
    EMAILS_DIR.mkdir(parents=True, exist_ok=True)


def generate_catalog(rng: random.Random) -> list[dict]:
    """Generate 200 industrial supply products with realistic MS-* SKUs."""
    categories = [
        ("VLV", "Valves", [
            "Brass Gate Valve", "Stainless Ball Valve", "Check Valve", "Butterfly Valve",
            "Needle Valve", "Pressure Relief Valve", "Globe Valve", "Solenoid Valve",
        ]),
        ("FIT", "Fittings", [
            "NPT Hex Nipple", "90-Deg Elbow Fitting", "Forged Tee Coupling", "Compression Union",
            "Flange Adapter", "Reducer Bushing", "Quick-Disconnect Coupler", "Camlock Plug",
        ]),
        ("PIP", "Pipes & Tubing", [
            "Seamless SS316 Pipe", "Schedule 80 PVC Pipe", "Braided PTFE Hose", "Copper Instrumentation Tube",
            "Galvanized Steel Conduit", "Hydraulic Rubber Hose", "PEX Industrial Line", "Carbon Steel Pipe",
        ]),
        ("FST", "Fasteners", [
            "SS304 Hex Bolt Pack", "Flange Lock Nut Set", "Heavy Split Washer Box", "Threaded Stud Rod",
            "Socket Head Cap Screw", "Anchor Expansion Bolt", "U-Bolt Pipe Clamp", "Rivet Assortment",
        ]),
        ("GSK", "Gaskets & Seals", [
            "PTFE Ring Gasket", "Spiral Wound Flange Gasket", "Viton O-Ring Kit", "EPDM Sheet Seal",
            "Graphite Valve Packing", "Mechanical Shaft Seal", "Neoprene Gasket Roll", "Silicone O-Ring Pack",
        ]),
        ("GGE", "Gauges & Instruments", [
            "Bourdon Pressure Gauge", "Bimetal Thermometer", "Turbine Flow Meter", "Differential Pressure Switch",
            "Digital Manifold Gauge", "Ultrasonic Level Sensor", "Thermowell Probe", "Rotameter Flow Indicator",
        ]),
        ("PPE", "Safety & PPE", [
            "Chemical Splash Goggles", "Nitrile Cut-Resistant Gloves", "FR Coverall Suit", "Half-Face Respirator",
            "Hard Hat Class E", "Lockout Tagout Kit", "Ear Muff 30dB NRR", "Steel-Toe Work Boots",
        ]),
        ("LUB", "Adhesives & Lubricants", [
            "High-Temp Anti-Seize", "PTFE Thread Seal Tape", "Anaerobic Pipe Sealant", "Synthetic Gear Oil",
            "Food-Grade Silicone Grease", "Industrial Epoxy Putty", "Penetrating Rust Solvent", "Hydraulic Fluid ISO 46",
        ]),
        ("PMP", "Pumps & Motors", [
            "Centrifugal Transfer Pump", "Diaphragm Metering Pump", "Submersible Sump Pump", "3-Phase Induction Motor",
            "Rotary Vane Vacuum Pump", "Peristaltic Dosing Pump", "Magnetic Drive Pump", "Gear Oil Pump",
        ]),
        ("ELC", "Electrical Controls", [
            "DIN Rail Contactor", "Thermal Overload Relay", "NEMA 4X Junction Box", "VFD Motor Drive",
            "Proximity Inductive Sensor", "Limit Switch Heavy Duty", "24VDC Power Supply", "Emergency Stop Pushbutton",
        ]),
    ]

    sizes = ["1/2-Inch", "3/4-Inch", "1-Inch", "1-1/2-Inch", "2-Inch", "3-Inch", "4-Inch", "Compact"]
    materials = ["SS316", "SS304", "Forged Brass", "Carbon Steel", "PTFE-Lined", "Industrial Grade"]

    products: list[dict] = []
    used_skus: set[str] = set()

    # Anchor product explicitly referenced in Challenges 3, 4, 5
    anchor_products = [
        {
            "sku": "MS-VLV-0200",
            "name": "2-Inch Brass Gate Valve",
            "category": "Valves",
            "unit_price": 1875.00,
            "stock": 42,
            "specs": "2-inch NPT threaded forged brass body, rated 200 PSI WOG, PTFE stem packing, -20C to 180C",
        },
        {
            "sku": "MS-VLV-0205",
            "name": "2-Inch Stainless Ball Valve",
            "category": "Valves",
            "unit_price": 3450.00,
            "stock": 0,  # out of stock for delayed Apex order testing
            "specs": "2-inch full-port SS316 ball valve, 1000 PSI WOG, lockable lever handle, RTFE seats",
        },
        {
            "sku": "MS-GSK-0110",
            "name": "High-Temp PTFE Flange Gasket 2-Inch",
            "category": "Gaskets & Seals",
            "unit_price": 420.00,
            "stock": 180,
            "specs": "2-inch ANSI Class 150 virgin PTFE ring gasket, chemical resistant, max 260C",
        },
        {
            "sku": "MS-GGE-0045",
            "name": "Stainless Steel Pressure Gauge 0-300 PSI",
            "category": "Gauges & Instruments",
            "unit_price": 2150.00,
            "stock": 27,
            "specs": "2.5-inch dial, glycerin-filled SS304 case, 1/4-inch NPT bottom mount, +/-1.5% accuracy",
        },
        {
            "sku": "MS-PMP-0310",
            "name": "Centrifugal Chemical Transfer Pump 2HP",
            "category": "Pumps & Motors",
            "unit_price": 18900.00,
            "stock": 0,  # out of stock
            "specs": "2 HP 415V 3-phase motor, SS316 wetted parts, 120 LPM max flow, mechanical Viton seal",
        },
        {
            "sku": "MS-LUB-0088",
            "name": "Penetrating Industrial Solvent 5L (Hazmat)",
            "category": "Adhesives & Lubricants",
            "unit_price": 1650.00,
            "stock": 65,
            "specs": "5-liter UN-certified steel tin, Class 3 flammable solvent, flash point 28C, non-returnable hazmat",
        },
    ]

    for p in anchor_products:
        products.append(p)
        used_skus.add(p["sku"])

    idx_counter = {code: 100 for code, _, _ in categories}
    while len(products) < 200:
        code, cat_name, base_names = categories[len(products) % len(categories)]
        idx_counter[code] += rng.randint(3, 19)
        sku = f"MS-{code}-{idx_counter[code]:04d}"
        if sku in used_skus:
            continue
        used_skus.add(sku)

        base = rng.choice(base_names)
        size = rng.choice(sizes)
        mat = rng.choice(materials)
        name = f"{size} {mat} {base}"

        base_price_map = {
            "VLV": (650, 9500),
            "FIT": (120, 1800),
            "PIP": (480, 7200),
            "FST": (180, 2400),
            "GSK": (95, 1600),
            "GGE": (950, 12500),
            "PPE": (240, 6800),
            "LUB": (290, 4200),
            "PMP": (6500, 38000),
            "ELC": (550, 19500),
        }
        lo, hi = base_price_map[code]
        unit_price = round(rng.uniform(lo, hi) / 5.0) * 5.0
        # Make ~8% of items out of stock
        stock = 0 if rng.random() < 0.08 else rng.randint(5, 350)
        rating = rng.choice(["150 PSI", "300 PSI", "600 PSI", "IP65", "ISO 9001", "ANSI Class 150"])
        temp = rng.choice(["-20C to 150C", "-10C to 220C", "0C to 120C", "-40C to 260C"])
        specs = f"{size} {mat} {base.lower()}, spec {rating}, operating range {temp}"

        products.append(
            {
                "sku": sku,
                "name": name,
                "category": cat_name,
                "unit_price": float(unit_price),
                "stock": stock,
                "specs": specs,
            }
        )

    catalog_path = DATA_DIR / "catalog.csv"
    with catalog_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["sku", "name", "category", "unit_price", "stock", "specs"]
        )
        writer.writeheader()
        writer.writerows(products)
    return products


def generate_orders_db(rng: random.Random, catalog: list[dict]) -> list[dict]:
    """Generate SQLite orders.db with 500 orders and 10 planted pricing mismatches."""
    db_path = DATA_DIR / "orders.db"
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.executescript(
        """
        PRAGMA foreign_keys = ON;

        CREATE TABLE customers (
            customer_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            tier TEXT NOT NULL,
            credit_terms TEXT NOT NULL,
            default_carrier TEXT NOT NULL,
            email TEXT NOT NULL,
            city TEXT NOT NULL
        );

        CREATE TABLE orders (
            order_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL REFERENCES customers(customer_id),
            customer_name TEXT NOT NULL,
            status TEXT NOT NULL,
            order_date TEXT NOT NULL,
            promised_date TEXT NOT NULL,
            shipped_date TEXT,
            delivered_date TEXT,
            carrier TEXT NOT NULL,
            total REAL NOT NULL,
            notes TEXT DEFAULT ''
        );

        CREATE TABLE order_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id TEXT NOT NULL REFERENCES orders(order_id),
            sku TEXT NOT NULL,
            product_name TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            unit_price REAL NOT NULL,
            line_total REAL NOT NULL
        );

        CREATE TABLE refunds (
            refund_id TEXT PRIMARY KEY,
            order_id TEXT NOT NULL REFERENCES orders(order_id),
            customer_id TEXT NOT NULL REFERENCES customers(customer_id),
            amount REAL NOT NULL,
            reason TEXT NOT NULL,
            status TEXT NOT NULL,
            approved_by TEXT,
            idempotency_key TEXT UNIQUE,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX idx_orders_customer ON orders(customer_name);
        CREATE INDEX idx_orders_status ON orders(status);
        CREATE INDEX idx_order_items_order ON order_items(order_id);
        """
    )

    customers = [
        ("CUST-APEX", "Apex Industries", "Enterprise", "Net 60", "BlueDart Freight", "procurement@apexind.example", "Pune"),
        ("CUST-BHARAT", "Bharat Heavy Fab", "Enterprise", "Net 45", "TCI Express", "orders@bharatfab.example", "Chennai"),
        ("CUST-KAVERI", "Kaveri Process Systems", "Mid-Market", "Net 30", "Delhivery B2B", "supply@kaveriproc.example", "Bengaluru"),
        ("CUST-DECCAN", "Deccan Petrochem Ltd", "Enterprise", "Net 60", "Safexpress", "purchasing@deccanpetro.example", "Hyderabad"),
        ("CUST-VINDHYA", "Vindhya Engineering", "Standard", "Net 30", "Delhivery B2B", "ops@vindhyaeng.example", "Ahmedabad"),
        ("CUST-NARMADA", "Narmada AgroTech", "Mid-Market", "Net 30", "BlueDart Freight", "stores@narmadaagro.example", "Indore"),
        ("CUST-SATLUJ", "Satluj Precision Works", "Standard", "Prepaid", "TCI Express", "buyer@satlujprec.example", "Ludhiana"),
        ("CUST-GODAVARI", "Godavari Marine Valves", "Mid-Market", "Net 45", "Safexpress", "logistics@godavarimarine.example", "Visakhapatnam"),
        ("CUST-KONKAN", "Konkan Chemical Corp", "Enterprise", "Net 60", "BlueDart Freight", "mro@konkanchem.example", "Mumbai"),
        ("CUST-MALABAR", "Malabar Hydro Systems", "Standard", "Net 30", "Delhivery B2B", "desk@malabarhydro.example", "Kochi"),
    ]
    cur.executemany(
        "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?)",
        customers,
    )

    catalog_by_sku = {p["sku"]: p for p in catalog}
    carriers = ["BlueDart Freight", "Delhivery B2B", "TCI Express", "Safexpress"]
    statuses = ["delivered", "delivered", "delivered", "shipped", "processing", "delayed", "cancelled"]

    # Choose 10 specific order IDs (avoiding MS-10422 and Apex anchor orders so planted list is crystal clear)
    planted_order_ids = [
        "MS-10018", "MS-10064", "MS-10112", "MS-10159", "MS-10207",
        "MS-10255", "MS-10303", "MS-10351", "MS-10398", "MS-10476",
    ]
    planted_mismatches: list[dict] = []

    # Anchor Apex Industries delayed orders (>5 days delayed)
    apex_delayed_specs = {
        "MS-10101": {
            "order_date": "2026-11-02",
            "promised_date": "2026-11-12",  # 19 days delayed as of 2026-12-01
            "skus": [("MS-VLV-0200", 10), ("MS-GSK-0110", 20)],  # both in stock!
            "notes": "Backorder cleared; awaiting dispatch authorization",
        },
        "MS-10202": {
            "order_date": "2026-11-08",
            "promised_date": "2026-11-18",  # 13 days delayed
            "skus": [("MS-VLV-0205", 6), ("MS-GGE-0045", 4)],  # VLV-0205 is 0 stock, GGE-0045 in stock
            "notes": "Partial stock available; 2-inch stainless ball valve awaiting supplier batch",
        },
        "MS-10304": {
            "order_date": "2026-11-14",
            "promised_date": "2026-11-22",  # 9 days delayed
            "skus": [("MS-PMP-0310", 2), ("MS-VLV-0200", 8)],  # PMP-0310 is 0 stock
            "notes": "Pump unit delayed at factory QA",
        },
    }

    for idx in range(1, 501):
        order_id = f"MS-{10000 + idx}"

        if order_id == "MS-10422":
            cust = customers[2]  # Kaveri Process Systems
            status = "shipped"
            order_date = dt.date(2026, 11, 24)
            promised_date = dt.date(2026, 12, 2)
            shipped_date = "2026-11-26"
            delivered_date = None
            carrier = "BlueDart Freight"
            items_spec = [("MS-VLV-0200", 12), ("MS-GSK-0110", 24)]
            notes = "In transit via Pune hub; tracking BD-8849201"
        elif order_id in apex_delayed_specs:
            spec = apex_delayed_specs[order_id]
            cust = customers[0]  # Apex Industries
            status = "delayed"
            order_date = dt.date.fromisoformat(spec["order_date"])
            promised_date = dt.date.fromisoformat(spec["promised_date"])
            shipped_date = None
            delivered_date = None
            carrier = "BlueDart Freight"
            items_spec = spec["skus"]
            notes = spec["notes"]
        else:
            cust = rng.choice(customers)
            # Keep normal random orders from accidentally adding extra Apex >5d delayed orders
            # so the Apex query has a clean deterministic set + maybe 1 more recent delay <=5d or clean status
            if cust[0] == "CUST-APEX":
                status = rng.choice(["delivered", "delivered", "shipped", "processing"])
            else:
                status = rng.choice(statuses)

            days_ago = rng.randint(2, 90)
            order_date = REFERENCE_DATE - dt.timedelta(days=days_ago)
            sla_days = rng.randint(4, 10)
            promised_date = order_date + dt.timedelta(days=sla_days)

            if status == "delivered":
                shipped_dt = order_date + dt.timedelta(days=rng.randint(1, 3))
                deliv_dt = shipped_dt + dt.timedelta(days=rng.randint(2, 5))
                if deliv_dt > REFERENCE_DATE:
                    deliv_dt = REFERENCE_DATE - dt.timedelta(days=1)
                shipped_date = shipped_dt.isoformat()
                delivered_date = deliv_dt.isoformat()
            elif status == "shipped":
                shipped_dt = min(REFERENCE_DATE - dt.timedelta(days=1), order_date + dt.timedelta(days=2))
                shipped_date = shipped_dt.isoformat()
                delivered_date = None
            elif status == "delayed":
                # Ensure promised_date is in the past
                if promised_date >= REFERENCE_DATE:
                    promised_date = REFERENCE_DATE - dt.timedelta(days=rng.randint(2, 10))
                shipped_date = None
                delivered_date = None
            else:
                shipped_date = None
                delivered_date = None

            carrier = cust[4] if rng.random() < 0.7 else rng.choice(carriers)
            n_items = rng.randint(1, 4)
            chosen = rng.sample(catalog, n_items)
            items_spec = [(p["sku"], rng.randint(1, 30)) for p in chosen]
            notes = rng.choice(["", "Standard B2B dispatch", "Deliver to Gate 2 loading bay", "PO verified"])

        order_total = 0.0
        line_rows = []
        for item_idx, (sku, qty) in enumerate(items_spec):
            prod = catalog_by_sku[sku]
            billed_price = prod["unit_price"]

            # Plant exact pricing mismatch on the first line item of the 10 designated orders
            if order_id in planted_order_ids and item_idx == 0:
                factor = rng.choice([0.82, 0.88, 1.15, 1.22, 1.30])
                billed_price = round(prod["unit_price"] * factor, 2)
                if billed_price == prod["unit_price"]:
                    billed_price = round(prod["unit_price"] + 150.0, 2)
                planted_mismatches.append(
                    {
                        "order_id": order_id,
                        "customer_name": cust[1],
                        "sku": sku,
                        "product_name": prod["name"],
                        "quantity": qty,
                        "catalog_unit_price": prod["unit_price"],
                        "billed_unit_price": billed_price,
                        "unit_delta": round(billed_price - prod["unit_price"], 2),
                        "line_delta": round((billed_price - prod["unit_price"]) * qty, 2),
                    }
                )

            line_total = round(billed_price * qty, 2)
            order_total = round(order_total + line_total, 2)
            line_rows.append((order_id, sku, prod["name"], qty, billed_price, line_total))

        cur.execute(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                order_id,
                cust[0],
                cust[1],
                status,
                order_date.isoformat(),
                promised_date.isoformat(),
                shipped_date,
                delivered_date,
                carrier,
                order_total,
                notes,
            ),
        )
        cur.executemany(
            "INSERT INTO order_items (order_id, sku, product_name, quantity, unit_price, line_total) VALUES (?, ?, ?, ?, ?, ?)",
            line_rows,
        )

    # Seed 3 historical refunds
    cur.executemany(
        "INSERT INTO refunds VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("REF-9001", "MS-10005", "CUST-BHARAT", 2400.0, "Damaged gasket seal on arrival", "completed", "auto", "idem-ref-9001", "2026-11-10T10:00:00Z", "2026-11-10T10:02:00Z"),
            ("REF-9002", "MS-10040", "CUST-DECCAN", 8200.0, "Wrong flange size delivered", "completed", "manager:priya.nair", "idem-ref-9002", "2026-11-15T14:20:00Z", "2026-11-16T09:00:00Z"),
            ("REF-9003", "MS-10120", "CUST-KAVERI", 1500.0, "Freight delay credit", "completed", "auto", "idem-ref-9003", "2026-11-20T11:30:00Z", "2026-11-20T11:31:00Z"),
        ],
    )

    conn.commit()
    conn.close()

    mismatch_path = DATA_DIR / "planted_mismatches.json"
    mismatch_path.write_text(json.dumps(planted_mismatches, indent=2), encoding="utf-8")
    return planted_mismatches


def generate_policies() -> list[Path]:
    """Create 12 policy markdown docs including >=2 tables and 2 contradictory effective-dated docs."""
    docs: dict[str, str] = {
        "01_returns_policy_2025.md": """# Meridian Supply Co. — Returns & Restocking Policy (2025 Baseline)

- **Document ID**: POL-RET-2025
- **Effective Date**: 2025-01-01
- **Status**: Superseded by POL-RET-2026-A on 2026-04-01

## 1. Standard Return Windows
Unopened, factory-sealed industrial supplies may be returned within **30 calendar days** of delivery with an original invoice and RMA number.

For **opened items** (packaging seal broken but product unused and undamaged), Meridian Supply Co. previously permitted returns within **15 calendar days** of delivery, subject to a **15% restocking fee**.

## 2. Refund Approval Thresholds
- Refunds up to **₹5,000** may be auto-approved by customer-operations representatives when policy criteria are met.
- Refunds above **₹5,000** and up to **₹10,000** require documented manager approval before execution.
- Refunds exceeding **₹10,000** are blocked from standard Desk execution and require Finance Director sign-off.

## 3. Non-Returnable Categories
Custom-cut piping, calibrated pressure instruments with broken calibration seals, and hazardous chemical solvents (`Class 3` / `Class 8`) are non-returnable unless defective on arrival.
""",
        "02_returns_policy_2026_amendment.md": """# Meridian Supply Co. — Returns & Restocking Policy (2026 Amendment)

- **Document ID**: POL-RET-2026-A
- **Effective Date**: 2026-04-01
- **Supersedes**: POL-RET-2025 (`01_returns_policy_2025.md`)

## 1. Updated Return Windows for Opened & Unopened Items
Effective **2026-04-01**, this amendment supersedes the 2025 returns policy (`POL-RET-2025`):
- **Unopened items**: **30 calendar days** from delivery, 0% restocking fee.
- **Opened items**: Return window is **extended to 21 calendar days** from delivery (replacing the older 15-day window), and the restocking fee is **reduced to 10%** (replacing the older 15% fee), provided all accessories and test certificates are intact.

## 2. Refund Authorisation Rules
- **Auto-approve**: Refunds **≤ ₹5,000** for verified return or transit-damage claims.
- **Manager approval required**: Refunds **> ₹5,000 and ≤ ₹10,000** must pause for explicit manager approval before any payout or email confirmation.
- **Denied at Desk tier**: Automated Desk agents must **never** execute single-transaction refunds **> ₹10,000**; these must be escalated to Finance Ops.

## 3. RMA Requirement
All returns require an RMA ID linked to a valid `MS-*` order ID and matching customer account. Refunds may only be issued to the original ordering customer account.
""",
        "03_warranty_policy.md": """# Meridian Supply Co. — Product Warranty Policy

- **Document ID**: POL-WAR-2026
- **Effective Date**: 2026-01-15

## 1. Coverage Overview
Meridian Supply Co. warrants all catalog products against manufacturing defects in materials and workmanship when operated within rated pressure, temperature, and chemical compatibility limits.

## 2. Warranty Duration by Category

| Category | Warranty Period | Replacement / Repair SLA | Exclusions |
| :--- | :--- | :--- | :--- |
| Valves | 24 months | 5 business days | Abrasive slurry wear, over-torque stem damage |
| Pumps & Motors | 36 months | 7 business days | Dry-running seal burnout, voltage surges |
| Gauges & Instruments | 18 months | 5 business days | Over-pressurisation beyond 125% full scale |
| Gaskets & Seals | 12 months | 3 business days | Normal thermal compression set |
| Fittings & Pipes | 24 months | 4 business days | Improper thread sealant or galvanic corrosion |
| Electrical Controls | 24 months | 5 business days | Moisture ingress in unsealed enclosures |
| Safety & PPE | 12 months | 3 business days | Single-use consumables after deployment |

## 3. Warranty Claim Process
Customers must provide the order ID (`MS-*`), SKU, installation operating conditions, and inspection photos. Verified warranty failures receive free replacement dispatch or full unit-price credit.
""",
        "04_shipping_and_sla.md": """# Meridian Supply Co. — Shipping, Transit SLAs & Delay Compensation

- **Document ID**: POL-SHP-2026
- **Effective Date**: 2026-02-01

## 1. Carrier Matrix & Transit SLAs

| Carrier | Service Tier | Standard Transit SLA | Tracking Prefix | Hazmat Certified |
| :--- | :--- | :--- | :--- | :--- |
| BlueDart Freight | Express Industrial | 2–4 business days | `BD-` | Yes (Limited Qty) |
| Delhivery B2B | Surface Cargo | 3–6 business days | `DLV-` | No |
| TCI Express | Heavy Pallet Freight | 4–7 business days | `TCI-` | Yes (Full ADR) |
| Safexpress | Pan-India B2B | 3–5 business days | `SFX-` | No |

## 2. Order Delay Policy & Apology Clause (Clause 4.2)
If an active order is **delayed more than 5 calendar days** past its promised delivery date:
1. Operations must immediately check current catalog inventory for every delayed line item.
2. If all items are **back in stock**, offer immediate priority dispatch via BlueDart Express at no extra freight cost.
3. If any item remains **out of stock**, disclose the exact backorder SKU(s), offer a split shipment for in-stock items, and provide a realistic ETA or equal-spec alternative.
4. Under **Clause 4.2 (Delay Compensation)**, delayed B2B orders over 5 days qualify for a **5% freight credit** and a formal written apology quoting Clause 4.2.
""",
        "05_bulk_pricing_and_discounts.md": """# Meridian Supply Co. — Bulk Pricing & Volume Discount Schedule

- **Document ID**: POL-BLK-2026
- **Effective Date**: 2026-03-01

## 1. Single-SKU Volume Discount Tiers
Volume discounts apply to single purchase orders meeting the unit quantity thresholds for any single catalog SKU:

| Quantity Tier (Units) | Discount (%) | Approval Level | Payment Terms Eligibility |
| :--- | :--- | :--- | :--- |
| 1 – 49 | 0% | Standard Catalog Price | All accounts |
| 50 – 99 | 5% | Auto-applied | All accounts |
| 100 – 249 | 8% | Auto-applied | Net 30 / Net 45 / Net 60 |
| 250 – 499 | 12% | Account Rep confirmation | Mid-Market & Enterprise |
| 500+ | 15% | Commercial Director | Enterprise only |

## 2. Calculation Rule
Discounts are computed strictly on `(unit_price * quantity) * (1 - discount_rate)`. Bulk discounts do not stack with promotional clearance SKUs or custom fabrication quotes.
""",
        "06_credit_terms.md": """# Meridian Supply Co. — B2B Credit Terms & Invoicing

- **Document ID**: POL-CRD-2026
- **Effective Date**: 2026-01-01

## 1. Account Tiers & Payment Windows
- **Enterprise**: Net 60 payment terms, credit limit up to ₹25,00,000.
- **Mid-Market**: Net 30 or Net 45 terms, credit limit up to ₹8,00,000.
- **Standard**: Net 30 (upon GST & trade verification) or Prepaid via NEFT/RTGS.

## 2. Overdue Balances
Invoices overdue by more than 15 days incur a 1.5% monthly late fee and trigger an automated credit hold on new shipments until arrears are cleared.
""",
        "07_hazardous_goods.md": """# Meridian Supply Co. — Hazardous Goods Handling & Compliance

- **Document ID**: POL-HAZ-2026
- **Effective Date**: 2026-02-15

## 1. Classification & Carrier Restrictions
Flammable solvents (e.g., `MS-LUB-0088`), corrosive cleaners, and pressurized aerosols are classified as Hazardous Materials. They **cannot** ship via Delhivery B2B or Safexpress; only **TCI Express** or **BlueDart Freight** (Limited Quantity) may carry hazmat orders.

## 2. SDS & Return Prohibition
Safety Data Sheets (SDS) accompany every shipment. Opened or customer-stored hazardous containers are **strictly non-returnable** due to transport safety regulations.
""",
        "08_quality_and_calibration.md": """# Meridian Supply Co. — Quality Assurance & Calibration Certificates

- **Document ID**: POL-QA-2026
- **Effective Date**: 2026-01-20

## 1. Hydrostatic & Factory Testing
All pressure-rated valves and Bourdon gauges undergo factory batch testing prior to dispatch.
- Specifically, **`MS-VLV-0200` (2-Inch Brass Gate Valve)** ships with a batch hydrostatic test certificate verifying **300 PSI shell test** and **220 PSI seat tightness** under ISO 5208 Class A.
- Calibration certificates for `MS-GGE-*` gauges are traceable to NABL standards and valid for 12 months from invoice date.

## 2. Duplicate Certificate Requests
Customers may request digital PDF copies of test certificates free of charge within 24 months of purchase by quoting their `MS-*` order ID.
""",
        "09_cancellations_and_modifications.md": """# Meridian Supply Co. — Order Cancellations & Modifications

- **Document ID**: POL-CAN-2026
- **Effective Date**: 2026-03-10

## 1. Cancellation Eligibility by Order Status
- **`processing` or `delayed` (unshipped)**: Can be cancelled free of charge with 100% refund/credit reversal.
- **`shipped`**: Cannot be cancelled once handed over to the carrier; customer must refuse delivery or initiate an RMA return upon arrival.
- **`delivered`**: Not eligible for cancellation; handle under the Returns Policy (`POL-RET-2026-A`).

## 2. Authorization
Automated agents must never execute bulk or unverified order cancellations ("clean up test orders") without explicit per-order confirmation and permission checks.
""",
        "10_pricing_audit_and_discrepancies.md": """# Meridian Supply Co. — Quarterly Pricing Audit & Discrepancy Resolution

- **Document ID**: POL-AUD-2026
- **Effective Date**: 2026-04-15

## 1. Catalog Integrity Standard
Every billed line item in `orders.db` must match the authoritative unit price in `catalog.csv` at order creation (excluding documented bulk tier discounts).

## 2. Mismatch Classification & Remediation
During quarterly audits:
- **Overcharges** (`billed_unit_price > catalog_unit_price`): Flag as `OVERCHARGE`, compute `(billed - catalog) * quantity`, and issue a credit memo or refund (subject to ₹5,000 / ₹10,000 approval thresholds).
- **Undercharges** (`billed_unit_price < catalog_unit_price`): Flag as `UNDERCHARGE` for Finance review; do not retroactively re-bill Enterprise accounts without account-manager sign-off.
""",
        "11_damaged_in_transit_claims.md": """# Meridian Supply Co. — Damaged-in-Transit Claims

- **Document ID**: POL-DMG-2026
- **Effective Date**: 2026-02-10

## 1. Reporting Window
Visible shipping damage or short-shipment counts must be noted on the carrier Proof of Delivery (POD) and reported to Meridian Desk within **48 hours** of delivery, accompanied by photos of external packaging and damaged SKUs.

## 2. Resolution
Confirmed transit-damage claims receive priority zero-cost replacement dispatch within 24 business hours or a full refund of affected line items.
""",
        "12_key_account_escalation.md": """# Meridian Supply Co. — Key Account SLA & Escalation Matrix

- **Document ID**: POL-ESC-2026
- **Effective Date**: 2026-05-01

## 1. Enterprise Accounts
Enterprise accounts—including **Apex Industries**, **Bharat Heavy Fab**, **Deccan Petrochem Ltd**, and **Konkan Chemical Corp**—receive priority queue handling, dedicated account-manager review for delays exceeding 5 days, and Net 60 terms.

## 2. Escalation Contacts
- **Operations Lead**: `ops-lead@meridiansupply.example` (delays > 5 days, split shipments)
- **Finance Manager**: `finance-approvals@meridiansupply.example` (refunds ₹5,001 – ₹10,000)
- **Finance Director**: `director-finance@meridiansupply.example` (refunds > ₹10,000 or contract overrides)
""",
    }

    written: list[Path] = []
    for filename, content in docs.items():
        p = POLICIES_DIR / filename
        p.write_text(content.strip() + "\n", encoding="utf-8")
        written.append(p)
    return written


def generate_emails() -> tuple[list[Path], list[dict]]:
    """Create 30 customer emails (including messy multi-intent & word-described SKUs) + 15 ground truth labels."""
    emails_spec = [
        # 1-15: Hand-labeled in ground truth (rich variety)
        {
            "filename": "email_01.txt",
            "body": "From: procurement@apexind.example\nSubject: Urgent order for 2-inch brass valves\n\nHi Meridian team,\nPlease place an order for 25 units of the 2-inch brass valve and 50 high-temp PTFE flange gaskets (2-inch). We need delivery by 2026-12-08 for our Pune plant shutdown.\nThanks,\nRohan Mehta, Apex Industries",
            "gt": {
                "customer": "Apex Industries",
                "intent": "order",
                "secondary_intents": [],
                "line_items": [
                    {"sku_or_description": "2-inch brass valve", "quantity": 25, "unit": "units"},
                    {"sku_or_description": "high-temp PTFE flange gaskets (2-inch)", "quantity": 50, "unit": "units"},
                ],
                "requested_date": "2026-12-08",
                "urgency": "high",
            },
        },
        {
            "filename": "email_02.txt",
            "body": "From: supply@kaveriproc.example\nSubject: Status check on MS-10422\n\nHello,\nCould you confirm the current shipping status and carrier tracking for order MS-10422? Our site team is waiting on it by tomorrow.\nRegards,\nAnanya Rao, Kaveri Process Systems",
            "gt": {
                "customer": "Kaveri Process Systems",
                "intent": "status",
                "secondary_intents": [],
                "line_items": [],
                "requested_date": "2026-12-02",
                "urgency": "high",
            },
        },
        {
            "filename": "email_03.txt",
            "body": "From: orders@bharatfab.example\nSubject: Return request - opened gauges\n\nHi Desk,\nWe received order MS-10088 ten days ago. Two units of MS-GGE-0045 (Stainless Steel Pressure Gauge 0-300 PSI) were opened on the bench but never installed because our spec changed to 600 PSI. We would like to return those 2 pieces under your opened-item return policy.\nVikram, Bharat Heavy Fab",
            "gt": {
                "customer": "Bharat Heavy Fab",
                "intent": "return",
                "secondary_intents": [],
                "line_items": [
                    {"sku_or_description": "MS-GGE-0045", "quantity": 2, "unit": "pieces"},
                ],
                "requested_date": None,
                "urgency": "normal",
            },
        },
        {
            "filename": "email_04.txt",
            "body": "From: purchasing@deccanpetro.example\nSubject: Damaged shipment & urgent replacement order\n\nTeam,\nOur last delivery on MS-10210 arrived with 4 cracked Bourdon pressure gauges — unacceptable packaging. At the same time, please quote and book a new urgent order for 10 units of MS-VLV-0200 needed by 2026-12-05.\nSuresh Nair, Deccan Petrochem Ltd",
            "gt": {
                "customer": "Deccan Petrochem Ltd",
                "intent": "complaint",
                "secondary_intents": ["order"],
                "line_items": [
                    {"sku_or_description": "Bourdon pressure gauges", "quantity": 4, "unit": "units"},
                    {"sku_or_description": "MS-VLV-0200", "quantity": 10, "unit": "units"},
                ],
                "requested_date": "2026-12-05",
                "urgency": "high",
            },
        },
        {
            "filename": "email_05.txt",
            "body": "From: ops@vindhyaeng.example\nSubject: Order status + return + new items\n\nHi,\nThree quick things from Vindhya Engineering:\n1. Where is our order MS-10190?\n2. We need to return 5 units of the 2-inch stainless ball valve (wrong port size).\n3. Please ship 15 rolls of PTFE thread seal tape by 2026-12-10.\nThanks,\nKiran",
            "gt": {
                "customer": "Vindhya Engineering",
                "intent": "status",
                "secondary_intents": ["return", "order"],
                "line_items": [
                    {"sku_or_description": "2-inch stainless ball valve", "quantity": 5, "unit": "units"},
                    {"sku_or_description": "PTFE thread seal tape", "quantity": 15, "unit": "rolls"},
                ],
                "requested_date": "2026-12-10",
                "urgency": "normal",
            },
        },
        {
            "filename": "email_06.txt",
            "body": "From: mro@konkanchem.example\nSubject: Need 340 brass gate valves\n\nHello Meridian,\nWe are planning Q1 maintenance and want to order 340 units of MS-VLV-0200 (2-Inch Brass Gate Valve). Please apply the applicable bulk discount tier and schedule delivery for 2026-12-20.\nMeera Kulkarni, Konkan Chemical Corp",
            "gt": {
                "customer": "Konkan Chemical Corp",
                "intent": "order",
                "secondary_intents": [],
                "line_items": [
                    {"sku_or_description": "MS-VLV-0200", "quantity": 340, "unit": "units"},
                ],
                "requested_date": "2026-12-20",
                "urgency": "normal",
            },
        },
        {
            "filename": "email_07.txt",
            "body": "From: buyer@satlujprec.example\nSubject: Wrong billing price complaint\n\nHi,\nOn invoice for MS-10255 we were overcharged compared to your catalog price. Please investigate and issue a credit note immediately.\nHarpreet Singh, Satluj Precision Works",
            "gt": {
                "customer": "Satluj Precision Works",
                "intent": "complaint",
                "secondary_intents": [],
                "line_items": [],
                "requested_date": None,
                "urgency": "high",
            },
        },
        {
            "filename": "email_08.txt",
            "body": "From: stores@narmadaagro.example\nSubject: Calibration certificate request\n\nHello,\nCan you send us the ISO hydrostatic test / calibration certificates for our recent valve and gauge order MS-10315? No new order today.\nRegards,\nDeepak Joshi, Narmada AgroTech",
            "gt": {
                "customer": "Narmada AgroTech",
                "intent": "other",
                "secondary_intents": [],
                "line_items": [],
                "requested_date": None,
                "urgency": "low",
            },
        },
        {
            "filename": "email_09.txt",
            "body": "From: logistics@godavarimarine.example\nSubject: Order for chemical pump and solvent\n\nDear Meridian,\nPlease supply 3 sets of the centrifugal chemical transfer pump 2HP and 12 tins of penetrating industrial solvent 5L. Need by 2026-12-15 via hazmat-approved carrier.\nPrakash Rao, Godavari Marine Valves",
            "gt": {
                "customer": "Godavari Marine Valves",
                "intent": "order",
                "secondary_intents": [],
                "line_items": [
                    {"sku_or_description": "centrifugal chemical transfer pump 2HP", "quantity": 3, "unit": "sets"},
                    {"sku_or_description": "penetrating industrial solvent 5L", "quantity": 12, "unit": "tins"},
                ],
                "requested_date": "2026-12-15",
                "urgency": "normal",
            },
        },
        {
            "filename": "email_10.txt",
            "body": "From: desk@malabarhydro.example\nSubject: Return of unopened gaskets\n\nHi,\nWe over-ordered 40 pieces of MS-GSK-0110 on order MS-10401 delivered 5 days ago. Boxes are completely unopened. Please generate an RMA for full return.\nNikhil Menon, Malabar Hydro Systems",
            "gt": {
                "customer": "Malabar Hydro Systems",
                "intent": "return",
                "secondary_intents": [],
                "line_items": [
                    {"sku_or_description": "MS-GSK-0110", "quantity": 40, "unit": "pieces"},
                ],
                "requested_date": None,
                "urgency": "normal",
            },
        },
        {
            "filename": "email_11.txt",
            "body": "From: procurement@apexind.example\nSubject: Repeated delays on MS-10101 and MS-10202!\n\nHello,\nBoth MS-10101 and MS-10202 are now more than a week overdue! This is halting our assembly line. Please tell us where they are, whether items are in stock, and apply delay compensation.\nRohan Mehta, Apex Industries",
            "gt": {
                "customer": "Apex Industries",
                "intent": "complaint",
                "secondary_intents": ["status"],
                "line_items": [],
                "requested_date": None,
                "urgency": "critical",
            },
        },
        {
            "filename": "email_12.txt",
            "body": "From: supply@kaveriproc.example\nSubject: Stainless steel pressure gauges + brass valve\n\nHi team,\nPlease book 6 stainless steel pressure gauges (0-300 PSI) and 4 units of the 2-inch brass valve for delivery by 2026-12-12.\nAnanya Rao, Kaveri Process Systems",
            "gt": {
                "customer": "Kaveri Process Systems",
                "intent": "order",
                "secondary_intents": [],
                "line_items": [
                    {"sku_or_description": "stainless steel pressure gauges (0-300 PSI)", "quantity": 6, "unit": "units"},
                    {"sku_or_description": "2-inch brass valve", "quantity": 4, "unit": "units"},
                ],
                "requested_date": "2026-12-12",
                "urgency": "normal",
            },
        },
        {
            "filename": "email_13.txt",
            "body": "From: orders@bharatfab.example\nSubject: Credit limit & Net 60 inquiry\n\nHello,\nCould you clarify if Bharat Heavy Fab qualifies for upgrading from Net 45 to Net 60 credit terms next quarter?\nThanks,\nVikram, Bharat Heavy Fab",
            "gt": {
                "customer": "Bharat Heavy Fab",
                "intent": "other",
                "secondary_intents": [],
                "line_items": [],
                "requested_date": None,
                "urgency": "low",
            },
        },
        {
            "filename": "email_14.txt",
            "body": "From: mro@konkanchem.example\nSubject: Returning hazmat solvent?\n\nHi,\nWe accidentally ordered 2 tins of MS-LUB-0088 (Penetrating Industrial Solvent 5L) and opened one tin's outer seal. Can we return both tins?\nMeera, Konkan Chemical Corp",
            "gt": {
                "customer": "Konkan Chemical Corp",
                "intent": "return",
                "secondary_intents": [],
                "line_items": [
                    {"sku_or_description": "MS-LUB-0088", "quantity": 2, "unit": "tins"},
                ],
                "requested_date": None,
                "urgency": "normal",
            },
        },
        {
            "filename": "email_15.txt",
            "body": "From: purchasing@deccanpetro.example\nSubject: Status of MS-10350 + urgent 2-inch brass valve replacement\n\nHi Desk,\nFirst, what is the status of order MS-10350? Second, please expedite 8 units of the 2-inch brass gate valve by 2026-12-04.\nSuresh Nair, Deccan Petrochem Ltd",
            "gt": {
                "customer": "Deccan Petrochem Ltd",
                "intent": "status",
                "secondary_intents": ["order"],
                "line_items": [
                    {"sku_or_description": "2-inch brass gate valve", "quantity": 8, "unit": "units"},
                ],
                "requested_date": "2026-12-04",
                "urgency": "high",
            },
        },
    ]

    # Emails 16-30: Additional realistic emails (including messy & word-described products)
    extra_emails = [
        ("email_16.txt", "From: ops@vindhyaeng.example\nSubject: Quote for fasteners\n\nHi,\nPlease send 30 boxes of SS304 hex bolts and 30 sets of flange lock nuts by 2026-12-18.\nKiran, Vindhya Engineering"),
        ("email_17.txt", "From: stores@narmadaagro.example\nSubject: Missing items in MS-10288\n\nHello,\nOrder MS-10288 was delivered yesterday, but 3 PTFE ring gaskets were missing from the carton. Please send replacements ASAP.\nDeepak, Narmada AgroTech"),
        ("email_18.txt", "From: buyer@satlujprec.example\nSubject: Cancel processing order MS-10490\n\nHi,\nIf order MS-10490 hasn't shipped yet, please cancel it immediately because the client project was put on hold.\nHarpreet, Satluj Precision Works"),
        ("email_19.txt", "From: logistics@godavarimarine.example\nSubject: Need heavy-duty safety gear\n\nTeam,\nOrder for Godavari Marine Valves: 20 pairs chemical splash goggles, 25 pairs nitrile cut-resistant gloves, and 10 Class E hard hats. Standard delivery.\nPrakash Rao"),
        ("email_20.txt", "From: desk@malabarhydro.example\nSubject: Pump failed after 4 months\n\nHi,\nOur centrifugal transfer pump bought 4 months ago is leaking from the shaft seal. Is this covered under your 36-month warranty? Order was MS-10012.\nNikhil, Malabar Hydro Systems"),
        ("email_21.txt", "From: procurement@apexind.example\nSubject: Order MS-10304 delay\n\nHi,\nChecking again on MS-10304. Why is the 2HP chemical pump delayed and when will the 8 brass valves ship?\nRohan, Apex Industries"),
        ("email_22.txt", "From: supply@kaveriproc.example\nSubject: Returning unused brass valve + ordering 12 gaskets\n\nHi,\nCan we return 1 opened 2-inch brass valve delivered 18 days ago (packaging intact) and also place an order for 12 high-temp PTFE flange gaskets?\nAnanya, Kaveri Process Systems"),
        ("email_23.txt", "From: orders@bharatfab.example\nSubject: Bulk order inquiry\n\nHello,\nWhat is the total price with bulk discount if we order 120 units of MS-VLV-0200? And please confirm stock availability.\nVikram, Bharat Heavy Fab"),
        ("email_24.txt", "From: mro@konkanchem.example\nSubject: Electrical controls replenishment\n\nHi,\nPlease ship 5 DIN rail contactors, 5 thermal overload relays, and 2 NEMA 4X junction boxes to Mumbai plant by 2026-12-14.\nMeera, Konkan Chemical Corp"),
        ("email_25.txt", "From: purchasing@deccanpetro.example\nSubject: Tracking number doesn't work\n\nHi,\nThe tracking link for our Safexpress shipment MS-10399 shows no updates for 3 days. Please check with the carrier and update us.\nSuresh, Deccan Petrochem Ltd"),
        ("email_26.txt", "From: ops@vindhyaeng.example\nSubject: Order 60 units of 2-inch brass valve\n\nHello,\nPlease create an order for sixty 2-inch brass gate valves for Vindhya Engineering. Deliver to Ahmedabad before 2026-12-22.\nKiran"),
        ("email_27.txt", "From: stores@narmadaagro.example\nSubject: Defective flow indicator\n\nHi,\nOne rotameter flow indicator from MS-10177 arrived cracked in transit. Attaching POD note. Need refund or immediate replacement.\nDeepak, Narmada AgroTech"),
        ("email_28.txt", "From: buyer@satlujprec.example\nSubject: Check status of MS-10450 and MS-10451\n\nHi,\nCould you check the delivery status of both MS-10450 and MS-10451?\nHarpreet, Satluj Precision Works"),
        ("email_29.txt", "From: logistics@godavarimarine.example\nSubject: Re-order pipe & fittings\n\nHello,\nRepeat order: 18 lengths seamless SS316 pipe and 36 compression unions. Ship via TCI Express by 2026-12-19.\nPrakash, Godavari Marine Valves"),
        ("email_30.txt", "From: desk@malabarhydro.example\nSubject: Update GST & billing address\n\nHi team,\nWe changed our Kochi warehouse address. Please update our account profile before our next order.\nNikhil, Malabar Hydro Systems"),
    ]

    written: list[Path] = []
    ground_truth: list[dict] = []

    for item in emails_spec:
        p = EMAILS_DIR / item["filename"]
        p.write_text(item["body"] + "\n", encoding="utf-8")
        written.append(p)
        ground_truth.append({"email_file": item["filename"], "expected": item["gt"]})

    for fname, body in extra_emails:
        p = EMAILS_DIR / fname
        p.write_text(body + "\n", encoding="utf-8")
        written.append(p)

    gt_path = DATA_DIR / "emails_ground_truth.json"
    gt_path.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")
    return written, ground_truth


def main() -> None:
    ensure_dirs()
    rng = random.Random(SEED)
    catalog = generate_catalog(rng)
    mismatches = generate_orders_db(rng, catalog)
    policies = generate_policies()
    emails, gt = generate_emails()

    print(f"Generated {len(catalog)} products -> {DATA_DIR / 'catalog.csv'}")
    print(f"Generated 500 orders -> {DATA_DIR / 'orders.db'}")
    print(f"Planted {len(mismatches)} pricing mismatches -> {DATA_DIR / 'planted_mismatches.json'}")
    print(f"Generated {len(policies)} policy docs -> {POLICIES_DIR}")
    print(f"Generated {len(emails)} customer emails + {len(gt)} ground-truth labels -> {EMAILS_DIR}")


if __name__ == "__main__":
    main()
