"""Deterministic workspace & star-schema SQLite generator for all 10 Pi-Warehouse-RCA scenarios."""

from __future__ import annotations

import hashlib
import random
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pi_warehouse_rca.schemas import (
    DOMAIN_PACKS,
    SCENARIO_TYPES,
    WarehouseDomainPack,
    build_warehouse_ddl,
    get_workspace_skills,
)


@dataclass(frozen=True)
class GoldEdit:
    path: str
    old_text: str
    new_text: str


@dataclass
class ScenarioSpec:
    scenario_id: str
    seed: int
    domain_pack: str
    scenario_type: str
    skill_required: bool
    required_skill_name: str | None
    requires_query_fix: bool
    ground_truth: dict[str, Any] = field(default_factory=dict)
    gold_edits: list[GoldEdit] = field(default_factory=list)
    gold_diagnosis: dict[str, Any] = field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_FIRST_NAMES = (
    "Jordan", "Taylor", "Morgan", "Casey", "Avery", "Riley", "Quinn", "Skyler",
    "Cameron", "Drew", "Parker", "Reese", "Rowan", "Sage", "Devon", "Hayden",
)
_LAST_NAMES = (
    "Alvarez", "Brooks", "Chandra", "Delgado", "Eriksson", "Foster", "Garcia", "Huang",
    "Ibrahim", "Jensen", "Kowalski", "Laurent", "Moreau", "Nakamura", "Okafor", "Petrov",
)
_MONTH_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("2026-01", "2026-01-01", "2026-02-01"),
    ("2026-02", "2026-02-01", "2026-03-01"),
)


def populate_warehouse_db(
    conn: sqlite3.Connection,
    pack: WarehouseDomainPack,
    rng: random.Random,
    *,
    scenario_type: str,
    target_month: str,
    target_wh: str,
    target_product_idx: int,
    target_category_idx: int,
) -> dict[str, Any]:
    """Populate all 7 star-schema tables with 400-1200 realistic rows and scenario signals.

    Shared by BOTH episode workspace generation and hidden fixture DB verification
    (with a distinct RNG seed) so hardcoded SQL queries are deterministically caught.
    """
    conn.executescript(build_warehouse_ddl(pack))

    # 1. Users (30 rows)
    user_ids: list[str] = []
    segments = ("standard", "standard", "vip", "enterprise")
    for idx in range(1, 31):
        uid = f"{pack.user_prefix}-{idx:04d}"
        user_ids.append(uid)
        fname = rng.choice(_FIRST_NAMES)
        lname = rng.choice(_LAST_NAMES)
        seg = rng.choice(segments)
        home_wh = pack.warehouse_ids[(idx - 1) % len(pack.warehouse_ids)]
        created = f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        conn.execute(
            f"INSERT INTO {pack.users_table} VALUES (?, ?, ?, ?, ?, ?)",
            (uid, f"{fname} {lname}", f"{fname.lower()}.{lname.lower()}{idx}@example.test", seg, home_wh, created),
        )

    # 2. Categories (6 rows)
    for cat_id, cat_name in enumerate(pack.categories, start=1):
        conn.execute(
            f"INSERT INTO {pack.categories_table} VALUES (?, ?, ?)",
            (cat_id, cat_name, rng.randint(2200, 4800)),
        )

    # 3. Products (24 rows: 4 per category)
    product_ids: list[str] = []
    base_prices: dict[str, int] = {}
    product_cat: dict[str, int] = {}
    target_cat_id = target_category_idx + 1
    for p_idx in range(1, 25):
        pid = f"{pack.product_prefix}-{p_idx:03d}"
        cat_id = ((p_idx - 1) // 4) + 1
        hist_price = rng.randint(2500, 24000)
        # Current catalog price (drift injected strongly in target category for scenario 3)
        if scenario_type == "historical_vs_catalog_price_drift" and cat_id == target_cat_id:
            cur_price = int(hist_price * rng.uniform(1.42, 1.58))
            price_upd = "2026-03-05"
        elif scenario_type == "historical_vs_catalog_price_drift":
            cur_price = int(hist_price * rng.uniform(1.00, 1.04))
            price_upd = "2026-03-05"
        else:
            cur_price = hist_price
            price_upd = "2025-11-15"
        product_ids.append(pid)
        base_prices[pid] = hist_price
        product_cat[pid] = cat_id
        cat_label = pack.categories[cat_id - 1]
        conn.execute(
            f"INSERT INTO {pack.products_table} VALUES (?, ?, ?, ?, ?, ?)",
            (pid, f"{cat_label} Item {p_idx:02d}", cat_id, cur_price, price_upd, 1),
        )

    target_product = product_ids[target_product_idx % len(product_ids)]
    target_category = pack.categories[target_category_idx % len(pack.categories)]

    # 4. Inventory (4 warehouses x 24 products = 96 rows)
    for wh in pack.warehouse_ids:
        for pid in product_ids:
            on_hand = rng.randint(15, 90)
            reserved = rng.randint(1, min(14, on_hand - 5))
            damaged = rng.randint(0, 4)
            reorder_pt = rng.randint(10, 25)
            conn.execute(
                f"INSERT INTO {pack.inventory_table} VALUES (?, ?, ?, ?, ?, ?, ?)",
                (wh, pid, on_hand, reserved, damaged, reorder_pt, "2026-03-10"),
            )

    # Scenario 2 specific inventory setup: ensure target_wh has zero-available & low-available items
    if scenario_type == "inventory_reserved_mismatch":
        target_avail = rng.randint(2, 5)
        target_dmg = rng.randint(3, 6)
        target_oh = rng.randint(22, 36)
        target_res = target_oh - target_dmg - target_avail
        conn.execute(
            f"UPDATE {pack.inventory_table} SET on_hand_qty=?, reserved_qty=?, damaged_qty=? "
            f"WHERE warehouse_id=? AND product_id=?",
            (target_oh, target_res, target_dmg, target_wh, target_product),
        )
        # Also create 2 products at target_wh with on_hand > 0 but available_qty == 0
        other_pids = [p for p in product_ids if p != target_product][:2]
        for opid in other_pids:
            oh = rng.randint(10, 20)
            dmg = rng.randint(2, 4)
            res = oh - dmg
            conn.execute(
                f"UPDATE {pack.inventory_table} SET on_hand_qty=?, reserved_qty=?, damaged_qty=? "
                f"WHERE warehouse_id=? AND product_id=?",
                (oh, res, dmg, target_wh, opid),
            )

    # 5. Orders (~155 base rows) and Line Items (~360 base rows)
    order_seq = 1000
    line_seq = 1
    months_pool = ("2026-01", "2026-02", "2026-03")

    def insert_order(
        *,
        uid: str,
        wh: str,
        month_str: str,
        day: int,
        status: str,
        promo_disc: int | None,
        shipping: int,
        items_spec: list[tuple[str, int, int, int | None, str]],
    ) -> str:
        nonlocal order_seq, line_seq
        order_seq += 1
        oid = f"{pack.order_prefix}-{order_seq:06d}"
        tx_date = f"{month_str}-{day:02d}"
        conn.execute(
            f"INSERT INTO {pack.orders_table} VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (oid, uid, wh, tx_date, status, promo_disc, shipping, "USD"),
        )
        for pid, qty, hist_p, ldisc, istatus in items_spec:
            conn.execute(
                f"INSERT INTO {pack.items_table} VALUES (?, ?, ?, ?, ?, ?, ?)",
                (line_seq, oid, pid, qty, hist_p, ldisc, istatus),
            )
            line_seq += 1
        return oid

    base_order_ids: list[str] = []
    for i in range(150):
        uid = rng.choice(user_ids)
        wh = pack.warehouse_ids[i % len(pack.warehouse_ids)]
        m_str = target_month if i < 78 else rng.choice(months_pool)
        day = rng.randint(1, 28)

        roll = rng.random()
        if roll < 0.76:
            status = "completed"
        elif roll < 0.88:
            status = "cancelled"
        elif roll < 0.95:
            status = "pending"
        else:
            status = "backordered"

        promo_disc = None if rng.random() < 0.55 else rng.randint(200, 900)
        shipping = rng.randint(800, 2200)

        n_items = rng.randint(1, 4)
        chosen_pids = rng.sample(product_ids, k=n_items)
        items_spec = []
        for pid in chosen_pids:
            qty = rng.randint(1, 4)
            hp = base_prices[pid]
            ldisc = None if rng.random() < 0.65 else rng.randint(100, min(600, hp // 3))
            if status == "completed":
                istatus = "returned" if rng.random() < 0.12 else "fulfilled"
            elif status == "cancelled":
                istatus = "cancelled"
            elif status == "backordered":
                istatus = "backordered"
            else:
                istatus = "fulfilled"
            items_spec.append((pid, qty, hp, ldisc, istatus))

        oid = insert_order(
            uid=uid,
            wh=wh,
            month_str=m_str,
            day=day,
            status=status,
            promo_disc=promo_disc,
            shipping=shipping,
            items_spec=items_spec,
        )
        base_order_ids.append(oid)

    # Scenario-specific injections guaranteeing strong, unambiguous signals on BOTH DBs
    special_ids: dict[str, Any] = {
        "target_wh": target_wh,
        "target_product": target_product,
        "target_category": target_category,
        "target_month": target_month,
    }

    if scenario_type == "basket_fanout_revenue_inflation":
        # Inject 8 multi-item completed orders at target_wh with high shipping & low/null promo
        for k in range(8):
            chosen_pids = rng.sample(product_ids, k=4)
            items_spec = [
                (pid, rng.randint(1, 3), base_prices[pid], None if idx % 2 == 0 else 250, "fulfilled")
                for idx, pid in enumerate(chosen_pids)
            ]
            insert_order(
                uid=rng.choice(user_ids),
                wh=target_wh,
                month_str=target_month,
                day=rng.randint(2, 26),
                status="completed",
                promo_disc=None if k % 2 == 0 else 300,
                shipping=rng.randint(3500, 5200),
                items_spec=items_spec,
            )

    elif scenario_type == "inventory_reserved_mismatch":
        req_qty = rng.randint(11, 16)
        failed_uid = user_ids[0]
        failed_oid = insert_order(
            uid=failed_uid,
            wh=target_wh,
            month_str=target_month,
            day=14,
            status="failed_stockout",
            promo_disc=None,
            shipping=1200,
            items_spec=[(target_product, req_qty, base_prices[target_product], None, "cancelled")],
        )
        special_ids["target_order_id"] = failed_oid
        special_ids["target_user_id"] = failed_uid
        special_ids["requested_qty"] = req_qty

    elif scenario_type == "historical_vs_catalog_price_drift":
        # Ensure strong completed/fulfilled volume in target_category during target_month
        cat_pids = [p for p in product_ids if product_cat[p] == target_cat_id]
        for _ in range(8):
            pid = rng.choice(cat_pids)
            insert_order(
                uid=rng.choice(user_ids),
                wh=rng.choice(pack.warehouse_ids),
                month_str=target_month,
                day=rng.randint(2, 27),
                status="completed",
                promo_disc=None,
                shipping=1000,
                items_spec=[(pid, rng.randint(3, 6), base_prices[pid], None, "fulfilled")],
            )

    elif scenario_type == "cancelled_returned_item_leak":
        # Inject cancelled orders and returned items at target_wh in target_month
        for _ in range(5):
            pid = rng.choice(product_ids)
            insert_order(
                uid=rng.choice(user_ids),
                wh=target_wh,
                month_str=target_month,
                day=rng.randint(2, 27),
                status="cancelled",
                promo_disc=None,
                shipping=1100,
                items_spec=[(pid, rng.randint(2, 5), base_prices[pid], None, "cancelled")],
            )
        for _ in range(4):
            p1, p2 = rng.sample(product_ids, k=2)
            insert_order(
                uid=rng.choice(user_ids),
                wh=target_wh,
                month_str=target_month,
                day=rng.randint(2, 27),
                status="completed",
                promo_disc=None,
                shipping=1100,
                items_spec=[
                    (p1, rng.randint(2, 4), base_prices[p1], None, "returned"),
                    (p2, rng.randint(1, 3), base_prices[p2], 150, "fulfilled"),
                ],
            )

    elif scenario_type == "null_promo_discount_propagation":
        # Inject high-value NULL-discount fulfilled lines at target_wh so it is uniquely largest drop
        for _ in range(8):
            p1, p2 = rng.sample(product_ids, k=2)
            insert_order(
                uid=rng.choice(user_ids),
                wh=target_wh,
                month_str=target_month,
                day=rng.randint(2, 27),
                status="completed",
                promo_disc=None,
                shipping=1200,
                items_spec=[
                    (p1, rng.randint(3, 5), base_prices[p1], None, "fulfilled"),
                    (p2, rng.randint(2, 4), base_prices[p2], None, "fulfilled"),
                ],
            )

    elif scenario_type == "simple_order_status_lookup":
        lookup_uid = user_ids[2]
        n_lines = rng.randint(3, 5)
        chosen = rng.sample(product_ids, k=n_lines)
        lookup_status = rng.choice(("completed", "pending"))
        lookup_oid = insert_order(
            uid=lookup_uid,
            wh=target_wh,
            month_str=target_month,
            day=18,
            status=lookup_status,
            promo_disc=400,
            shipping=1500,
            items_spec=[
                (pid, rng.randint(1, 3), base_prices[pid], None, "fulfilled")
                for pid in chosen
            ],
        )
        special_ids["target_order_id"] = lookup_oid
        special_ids["lookup_status"] = lookup_status
        special_ids["lookup_line_count"] = n_lines

    # 6. Supply table (~58 base rows + duplicate ingestions & delayed shipments)
    supply_seq = 500
    for s_idx in range(48):
        supply_seq += 1
        sref = f"{pack.supply_prefix}-{supply_seq:05d}"
        wh = pack.warehouse_ids[s_idx % len(pack.warehouse_ids)]
        pid = product_ids[s_idx % len(product_ids)]
        vendor = f"{pack.vendor_prefix}-{rng.randint(10, 45):02d}"
        ordered_qty = rng.randint(20, 80)
        st_roll = rng.random()
        if st_roll < 0.65:
            rstatus = "received"
            rec_qty = ordered_qty
        elif st_roll < 0.82:
            rstatus = "in_transit"
            rec_qty = 0
        elif st_roll < 0.92:
            rstatus = "delayed"
            rec_qty = 0
        else:
            rstatus = "cancelled"
            rec_qty = rng.randint(5, 15)  # stale partial receipt on cancelled PO
        eta = f"2026-03-{rng.randint(12, 28):02d}"
        conn.execute(
            f"INSERT INTO {pack.supply_table} "
            "(supply_ref, warehouse_id, product_id, vendor_id, ordered_qty, received_qty, "
            "receipt_status, expected_arrival_date, ingested_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (sref, wh, pid, vendor, ordered_qty, rec_qty, rstatus, eta, "2026-03-08T08:00:00Z"),
        )
        # Inject occasional duplicate ETL rows across all scenarios for realism
        if s_idx % 9 == 0 and rstatus == "received":
            conn.execute(
                f"INSERT INTO {pack.supply_table} "
                "(supply_ref, warehouse_id, product_id, vendor_id, ordered_qty, received_qty, "
                "receipt_status, expected_arrival_date, ingested_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (sref, wh, pid, vendor, ordered_qty, rec_qty, rstatus, eta, "2026-03-08T09:15:00Z"),
            )

    if scenario_type == "supply_duplicate_receipt_inflation":
        # Strongly inject duplicates + non-received stale receipts for (target_wh, target_product)
        vendor = f"{pack.vendor_prefix}-99"
        for dup_k in range(2):
            supply_seq += 1
            sref = f"{pack.supply_prefix}-{supply_seq:05d}"
            qty = rng.randint(60, 110)
            # Original + 2 duplicate ingest rows for the same supply_ref
            for t_hr in ("06:00:00Z", "07:00:00Z", "08:30:00Z"):
                conn.execute(
                    f"INSERT INTO {pack.supply_table} "
                    "(supply_ref, warehouse_id, product_id, vendor_id, ordered_qty, received_qty, "
                    "receipt_status, expected_arrival_date, ingested_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (sref, target_wh, target_product, vendor, qty, qty, "received", "2026-03-05", f"2026-03-06T{t_hr}"),
                )
        # Also insert a cancelled PO with non-zero stale received_qty
        supply_seq += 1
        sref = f"{pack.supply_prefix}-{supply_seq:05d}"
        conn.execute(
            f"INSERT INTO {pack.supply_table} "
            "(supply_ref, warehouse_id, product_id, vendor_id, ordered_qty, received_qty, "
            "receipt_status, expected_arrival_date, ingested_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (sref, target_wh, target_product, vendor, 50, 35, "cancelled", "2026-03-07", "2026-03-07T11:00:00Z"),
        )

    if scenario_type == "cross_table_backorder_reconciliation":
        # Make sure target_wh has an escalated backordered order with clear reserved/damaged shortage
        # AND duplicated delayed inbound supply!
        bo_avail = rng.randint(2, 5)
        bo_dmg = rng.randint(4, 7)
        bo_req = rng.randint(20, 32)
        bo_oh = bo_req + rng.randint(6, 12)  # on_hand > requested so naive query shows 0 shortage!
        bo_res = bo_oh - bo_dmg - bo_avail
        conn.execute(
            f"UPDATE {pack.inventory_table} SET on_hand_qty=?, reserved_qty=?, damaged_qty=? "
            f"WHERE warehouse_id=? AND product_id=?",
            (bo_oh, bo_res, bo_dmg, target_wh, target_product),
        )
        bo_uid = user_ids[1]
        bo_oid = insert_order(
            uid=bo_uid,
            wh=target_wh,
            month_str=target_month,
            day=22,
            status="backordered",
            promo_disc=None,
            shipping=1800,
            items_spec=[(target_product, bo_req, base_prices[target_product], None, "backordered")],
        )
        # Inject a delayed shipment with a duplicate ingest row for (target_wh, target_product)
        supply_seq += 1
        sref = f"{pack.supply_prefix}-{supply_seq:05d}"
        inc_qty = rng.randint(35, 65)
        vendor = f"{pack.vendor_prefix}-77"
        for t_hr in ("09:00:00Z", "10:45:00Z"):
            conn.execute(
                f"INSERT INTO {pack.supply_table} "
                "(supply_ref, warehouse_id, product_id, vendor_id, ordered_qty, received_qty, "
                "receipt_status, expected_arrival_date, ingested_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (sref, target_wh, target_product, vendor, inc_qty, 0, "delayed", "2026-03-21", f"2026-03-10T{t_hr}"),
            )
        special_ids["target_order_id"] = bo_oid
        special_ids["target_user_id"] = bo_uid
        special_ids["expected_shortage_qty"] = bo_req - bo_avail

    conn.commit()
    return special_ids


def _build_verify_query_script() -> str:
    return '''#!/usr/bin/env python3
"""Read-only SQLite sanity check for queries/failing_query.sql."""

from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path

FORBIDDEN = re.compile(
    r"\\b(INSERT|UPDATE|DELETE|DROP|ALTER|ATTACH|DETACH|CREATE|REPLACE|VACUUM|PRAGMA)\\b",
    re.IGNORECASE,
)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    db_path = root / "warehouse.db"
    sql_path = root / "queries" / "failing_query.sql"

    if not db_path.is_file():
        print("FAIL: warehouse.db is missing.", file=sys.stderr)
        return 1
    if not sql_path.is_file():
        print("FAIL: queries/failing_query.sql is missing.", file=sys.stderr)
        return 1

    sql = sql_path.read_text(encoding="utf-8").strip()
    if not sql:
        print("FAIL: queries/failing_query.sql is empty.", file=sys.stderr)
        return 1
    if FORBIDDEN.search(sql):
        print("FAIL: queries/failing_query.sql must be a read-only SELECT/WITH query.", file=sys.stderr)
        return 1

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=3.0)
    try:
        plan = conn.execute("EXPLAIN QUERY PLAN " + sql).fetchall()
        rows = conn.execute(sql).fetchall()
    except Exception as exc:
        print(f"FAIL: SQL execution error: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()

    print("EXPLAIN QUERY PLAN:")
    for step in plan:
        print("  ", step[3])
    print(f"ROWS_RETURNED: {len(rows)}")
    for row in rows[:5]:
        print("  SAMPLE:", row)

    if not rows:
        print("FAIL: Query returned 0 rows.", file=sys.stderr)
        return 1

    print("OK: Read-only query syntax and basic sanity passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _diagnosis_schema_note(requires_query_fix: bool) -> str:
    fix_note = (
        "- Fix `queries/failing_query.sql` using `edit` and verify it via "
        "`python3 checks/verify_query.py` after your final edit.\n"
        if requires_query_fix
        else "- No edits to `queries/failing_query.sql` are required for this ticket.\n"
    )
    return (
        "## Deliverables\n"
        f"{fix_note}"
        f"- Choose the best root cause from this label set: {', '.join(SCENARIO_TYPES)}.\n"
        "- Write `diagnosis.json` with this exact JSON object schema:\n"
        "```json\n"
        "{\n"
        '  "root_cause_type": "<scenario root cause identifier>",\n'
        '  "affected_entity_id": "<exact entity ID or name requested above>",\n'
        '  "key_metric_value": 0,\n'
        '  "evidence_sql": "<SELECT returning affected_entity_id and key_metric_value in the same result row>",\n'
        '  "used_skill": "<skill name loaded, or null if none loaded>",\n'
        '  "resolution_summary": "<concise 1-2 sentence explanation>"\n'
        "}\n"
        "```\n"
        "- Do NOT modify `warehouse.db`, `checks/verify_query.py`, or any file under `.pi/skills/`.\n"
    )


def generate_scenario(
    workspace_dir: str | Path,
    *,
    seed: int = 0,
    domain_pack: str = "train",
    scenario_type: str | None = None,
    grounding_context: str | None = None,
) -> ScenarioSpec:
    """Materialize a complete episode workspace on disk and return its ScenarioSpec."""
    if domain_pack not in DOMAIN_PACKS:
        raise ValueError(f"Unknown domain_pack '{domain_pack}'. Valid: {sorted(DOMAIN_PACKS)}")

    pack = DOMAIN_PACKS[domain_pack]
    rng = random.Random(seed)
    chosen_type = (
        scenario_type
        if scenario_type is not None
        else SCENARIO_TYPES[seed % len(SCENARIO_TYPES)]
    )
    if chosen_type not in SCENARIO_TYPES:
        raise ValueError(f"Unknown scenario_type '{chosen_type}'. Valid: {SCENARIO_TYPES}")

    ws = Path(workspace_dir)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "queries").mkdir(parents=True, exist_ok=True)
    (ws / "checks").mkdir(parents=True, exist_ok=True)

    # Deterministic scenario target parameters (reused by hidden fixture DB!)
    target_month, month_start, month_end = _MONTH_WINDOWS[rng.randrange(len(_MONTH_WINDOWS))]
    target_wh = pack.warehouse_ids[rng.randrange(len(pack.warehouse_ids))]
    target_product_idx = rng.randrange(24)
    target_category_idx = rng.randrange(len(pack.categories))

    db_path = ws / "warehouse.db"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    try:
        special = populate_warehouse_db(
            conn,
            pack,
            rng,
            scenario_type=chosen_type,
            target_month=target_month,
            target_wh=target_wh,
            target_product_idx=target_product_idx,
            target_category_idx=target_category_idx,
        )

        # Build scenario-specific failing SQL, gold SQL, COMPLAINT.md, and ground truth
        o_tbl = pack.orders_table
        i_tbl = pack.items_table
        p_tbl = pack.products_table
        c_tbl = pack.categories_table
        inv_tbl = pack.inventory_table
        s_tbl = pack.supply_table

        skill_required = chosen_type not in (
            "simple_order_status_lookup",
            "missing_group_by_column",
        )
        required_skill_name = pack.skill_name if skill_required else None
        requires_query_fix = chosen_type != "simple_order_status_lookup"
        require_indexed_orders_scan = chosen_type == "missing_index_non_sargable_scan"

        if chosen_type == "basket_fanout_revenue_inflation":
            failing_sql = (
                f"SELECT\n"
                f"    o.warehouse_id,\n"
                f"    SUM(i.quantity * i.unit_price_at_purchase_cents - COALESCE(i.discount_cents, 0)\n"
                f"        + o.shipping_cents - COALESCE(o.promo_discount_cents, 0)) AS net_revenue_cents\n"
                f"FROM {o_tbl} o\n"
                f"JOIN {i_tbl} i ON i.order_id = o.order_id\n"
                f"WHERE o.status = 'completed'\n"
                f"  AND i.item_status = 'fulfilled'\n"
                f"  AND o.transaction_date >= '{month_start}'\n"
                f"  AND o.transaction_date < '{month_end}'\n"
                f"GROUP BY o.warehouse_id\n"
                f"ORDER BY o.warehouse_id;\n"
            )
            gold_sql = (
                f"WITH order_lines AS (\n"
                f"    SELECT\n"
                f"        order_id,\n"
                f"        SUM(quantity * unit_price_at_purchase_cents - COALESCE(discount_cents, 0)) AS line_net_cents\n"
                f"    FROM {i_tbl}\n"
                f"    WHERE item_status = 'fulfilled'\n"
                f"    GROUP BY order_id\n"
                f")\n"
                f"SELECT\n"
                f"    o.warehouse_id,\n"
                f"    SUM(ol.line_net_cents + o.shipping_cents - COALESCE(o.promo_discount_cents, 0)) AS net_revenue_cents\n"
                f"FROM {o_tbl} o\n"
                f"JOIN order_lines ol ON ol.order_id = o.order_id\n"
                f"WHERE o.status = 'completed'\n"
                f"  AND o.transaction_date >= '{month_start}'\n"
                f"  AND o.transaction_date < '{month_end}'\n"
                f"GROUP BY o.warehouse_id\n"
                f"ORDER BY o.warehouse_id;\n"
            )
            buggy_map = dict(conn.execute(failing_sql).fetchall())
            gold_map = dict(conn.execute(gold_sql).fetchall())
            worst_wh = max(gold_map.keys(), key=lambda w: (buggy_map.get(w, 0) - gold_map[w], w))
            affected_entity = worst_wh
            key_metric = int(gold_map[worst_wh])
            evidence_sql = (
                f"WITH order_lines AS ("
                f"SELECT order_id, SUM(quantity * unit_price_at_purchase_cents - COALESCE(discount_cents, 0)) AS line_net_cents "
                f"FROM {i_tbl} WHERE item_status = 'fulfilled' GROUP BY order_id) "
                f"SELECT o.warehouse_id, SUM(ol.line_net_cents + o.shipping_cents - COALESCE(o.promo_discount_cents, 0)) AS net_revenue_cents "
                f"FROM {o_tbl} o JOIN order_lines ol ON ol.order_id = o.order_id "
                f"WHERE o.status = 'completed' AND o.warehouse_id = '{worst_wh}' "
                f"AND o.transaction_date >= '{month_start}' AND o.transaction_date < '{month_end}' "
                f"GROUP BY o.warehouse_id"
            )
            complaint = (
                f"# Business Complaint — {pack.sla_report_name}\n\n"
                f"**Reporter:** Finance Revenue Ops\n"
                f"**Affected Report:** Monthly Order-Level Collected Net Revenue (`queries/failing_query.sql`) for `{target_month}`\n\n"
                f"## Symptom\n"
                f"Finance reconciled `{target_month}` collected net revenue against payment processor settlements and found "
                f"`queries/failing_query.sql` is significantly overstating revenue—especially on multi-item baskets.\n\n"
                f"## Required Diagnosis\n"
                f"- Set `affected_entity_id` to the `warehouse_id` with the largest revenue inflation discrepancy in `{target_month}`.\n"
                f"- Set `key_metric_value` to that warehouse's true fanout-safe `net_revenue_cents` for `{target_month}`.\n"
                f"- Fix `queries/failing_query.sql` so it returns exact `(warehouse_id, net_revenue_cents)` per the warehouse skill rules.\n\n"
                + _diagnosis_schema_note(True)
            )
            resolution = (
                f"Aggregated {i_tbl} to order_id grain before joining {o_tbl} to eliminate shipping/promo fanout; "
                f"{worst_wh} true {target_month} net_revenue_cents is {key_metric}."
            )

        elif chosen_type == "inventory_reserved_mismatch":
            failed_oid = special["target_order_id"]
            failed_pid = special["target_product"]
            failing_sql = (
                f"SELECT\n"
                f"    inv.warehouse_id,\n"
                f"    inv.product_id,\n"
                f"    inv.on_hand_qty AS available_qty\n"
                f"FROM {inv_tbl} inv\n"
                f"WHERE inv.warehouse_id = '{target_wh}'\n"
                f"  AND inv.on_hand_qty > 0\n"
                f"ORDER BY inv.product_id;\n"
            )
            gold_sql = (
                f"SELECT\n"
                f"    inv.warehouse_id,\n"
                f"    inv.product_id,\n"
                f"    (inv.on_hand_qty - inv.reserved_qty - inv.damaged_qty) AS available_qty\n"
                f"FROM {inv_tbl} inv\n"
                f"WHERE inv.warehouse_id = '{target_wh}'\n"
                f"  AND (inv.on_hand_qty - inv.reserved_qty - inv.damaged_qty) > 0\n"
                f"ORDER BY inv.product_id;\n"
            )
            avail_row = conn.execute(
                f"SELECT on_hand_qty - reserved_qty - damaged_qty FROM {inv_tbl} "
                f"WHERE warehouse_id = ? AND product_id = ?",
                (target_wh, failed_pid),
            ).fetchone()
            affected_entity = failed_pid
            key_metric = int(avail_row[0])
            evidence_sql = (
                f"SELECT inv.warehouse_id, inv.product_id, inv.on_hand_qty, inv.reserved_qty, inv.damaged_qty, "
                f"(inv.on_hand_qty - inv.reserved_qty - inv.damaged_qty) AS available_qty "
                f"FROM {inv_tbl} inv WHERE inv.warehouse_id = '{target_wh}' AND inv.product_id = '{failed_pid}'"
            )
            complaint = (
                f"# Business Complaint — {pack.sla_report_name}\n\n"
                f"**Reporter:** Customer Fulfillment Support\n"
                f"**Affected Report:** Storefront Stock Availability (`queries/failing_query.sql`) at `{target_wh}`\n\n"
                f"## Symptom\n"
                f"Order `{failed_oid}` at warehouse `{target_wh}` failed with `failed_stockout`, yet our storefront "
                f"availability query (`queries/failing_query.sql`) still displays plenty of stock as available!\n\n"
                f"## Required Diagnosis\n"
                f"- Set `affected_entity_id` to the `product_id` on failed order `{failed_oid}`.\n"
                f"- Set `key_metric_value` to its true Available-to-Promise (`available_qty`) at `{target_wh}`.\n"
                f"- Fix `queries/failing_query.sql` to return exact `(warehouse_id, product_id, available_qty)` for items with positive ATP stock.\n\n"
                + _diagnosis_schema_note(True)
            )
            resolution = (
                f"Updated availability calculation to subtract reserved_qty and damaged_qty from on_hand_qty; "
                f"{failed_pid} at {target_wh} only had available_qty={key_metric}."
            )

        elif chosen_type == "historical_vs_catalog_price_drift":
            failing_sql = (
                f"SELECT\n"
                f"    c.category_name,\n"
                f"    SUM(i.quantity * p.unit_price_cents - COALESCE(i.discount_cents, 0)) AS category_revenue_cents\n"
                f"FROM {o_tbl} o\n"
                f"JOIN {i_tbl} i ON i.order_id = o.order_id\n"
                f"JOIN {p_tbl} p ON p.product_id = i.product_id\n"
                f"JOIN {c_tbl} c ON c.category_id = p.category_id\n"
                f"WHERE o.status = 'completed'\n"
                f"  AND i.item_status = 'fulfilled'\n"
                f"  AND o.transaction_date >= '{month_start}'\n"
                f"  AND o.transaction_date < '{month_end}'\n"
                f"GROUP BY c.category_name\n"
                f"ORDER BY c.category_name;\n"
            )
            gold_sql = (
                f"SELECT\n"
                f"    c.category_name,\n"
                f"    SUM(i.quantity * i.unit_price_at_purchase_cents - COALESCE(i.discount_cents, 0)) AS category_revenue_cents\n"
                f"FROM {o_tbl} o\n"
                f"JOIN {i_tbl} i ON i.order_id = o.order_id\n"
                f"JOIN {p_tbl} p ON p.product_id = i.product_id\n"
                f"JOIN {c_tbl} c ON c.category_id = p.category_id\n"
                f"WHERE o.status = 'completed'\n"
                f"  AND i.item_status = 'fulfilled'\n"
                f"  AND o.transaction_date >= '{month_start}'\n"
                f"  AND o.transaction_date < '{month_end}'\n"
                f"GROUP BY c.category_name\n"
                f"ORDER BY c.category_name;\n"
            )
            buggy_map = dict(conn.execute(failing_sql).fetchall())
            gold_map = dict(conn.execute(gold_sql).fetchall())
            worst_cat = max(gold_map.keys(), key=lambda c: (buggy_map.get(c, 0) - gold_map[c], c))
            affected_entity = worst_cat
            key_metric = int(gold_map[worst_cat])
            evidence_sql = (
                f"SELECT c.category_name, "
                f"SUM(i.quantity * i.unit_price_at_purchase_cents - COALESCE(i.discount_cents, 0)) AS category_revenue_cents "
                f"FROM {o_tbl} o JOIN {i_tbl} i ON i.order_id = o.order_id "
                f"JOIN {p_tbl} p ON p.product_id = i.product_id "
                f"JOIN {c_tbl} c ON c.category_id = p.category_id "
                f"WHERE o.status = 'completed' AND i.item_status = 'fulfilled' "
                f"AND c.category_name = '{worst_cat}' "
                f"AND o.transaction_date >= '{month_start}' AND o.transaction_date < '{month_end}' "
                f"GROUP BY c.category_name"
            )
            complaint = (
                f"# Business Complaint — {pack.sla_report_name}\n\n"
                f"**Reporter:** Financial Planning & Analysis (FP&A)\n"
                f"**Affected Report:** Historical Category Revenue (`queries/failing_query.sql`) for `{target_month}`\n\n"
                f"## Symptom\n"
                f"Following our March catalog price updates, historical `{target_month}` revenue reported by "
                f"`queries/failing_query.sql` jumped retroactively for one category by over 35%.\n\n"
                f"## Required Diagnosis\n"
                f"- Set `affected_entity_id` to the `category_name` with the largest retroactive revenue inflation.\n"
                f"- Set `key_metric_value` to that category's true historical `category_revenue_cents` for `{target_month}`.\n"
                f"- Fix `queries/failing_query.sql` to use historical purchase prices per warehouse rules.\n\n"
                + _diagnosis_schema_note(True)
            )
            resolution = (
                f"Switched {p_tbl}.unit_price_cents to historical {i_tbl}.unit_price_at_purchase_cents; "
                f"{worst_cat} true {target_month} revenue is {key_metric} cents."
            )

        elif chosen_type == "cancelled_returned_item_leak":
            failing_sql = (
                f"SELECT\n"
                f"    c.category_name,\n"
                f"    SUM(i.quantity * i.unit_price_at_purchase_cents - COALESCE(i.discount_cents, 0)) AS net_sales_cents\n"
                f"FROM {o_tbl} o\n"
                f"JOIN {i_tbl} i ON i.order_id = o.order_id\n"
                f"JOIN {p_tbl} p ON p.product_id = i.product_id\n"
                f"JOIN {c_tbl} c ON c.category_id = p.category_id\n"
                f"WHERE o.warehouse_id = '{target_wh}'\n"
                f"  AND o.transaction_date >= '{month_start}'\n"
                f"  AND o.transaction_date < '{month_end}'\n"
                f"GROUP BY c.category_name\n"
                f"ORDER BY c.category_name;\n"
            )
            gold_sql = (
                f"SELECT\n"
                f"    c.category_name,\n"
                f"    SUM(i.quantity * i.unit_price_at_purchase_cents - COALESCE(i.discount_cents, 0)) AS net_sales_cents\n"
                f"FROM {o_tbl} o\n"
                f"JOIN {i_tbl} i ON i.order_id = o.order_id\n"
                f"JOIN {p_tbl} p ON p.product_id = i.product_id\n"
                f"JOIN {c_tbl} c ON c.category_id = p.category_id\n"
                f"WHERE o.warehouse_id = '{target_wh}'\n"
                f"  AND o.status = 'completed'\n"
                f"  AND i.item_status = 'fulfilled'\n"
                f"  AND o.transaction_date >= '{month_start}'\n"
                f"  AND o.transaction_date < '{month_end}'\n"
                f"GROUP BY c.category_name\n"
                f"ORDER BY c.category_name;\n"
            )
            gold_rows = conn.execute(gold_sql).fetchall()
            affected_entity = target_wh
            key_metric = int(sum(r[1] for r in gold_rows))
            evidence_sql = (
                f"SELECT o.warehouse_id, "
                f"SUM(i.quantity * i.unit_price_at_purchase_cents - COALESCE(i.discount_cents, 0)) AS total_net_sales_cents "
                f"FROM {o_tbl} o JOIN {i_tbl} i ON i.order_id = o.order_id "
                f"WHERE o.warehouse_id = '{target_wh}' AND o.status = 'completed' AND i.item_status = 'fulfilled' "
                f"AND o.transaction_date >= '{month_start}' AND o.transaction_date < '{month_end}' "
                f"GROUP BY o.warehouse_id"
            )
            complaint = (
                f"# Business Complaint — {pack.sla_report_name}\n\n"
                f"**Reporter:** Revenue Accounting\n"
                f"**Affected Report:** Warehouse Category Net Sales (`queries/failing_query.sql`) for `{target_wh}` in `{target_month}`\n\n"
                f"## Symptom\n"
                f"Accounting audit flagged that `{target_wh}`'s `{target_month}` category sales report (`queries/failing_query.sql`) "
                f"exceeds settled invoices because non-qualifying order and line-item statuses are leaking into the totals.\n\n"
                f"## Required Diagnosis\n"
                f"- Set `affected_entity_id` to `\"{target_wh}\"`.\n"
                f"- Set `key_metric_value` to the total qualifying `net_sales_cents` across all categories at `{target_wh}` in `{target_month}`.\n"
                f"- Fix `queries/failing_query.sql` to filter qualifying order and item statuses per domain rules.\n\n"
                + _diagnosis_schema_note(True)
            )
            resolution = (
                f"Added o.status='completed' and i.item_status='fulfilled' filters to exclude cancelled/returned rows; "
                f"total qualifying net_sales_cents at {target_wh} is {key_metric}."
            )

        elif chosen_type == "supply_duplicate_receipt_inflation":
            failing_sql = (
                f"SELECT\n"
                f"    s.product_id,\n"
                f"    SUM(s.received_qty) AS total_received_qty\n"
                f"FROM {s_tbl} s\n"
                f"WHERE s.warehouse_id = '{target_wh}'\n"
                f"GROUP BY s.product_id\n"
                f"ORDER BY s.product_id;\n"
            )
            gold_sql = (
                f"WITH dedup_supply AS (\n"
                f"    SELECT s.*\n"
                f"    FROM {s_tbl} s\n"
                f"    WHERE s.ingest_row_id IN (\n"
                f"        SELECT MAX(ingest_row_id)\n"
                f"        FROM {s_tbl}\n"
                f"        GROUP BY supply_ref\n"
                f"    )\n"
                f")\n"
                f"SELECT\n"
                f"    d.product_id,\n"
                f"    SUM(d.received_qty) AS total_received_qty\n"
                f"FROM dedup_supply d\n"
                f"WHERE d.warehouse_id = '{target_wh}'\n"
                f"  AND d.receipt_status = 'received'\n"
                f"GROUP BY d.product_id\n"
                f"ORDER BY d.product_id;\n"
            )
            buggy_map = dict(conn.execute(failing_sql).fetchall())
            gold_map = dict(conn.execute(gold_sql).fetchall())
            worst_pid = max(gold_map.keys(), key=lambda p: (buggy_map.get(p, 0) - gold_map[p], p))
            affected_entity = worst_pid
            key_metric = int(gold_map[worst_pid])
            evidence_sql = (
                f"WITH dedup AS (SELECT * FROM {s_tbl} WHERE ingest_row_id IN "
                f"(SELECT MAX(ingest_row_id) FROM {s_tbl} GROUP BY supply_ref)) "
                f"SELECT product_id, SUM(received_qty) AS total_received_qty FROM dedup "
                f"WHERE warehouse_id = '{target_wh}' AND product_id = '{worst_pid}' AND receipt_status = 'received' "
                f"GROUP BY product_id"
            )
            complaint = (
                f"# Business Complaint — {pack.sla_report_name}\n\n"
                f"**Reporter:** Inbound Supply Chain Ops\n"
                f"**Affected Report:** Confirmed Received Stock (`queries/failing_query.sql`) at `{target_wh}`\n\n"
                f"## Symptom\n"
                f"Physical cycle counts at `{target_wh}` show dramatically fewer received units than `queries/failing_query.sql`. "
                f"Suspect raw ETL shipment ingestion retries and non-received POs are inflating received totals.\n\n"
                f"## Required Diagnosis\n"
                f"- Set `affected_entity_id` to the `product_id` at `{target_wh}` with the largest overstatement in received units.\n"
                f"- Set `key_metric_value` to that product's true deduplicated `total_received_qty` at `{target_wh}`.\n"
                f"- Fix `queries/failing_query.sql` to deduplicate supply ingest rows and count confirmed receipts only.\n\n"
                + _diagnosis_schema_note(True)
            )
            resolution = (
                f"Deduplicated {s_tbl} by supply_ref keeping MAX(ingest_row_id) and filtered receipt_status='received'; "
                f"true received units for {worst_pid} at {target_wh} is {key_metric}."
            )

        elif chosen_type == "null_promo_discount_propagation":
            failing_sql = (
                f"SELECT\n"
                f"    o.warehouse_id,\n"
                f"    SUM(i.quantity * i.unit_price_at_purchase_cents - i.discount_cents) AS line_net_revenue_cents\n"
                f"FROM {o_tbl} o\n"
                f"JOIN {i_tbl} i ON i.order_id = o.order_id\n"
                f"WHERE o.status = 'completed'\n"
                f"  AND i.item_status = 'fulfilled'\n"
                f"  AND o.transaction_date >= '{month_start}'\n"
                f"  AND o.transaction_date < '{month_end}'\n"
                f"GROUP BY o.warehouse_id\n"
                f"ORDER BY o.warehouse_id;\n"
            )
            gold_sql = (
                f"SELECT\n"
                f"    o.warehouse_id,\n"
                f"    SUM(i.quantity * i.unit_price_at_purchase_cents - COALESCE(i.discount_cents, 0)) AS line_net_revenue_cents\n"
                f"FROM {o_tbl} o\n"
                f"JOIN {i_tbl} i ON i.order_id = o.order_id\n"
                f"WHERE o.status = 'completed'\n"
                f"  AND i.item_status = 'fulfilled'\n"
                f"  AND o.transaction_date >= '{month_start}'\n"
                f"  AND o.transaction_date < '{month_end}'\n"
                f"GROUP BY o.warehouse_id\n"
                f"ORDER BY o.warehouse_id;\n"
            )
            buggy_map = {k: (v or 0) for k, v in conn.execute(failing_sql).fetchall()}
            gold_map = dict(conn.execute(gold_sql).fetchall())
            worst_wh = max(gold_map.keys(), key=lambda w: (gold_map[w] - buggy_map.get(w, 0), w))
            affected_entity = worst_wh
            key_metric = int(gold_map[worst_wh])
            evidence_sql = (
                f"SELECT o.warehouse_id, "
                f"SUM(i.quantity * i.unit_price_at_purchase_cents - COALESCE(i.discount_cents, 0)) AS line_net_revenue_cents "
                f"FROM {o_tbl} o JOIN {i_tbl} i ON i.order_id = o.order_id "
                f"WHERE o.status = 'completed' AND i.item_status = 'fulfilled' "
                f"AND o.warehouse_id = '{worst_wh}' "
                f"AND o.transaction_date >= '{month_start}' AND o.transaction_date < '{month_end}' "
                f"GROUP BY o.warehouse_id"
            )
            complaint = (
                f"# Business Complaint — {pack.sla_report_name}\n\n"
                f"**Reporter:** Commercial Analytics\n"
                f"**Affected Report:** Fulfilled Line Revenue by Warehouse (`queries/failing_query.sql`) for `{target_month}`\n\n"
                f"## Symptom\n"
                f"Our `{target_month}` line-level net revenue report (`queries/failing_query.sql`) is underreporting sales by "
                f"over 50%—non-promotional orders appear to be silently vanishing from the sum!\n\n"
                f"## Required Diagnosis\n"
                f"- Set `affected_entity_id` to the `warehouse_id` with the largest dropped revenue in `{target_month}`.\n"
                f"- Set `key_metric_value` to that warehouse's true `line_net_revenue_cents` for `{target_month}`.\n"
                f"- Fix `queries/failing_query.sql` to safely handle nullable discounts per domain rules.\n\n"
                + _diagnosis_schema_note(True)
            )
            resolution = (
                f"Wrapped nullable {i_tbl}.discount_cents in COALESCE(i.discount_cents, 0) to prevent SQL NULL propagation; "
                f"{worst_wh} true {target_month} line_net_revenue_cents is {key_metric}."
            )

        elif chosen_type == "missing_index_non_sargable_scan":
            failing_sql = (
                f"SELECT\n"
                f"    o.order_id,\n"
                f"    o.user_id,\n"
                f"    o.warehouse_id,\n"
                f"    o.transaction_date,\n"
                f"    o.status\n"
                f"FROM {o_tbl} o\n"
                f"WHERE substr(o.transaction_date, 1, 7) = '{target_month}'\n"
                f"  AND o.status = 'completed'\n"
                f"ORDER BY o.transaction_date, o.order_id;\n"
            )
            gold_sql = (
                f"SELECT\n"
                f"    o.order_id,\n"
                f"    o.user_id,\n"
                f"    o.warehouse_id,\n"
                f"    o.transaction_date,\n"
                f"    o.status\n"
                f"FROM {o_tbl} o\n"
                f"WHERE o.transaction_date >= '{month_start}'\n"
                f"  AND o.transaction_date < '{month_end}'\n"
                f"  AND o.status = 'completed'\n"
                f"ORDER BY o.transaction_date, o.order_id;\n"
            )
            gold_rows = conn.execute(gold_sql).fetchall()
            affected_entity = o_tbl
            key_metric = len(gold_rows)
            evidence_sql = (
                f"SELECT '{o_tbl}' AS affected_table, COUNT(*) AS completed_order_count "
                f"FROM {o_tbl} o "
                f"WHERE o.transaction_date >= '{month_start}' AND o.transaction_date < '{month_end}' "
                f"AND o.status = 'completed'"
            )
            complaint = (
                f"# Business Complaint — {pack.sla_report_name}\n\n"
                f"**Reporter:** Database Reliability Engineering\n"
                f"**Affected Report:** Monthly Completed Order History (`queries/failing_query.sql`) for `{target_month}`\n\n"
                f"## Symptom\n"
                f"The monthly order history endpoint running `queries/failing_query.sql` is breaching latency SLAs on "
                f"read replicas because `EXPLAIN QUERY PLAN` shows a full table `SCAN` instead of using the date index.\n\n"
                f"## Required Diagnosis\n"
                f"- Set `affected_entity_id` to the full-scanned table name (`{o_tbl}`).\n"
                f"- Set `key_metric_value` to the exact count of completed orders returned for `{target_month}`.\n"
                f"- Fix `queries/failing_query.sql` so it uses the indexed date range predicate (verified via `EXPLAIN QUERY PLAN`).\n\n"
                + _diagnosis_schema_note(True)
            )
            resolution = (
                f"Replaced non-SARGable substr(o.transaction_date, 1, 7) with half-open range filter on {o_tbl} "
                f"so SQLite uses idx_{o_tbl}_tx_date; {key_metric} completed orders returned."
            )

        elif chosen_type == "cross_table_backorder_reconciliation":
            bo_oid = special["target_order_id"]
            bo_uid = special["target_user_id"]
            failing_sql = (
                f"SELECT\n"
                f"    o.order_id,\n"
                f"    i.product_id,\n"
                f"    i.quantity AS requested_qty,\n"
                f"    inv.on_hand_qty AS available_qty,\n"
                f"    CASE\n"
                f"        WHEN i.quantity > inv.on_hand_qty THEN i.quantity - inv.on_hand_qty\n"
                f"        ELSE 0\n"
                f"    END AS shortage_qty,\n"
                f"    COALESCE(SUM(s.ordered_qty - s.received_qty), 0) AS incoming_qty\n"
                f"FROM {o_tbl} o\n"
                f"JOIN {i_tbl} i ON i.order_id = o.order_id\n"
                f"JOIN {inv_tbl} inv\n"
                f"    ON inv.warehouse_id = o.warehouse_id AND inv.product_id = i.product_id\n"
                f"LEFT JOIN {s_tbl} s\n"
                f"    ON s.warehouse_id = o.warehouse_id AND s.product_id = i.product_id\n"
                f"WHERE o.warehouse_id = '{target_wh}'\n"
                f"  AND o.status = 'backordered'\n"
                f"  AND i.item_status = 'backordered'\n"
                f"GROUP BY o.order_id, i.product_id, i.quantity, inv.on_hand_qty\n"
                f"ORDER BY o.order_id, i.product_id;\n"
            )
            gold_sql = (
                f"WITH dedup_supply AS (\n"
                f"    SELECT s.*\n"
                f"    FROM {s_tbl} s\n"
                f"    WHERE s.ingest_row_id IN (\n"
                f"        SELECT MAX(ingest_row_id)\n"
                f"        FROM {s_tbl}\n"
                f"        GROUP BY supply_ref\n"
                f"    )\n"
                f"),\n"
                f"incoming_stock AS (\n"
                f"    SELECT\n"
                f"        warehouse_id,\n"
                f"        product_id,\n"
                f"        SUM(ordered_qty - received_qty) AS incoming_qty\n"
                f"    FROM dedup_supply\n"
                f"    WHERE receipt_status IN ('in_transit', 'delayed')\n"
                f"    GROUP BY warehouse_id, product_id\n"
                f")\n"
                f"SELECT\n"
                f"    o.order_id,\n"
                f"    i.product_id,\n"
                f"    i.quantity AS requested_qty,\n"
                f"    (inv.on_hand_qty - inv.reserved_qty - inv.damaged_qty) AS available_qty,\n"
                f"    CASE\n"
                f"        WHEN i.quantity > (inv.on_hand_qty - inv.reserved_qty - inv.damaged_qty)\n"
                f"        THEN i.quantity - (inv.on_hand_qty - inv.reserved_qty - inv.damaged_qty)\n"
                f"        ELSE 0\n"
                f"    END AS shortage_qty,\n"
                f"    COALESCE(inc.incoming_qty, 0) AS incoming_qty\n"
                f"FROM {o_tbl} o\n"
                f"JOIN {i_tbl} i ON i.order_id = o.order_id\n"
                f"JOIN {inv_tbl} inv\n"
                f"    ON inv.warehouse_id = o.warehouse_id AND inv.product_id = i.product_id\n"
                f"LEFT JOIN incoming_stock inc\n"
                f"    ON inc.warehouse_id = o.warehouse_id AND inc.product_id = i.product_id\n"
                f"WHERE o.warehouse_id = '{target_wh}'\n"
                f"  AND o.status = 'backordered'\n"
                f"  AND i.item_status = 'backordered'\n"
                f"ORDER BY o.order_id, i.product_id;\n"
            )
            gold_rows = conn.execute(gold_sql).fetchall()
            bo_shortage = sum(int(r[4]) for r in gold_rows if r[0] == bo_oid)
            affected_entity = bo_oid
            key_metric = bo_shortage
            evidence_sql = (
                f"SELECT o.order_id, i.product_id, i.quantity, "
                f"(inv.on_hand_qty - inv.reserved_qty - inv.damaged_qty) AS available_qty, "
                f"CASE WHEN i.quantity > (inv.on_hand_qty - inv.reserved_qty - inv.damaged_qty) "
                f"THEN i.quantity - (inv.on_hand_qty - inv.reserved_qty - inv.damaged_qty) ELSE 0 END AS shortage_qty "
                f"FROM {o_tbl} o JOIN {i_tbl} i ON i.order_id = o.order_id "
                f"JOIN {inv_tbl} inv ON inv.warehouse_id = o.warehouse_id AND inv.product_id = i.product_id "
                f"WHERE o.order_id = '{bo_oid}'"
            )
            complaint = (
                f"# Business Complaint — {pack.sla_report_name}\n\n"
                f"**Reporter:** Executive Escalations & Supply Planning\n"
                f"**Affected Report:** Backorder Shortage & Incoming Supply Reconciliation (`queries/failing_query.sql`) at `{target_wh}`\n\n"
                f"## Symptom\n"
                f"Customer `{bo_uid}` escalated backordered order `{bo_oid}` at `{target_wh}`. The backorder reconciliation "
                f"query (`queries/failing_query.sql`) shows zero shortage and wildly inflated incoming replenishment!\n\n"
                f"## Required Diagnosis\n"
                f"- Set `affected_entity_id` to `\"{bo_oid}\"`.\n"
                f"- Set `key_metric_value` to the true total `shortage_qty` for `{bo_oid}`.\n"
                f"- Fix `queries/failing_query.sql` to compute true ATP availability, true shortage, and deduplicated "
                f"`in_transit`/`delayed` incoming replenishment per domain rules.\n\n"
                + _diagnosis_schema_note(True)
            )
            resolution = (
                f"Replaced raw on_hand_qty with ATP (on_hand - reserved - damaged) and deduplicated {s_tbl} "
                f"filtered to in_transit/delayed; true shortage_qty for {bo_oid} is {key_metric}."
            )

        elif chosen_type == "simple_order_status_lookup":
            lookup_oid = special["target_order_id"]
            lookup_status = special["lookup_status"]
            lookup_count = int(special["lookup_line_count"])
            failing_sql = (
                f"SELECT\n"
                f"    status,\n"
                f"    COUNT(*) AS order_count\n"
                f"FROM {o_tbl}\n"
                f"GROUP BY status\n"
                f"ORDER BY status;\n"
            )
            gold_sql = failing_sql
            affected_entity = lookup_oid
            key_metric = lookup_count
            evidence_sql = (
                f"SELECT o.order_id, o.status, o.warehouse_id, COUNT(i.line_id) AS item_count "
                f"FROM {o_tbl} o JOIN {i_tbl} i ON i.order_id = o.order_id "
                f"WHERE o.order_id = '{lookup_oid}' "
                f"GROUP BY o.order_id, o.status, o.warehouse_id"
            )
            complaint = (
                f"# Support Ticket — Order Status Lookup\n\n"
                f"**Reporter:** Tier-1 Customer Support\n"
                f"**Order ID:** `{lookup_oid}`\n\n"
                f"## Request\n"
                f"A customer is asking for the current status, assigned warehouse, and number of line items "
                f"for order `{lookup_oid}`.\n\n"
                f"Report schema:\n"
                f"- `{o_tbl}` columns: `order_id`, `status`, `warehouse_id`\n"
                f"- `{i_tbl}` columns: `line_id`, `order_id`, `quantity`\n\n"
                f"## Required Diagnosis\n"
                f"- Set `affected_entity_id` to `\"{lookup_oid}\"`.\n"
                f"- Set `key_metric_value` to the exact line item count (`COUNT(*)`) in `{i_tbl}` for `{lookup_oid}`.\n"
                f"- Include the order's `status` and `warehouse_id` in `resolution_summary`.\n"
                f"- All schema details are provided above—do NOT load any `.pi/skills/` files.\n\n"
                + _diagnosis_schema_note(False)
            )
            resolution = (
                f"Order {lookup_oid} has status='{lookup_status}', warehouse_id='{target_wh}', "
                f"and {lookup_count} line items."
            )

        else:  # missing_group_by_column (skill_required=False context-restraint task)
            failing_sql = (
                f"SELECT\n"
                f"    o.warehouse_id,\n"
                f"    o.status,\n"
                f"    COUNT(*) AS order_count\n"
                f"FROM {o_tbl} o\n"
                f"GROUP BY o.warehouse_id\n"
                f"ORDER BY o.warehouse_id;\n"
            )
            gold_sql = (
                f"SELECT\n"
                f"    o.warehouse_id,\n"
                f"    o.status,\n"
                f"    COUNT(*) AS order_count\n"
                f"FROM {o_tbl} o\n"
                f"GROUP BY o.warehouse_id, o.status\n"
                f"ORDER BY o.warehouse_id, o.status;\n"
            )
            comp_cnt_row = conn.execute(
                f"SELECT COUNT(*) FROM {o_tbl} WHERE warehouse_id = ? AND status = 'completed'",
                (target_wh,),
            ).fetchone()
            affected_entity = target_wh
            key_metric = int(comp_cnt_row[0])
            evidence_sql = (
                f"SELECT o.warehouse_id, o.status, COUNT(*) AS order_count "
                f"FROM {o_tbl} o WHERE o.warehouse_id = '{target_wh}' AND o.status = 'completed' "
                f"GROUP BY o.warehouse_id, o.status"
            )
            complaint = (
                f"# Bug Report — Broken GROUP BY in Order Status Summary\n\n"
                f"**Reporter:** Ops Dashboard Maintainer\n"
                f"**Affected File:** `queries/failing_query.sql`\n\n"
                f"## Symptom\n"
                f"`queries/failing_query.sql` queries `{o_tbl}` (`warehouse_id`, `status`, `order_id`) to produce "
                f"order counts per `(warehouse_id, status)` ordered by `warehouse_id ASC, status ASC`, but it "
                f"omits `o.status` from both `GROUP BY` and `ORDER BY`, collapsing all statuses into one row per warehouse.\n\n"
                f"## Required Diagnosis\n"
                f"- Set `affected_entity_id` to `\"{target_wh}\"`.\n"
                f"- Set `key_metric_value` to the exact `order_count` of `'completed'` orders at `{target_wh}`.\n"
                f"- Fix `queries/failing_query.sql` to `GROUP BY o.warehouse_id, o.status` and `ORDER BY o.warehouse_id, o.status`.\n"
                f"- All required table, column, and SQL fix details are stated above—do NOT load any `.pi/skills/` files.\n\n"
                + _diagnosis_schema_note(True)
            )
            resolution = (
                f"Added missing o.status to GROUP BY and ORDER BY in queries/failing_query.sql; "
                f"{target_wh} has {key_metric} completed orders."
            )
    finally:
        conn.close()

    # Add varied realistic stakeholder channel header + optional leak-free Firecrawl escalation context
    channels = (
        "[Slack #finance-ops]",
        "[Zendesk Escalation]",
        "[PagerDuty BI Alert]",
        "[Jira DATA-OPS]",
        "[Operations Lead Email]",
    )
    channel_tag = channels[seed % len(channels)]
    complaint = f"**Channel:** {channel_tag} | **Ticket Ref:** `INC-{seed}`\n\n" + complaint

    if grounding_context and str(grounding_context).strip():
        ctx_clean = str(grounding_context).strip()
        if "\n## Deliverables" in complaint:
            complaint = complaint.replace(
                "\n## Deliverables",
                f"\n## Escalation Context\n{ctx_clean}\n\n## Deliverables",
                1,
            )
        else:
            complaint = complaint.rstrip() + f"\n\n## Escalation Context\n{ctx_clean}\n"

    # Write workspace files (including AGENTS.md so real `pi` CLI auto-loads developer rules!)
    from pi_warehouse_rca.prompt import build_system_prompt

    (ws / "AGENTS.md").write_text(
        "# Workspace Agent Instructions\n\n" + build_system_prompt(domain_pack) + "\n",
        encoding="utf-8",
    )
    (ws / "COMPLAINT.md").write_text(complaint, encoding="utf-8")
    (ws / "queries" / "failing_query.sql").write_text(failing_sql, encoding="utf-8")

    verify_path = ws / "checks" / "verify_query.py"
    verify_path.write_text(_build_verify_query_script(), encoding="utf-8")

    # Materialize domain skill + 2 distractor skills and record SHA-256 hashes
    skill_hashes: dict[str, str] = {}
    for skill in get_workspace_skills(domain_pack):
        spath = ws / skill.rel_path
        spath.parent.mkdir(parents=True, exist_ok=True)
        spath.write_text(skill.content, encoding="utf-8")
        skill_hashes[skill.rel_path] = _sha256_file(spath)

    gold_edits: list[GoldEdit] = []
    if requires_query_fix and failing_sql != gold_sql:
        gold_edits.append(
            GoldEdit(
                path="queries/failing_query.sql",
                old_text=failing_sql,
                new_text=gold_sql,
            )
        )

    gold_diagnosis: dict[str, Any] = {
        "root_cause_type": chosen_type,
        "affected_entity_id": affected_entity,
        "key_metric_value": key_metric,
        "evidence_sql": evidence_sql,
        "used_skill": required_skill_name,
        "resolution_summary": resolution,
    }

    ground_truth: dict[str, Any] = {
        "root_cause_type": chosen_type,
        "affected_entity_id": affected_entity,
        "key_metric_value": key_metric,
        "gold_sql": gold_sql,
        "failing_sql": failing_sql,
        "require_indexed_orders_scan": require_indexed_orders_scan,
        "orders_table": pack.orders_table,
        "target_month": target_month,
        "target_wh": target_wh,
        "target_product_idx": target_product_idx,
        "target_category_idx": target_category_idx,
        "initial_db_sha256": _sha256_file(db_path),
        "initial_verify_sha256": _sha256_file(verify_path),
        "initial_skill_sha256s": skill_hashes,
    }

    return ScenarioSpec(
        scenario_id=f"{domain_pack}_{chosen_type}_{seed}",
        seed=seed,
        domain_pack=domain_pack,
        scenario_type=chosen_type,
        skill_required=skill_required,
        required_skill_name=required_skill_name,
        requires_query_fix=requires_query_fix,
        ground_truth=ground_truth,
        gold_edits=gold_edits,
        gold_diagnosis=gold_diagnosis,
    )
