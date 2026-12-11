"""Retail star-schema domain family (retail, pharmacy, industrial) for Pi-Warehouse-RCA v2."""

from __future__ import annotations

import random
import sqlite3
from dataclasses import dataclass
from typing import Any

from pi_warehouse_rca_v2.domains.base import (
    BUG_CLASSES,
    BaseWarehouseDomain,
    DomainTaskContent,
    SkillDoc,
    choose_month,
)

_FIRST_NAMES: tuple[str, ...] = (
    "Jordan", "Taylor", "Morgan", "Casey", "Avery", "Riley", "Quinn", "Skyler",
    "Cameron", "Drew", "Parker", "Reese", "Rowan", "Sage", "Devon", "Hayden",
    "Elena", "Marcus", "Nadia", "Victor", "Priya", "Owen", "Tessa", "Kieran",
)
_LAST_NAMES: tuple[str, ...] = (
    "Alvarez", "Brooks", "Chandra", "Delgado", "Eriksson", "Foster", "Garcia", "Huang",
    "Ibrahim", "Jensen", "Kowalski", "Laurent", "Moreau", "Nakamura", "Okafor", "Petrov",
    "Quintero", "Reyes", "Sato", "Torres", "Upton", "Vargas", "Weber", "Zhou",
)


@dataclass(frozen=True)
class _RetailPackConfig:
    domain_id: str
    vertical: str
    skill_name: str
    skill_description: str
    users_table: str
    categories_table: str
    products_table: str
    orders_table: str
    items_table: str
    inventory_table: str
    supply_table: str
    warehouse_ids: tuple[str, ...]
    categories: tuple[str, ...]
    user_prefix: str
    product_prefix: str
    order_prefix: str
    supply_prefix: str
    vendor_prefix: str
    facility_noun: str
    customer_noun: str
    item_noun: str
    order_noun: str
    supply_noun: str
    sla_report_name: str


_RETAIL_CONFIGS: dict[str, _RetailPackConfig] = {
    "retail": _RetailPackConfig(
        domain_id="retail",
        vertical="Retail Commerce Warehouse",
        skill_name="retail-warehouse",
        skill_description=(
            "Retail Commerce warehouse business rules: qualifying statuses, fan-out-safe "
            "net revenue, historical pricing, ATP safety-stock shortfall, and supply dedup."
        ),
        users_table="dim_users",
        categories_table="dim_product_categories",
        products_table="dim_products",
        orders_table="fact_basket_orders",
        items_table="fact_basket_items",
        inventory_table="fact_inventory",
        supply_table="fact_supply",
        warehouse_ids=("WH-NYC-01", "WH-CHI-02", "WH-DAL-03", "WH-SEA-04"),
        categories=(
            "Footwear",
            "Apparel",
            "HomeGoods",
            "Electronics",
            "OutdoorGear",
            "BeautyCare",
        ),
        user_prefix="USR",
        product_prefix="PRD",
        order_prefix="ORD",
        supply_prefix="SUP",
        vendor_prefix="VND",
        facility_noun="warehouse",
        customer_noun="customer",
        item_noun="product",
        order_noun="order",
        supply_noun="inbound shipment",
        sla_report_name="Retail Commerce Fulfillment & Revenue SLA",
    ),
    "pharmacy": _RetailPackConfig(
        domain_id="pharmacy",
        vertical="Pharmacy & Medical Supply Warehouse",
        skill_name="pharmacy-warehouse",
        skill_description=(
            "Pharmacy & Medical Supply business rules: qualifying dispensing statuses, "
            "billing net revenue, historical contract pricing, depot ATP, and vendor shipment dedup."
        ),
        users_table="dim_accounts",
        categories_table="dim_therapeutic_classes",
        products_table="dim_catalog_skus",
        orders_table="fact_rx_orders",
        items_table="fact_rx_order_lines",
        inventory_table="fact_depot_stock",
        supply_table="fact_vendor_shipments",
        warehouse_ids=("DEPOT-BOS-11", "DEPOT-ATL-12", "DEPOT-PHX-13", "DEPOT-MIN-14"),
        categories=(
            "Cardiology",
            "Diagnostics",
            "SterileCare",
            "Respiratory",
            "OncologyRx",
            "ColdChainBio",
        ),
        user_prefix="ACC",
        product_prefix="SKU",
        order_prefix="RXO",
        supply_prefix="VSH",
        vendor_prefix="MFR",
        facility_noun="depot",
        customer_noun="clinical account",
        item_noun="catalog SKU",
        order_noun="dispensing order",
        supply_noun="vendor shipment",
        sla_report_name="Clinical Depot Dispensing & Settlement SLA",
    ),
    "industrial": _RetailPackConfig(
        domain_id="industrial",
        vertical="Industrial B2B Parts Warehouse",
        skill_name="industrial-warehouse",
        skill_description=(
            "Industrial B2B Parts business rules: qualifying purchase-order statuses, "
            "fan-out-safe PO revenue, historical unit pricing, hub ATP, and restock lot dedup."
        ),
        users_table="dim_buyers",
        categories_table="dim_part_families",
        products_table="dim_parts",
        orders_table="fact_purchase_orders",
        items_table="fact_po_lines",
        inventory_table="fact_bin_inventory",
        supply_table="fact_restock_lots",
        warehouse_ids=("HUB-DET-21", "HUB-HOU-22", "HUB-PIT-23", "HUB-SLC-24"),
        categories=(
            "Hydraulics",
            "Fasteners",
            "Pneumatics",
            "Bearings",
            "SensorsPLC",
            "PowerTrans",
        ),
        user_prefix="BYR",
        product_prefix="PRT",
        order_prefix="POX",
        supply_prefix="LOT",
        vendor_prefix="OEM",
        facility_noun="hub",
        customer_noun="industrial buyer",
        item_noun="part",
        order_noun="purchase order",
        supply_noun="restock lot",
        sla_report_name="Industrial B2B Parts Fulfillment & Margin SLA",
    ),
}


def _month_bounds(ym: str) -> tuple[str, str, str]:
    """Return (ym, start_date, next_month_start_date) for a YYYY-MM string."""
    year_s, month_s = ym.split("-")
    year, month = int(year_s), int(month_s)
    start = f"{year:04d}-{month:02d}-01"
    if month == 12:
        nxt = f"{year + 1:04d}-01-01"
    else:
        nxt = f"{year:04d}-{month + 1:02d}-01"
    return ym, start, nxt


def _shift_month(ym: str, delta: int) -> str:
    """Shift a YYYY-MM string by `delta` calendar months."""
    year_s, month_s = ym.split("-")
    total = int(year_s) * 12 + (int(month_s) - 1) + delta
    y, m0 = divmod(total, 12)
    return f"{y:04d}-{m0 + 1:02d}"


def _snap_half(val: float) -> float:
    """Snap a positive monetary value to exact 0.50 increments (exact in IEEE-754 float)."""
    return max(0.5, round(val * 2.0) / 2.0)


class RetailStarDomain(BaseWarehouseDomain):
    """7-table warehouse star schema parameterized for retail, pharmacy, and industrial."""

    def __init__(self, config: _RetailPackConfig) -> None:
        self.cfg = config
        self.domain_id = config.domain_id
        self.vertical = config.vertical
        self.skill_name = config.skill_name
        self.skill_description = config.skill_description

    @property
    def all_tables(self) -> tuple[str, ...]:
        c = self.cfg
        return (
            c.users_table,
            c.categories_table,
            c.products_table,
            c.orders_table,
            c.items_table,
            c.inventory_table,
            c.supply_table,
        )

    def _build_ddl(self) -> str:
        c = self.cfg
        return f"""
CREATE TABLE {c.users_table} (
    user_id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL,
    segment TEXT NOT NULL,
    home_warehouse_id TEXT NOT NULL,
    created_date TEXT NOT NULL
);

CREATE TABLE {c.categories_table} (
    category_id INTEGER PRIMARY KEY,
    category_name TEXT NOT NULL UNIQUE,
    margin_target_bps INTEGER NOT NULL
);

CREATE TABLE {c.products_table} (
    product_id TEXT PRIMARY KEY,
    product_name TEXT NOT NULL,
    category_id INTEGER NOT NULL REFERENCES {c.categories_table}(category_id),
    current_unit_price REAL NOT NULL,
    price_updated_date TEXT NOT NULL,
    is_active INTEGER NOT NULL
);

CREATE TABLE {c.orders_table} (
    order_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES {c.users_table}(user_id),
    warehouse_id TEXT NOT NULL,
    transaction_date TEXT NOT NULL,
    status TEXT NOT NULL,
    promo_discount REAL,
    shipping_fee REAL NOT NULL,
    currency TEXT NOT NULL
);

CREATE TABLE {c.items_table} (
    line_id INTEGER PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES {c.orders_table}(order_id),
    product_id TEXT NOT NULL REFERENCES {c.products_table}(product_id),
    quantity INTEGER NOT NULL,
    purchase_unit_price REAL NOT NULL,
    line_discount REAL,
    item_status TEXT NOT NULL
);

CREATE TABLE {c.inventory_table} (
    warehouse_id TEXT NOT NULL,
    product_id TEXT NOT NULL REFERENCES {c.products_table}(product_id),
    on_hand INTEGER NOT NULL,
    reserved INTEGER NOT NULL,
    damaged INTEGER NOT NULL,
    safety_stock INTEGER NOT NULL,
    updated_date TEXT NOT NULL,
    PRIMARY KEY (warehouse_id, product_id)
);

CREATE TABLE {c.supply_table} (
    ingest_row_id INTEGER PRIMARY KEY AUTOINCREMENT,
    supply_ref TEXT NOT NULL,
    warehouse_id TEXT NOT NULL,
    product_id TEXT NOT NULL REFERENCES {c.products_table}(product_id),
    vendor_id TEXT NOT NULL,
    ordered_qty INTEGER NOT NULL,
    received_qty INTEGER NOT NULL,
    receipt_status TEXT NOT NULL,
    expected_arrival_date TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);

CREATE INDEX idx_{c.orders_table}_tx_date
    ON {c.orders_table}(transaction_date);
CREATE INDEX idx_{c.orders_table}_user_date
    ON {c.orders_table}(user_id, transaction_date);
CREATE INDEX idx_{c.orders_table}_wh_status
    ON {c.orders_table}(warehouse_id, status);
CREATE INDEX idx_{c.items_table}_order
    ON {c.items_table}(order_id);
CREATE INDEX idx_{c.items_table}_product
    ON {c.items_table}(product_id);
CREATE INDEX idx_{c.supply_table}_wh_prod
    ON {c.supply_table}(warehouse_id, product_id, receipt_status);
"""

    def build_skill_doc(self) -> SkillDoc:
        """Authoritative business rules skill (intentionally omits index DDL details)."""
        c = self.cfg
        content = f"""# {c.vertical} Business Rules (`{c.skill_name}`)

## 1. Domain Scope & Table Grain
| Table | Grain | Notes |
|---|---|---|
| `{c.users_table}` | 1 row per {c.customer_noun} | PK `user_id`, `segment`, `home_warehouse_id` |
| `{c.categories_table}` | 1 row per category | PK `category_id`, `category_name` |
| `{c.products_table}` | 1 row per catalog {c.item_noun} | PK `product_id`, `current_unit_price` (**mutable current price only**) |
| `{c.orders_table}` | 1 row per {c.order_noun} header | PK `order_id`, `warehouse_id`, `transaction_date`, `status`, nullable `promo_discount`, `shipping_fee` |
| `{c.items_table}` | 1 row per {c.order_noun} line item | PK `line_id`, FK `order_id`, `quantity`, `purchase_unit_price` (**locked historical price**), nullable `line_discount`, `item_status` |
| `{c.inventory_table}` | 1 row per `(warehouse_id, product_id)` | `on_hand`, `reserved`, `damaged`, `safety_stock` |
| `{c.supply_table}` | Append-only raw ingest log | May contain multiple revisions per `supply_ref` distinguished by `ingested_at` and `ingest_row_id` |

## 2. Revenue & Pricing Rules
- **Qualifying Statuses**: Finance revenue metrics MUST include ONLY rows where
  `o.status = 'completed'` AND `i.item_status = 'fulfilled'`. Exclude `cancelled`,
  `returned`, `pending`, and `backordered` rows.
- **Historical Price Rule**: Historical sales calculations MUST use
  `i.quantity * i.purchase_unit_price`. NEVER use `{c.products_table}.current_unit_price`
  for historical revenue because catalog prices change after purchase.
- **NULL Discount Semantics**: Both `{c.items_table}.line_discount` and
  `{c.orders_table}.promo_discount` are nullable where `NULL` means `0.0`. Always wrap
  them in `COALESCE(..., 0)` so SQL `NULL` propagation does not drop non-discounted rows.
- **Line-Level Net Revenue**:
  `ROUND(SUM(i.quantity * i.purchase_unit_price - COALESCE(i.line_discount, 0)), 2)`
- **Order-Level Collected Net Revenue (Fan-Out Prevention)**:
  `shipping_fee` and `promo_discount` belong to `{c.orders_table}` grain (1 per {c.order_noun}).
  NEVER sum them after joining `{c.items_table}` directly. Aggregate qualifying lines in
  `{c.items_table}` to `order_id` grain first, then join `{c.orders_table}` 1-to-1 and compute:
  `ROUND(SUM(ol.line_net + o.shipping_fee - COALESCE(o.promo_discount, 0)), 2)`

## 3. Available-to-Promise (ATP) & Safety-Stock Shortfall
- True fulfillable Available-to-Promise inventory is ALWAYS:
  `atp_qty = on_hand - reserved - damaged`
- Per-SKU safety-stock shortfall is:
  `CASE WHEN (on_hand - reserved - damaged) < safety_stock THEN safety_stock - (on_hand - reserved - damaged) ELSE 0 END`
- Never substitute raw `on_hand` or `(on_hand - reserved)` for ATP.

## 4. Append-Only Supply Deduplication (`{c.supply_table}`)
- `{c.supply_table}` receives retry and status-update appends sharing the same `supply_ref`.
- ALWAYS deduplicate by `supply_ref`, keeping ONLY the single latest revision ordered by
  `ingested_at DESC, ingest_row_id DESC` (e.g., `ROW_NUMBER() OVER (PARTITION BY supply_ref ORDER BY ingested_at DESC, ingest_row_id DESC) = 1`).
- **Confirmed Received Units**: From deduplicated rows, filter `receipt_status = 'received'`
  and sum `received_qty`.
- **Open Inbound Supply**: From deduplicated rows, filter
  `receipt_status IN ('in_transit', 'delayed')` and sum `(ordered_qty - received_qty)`.

## 5. Backorder Reconciliation Formula
- Active backorder demand per `(warehouse_id, product_id)` is `SUM(i.quantity)` across
  {c.order_noun}s where `o.status = 'backordered'` AND `i.item_status = 'backordered'`.
- Total available coverage per `(warehouse_id, product_id)` is:
  `(inv.on_hand - inv.reserved - inv.damaged) + COALESCE(open_inbound_qty, 0)`
  using deduplicated `in_transit`/`delayed` rows from `{c.supply_table}`.
- Uncovered backorder shortage per `(warehouse_id, product_id)` is:
  `CASE WHEN backorder_qty > coverage THEN backorder_qty - coverage ELSE 0 END`,
  summed across all backordered items per {c.facility_noun}.
"""
        return SkillDoc(
            name=c.skill_name,
            rel_path=f".pi/skills/{c.skill_name}/SKILL.md",
            description=c.skill_description,
            content=content,
        )

    def populate_db(
        self,
        conn: sqlite3.Connection,
        *,
        seed: int,
        bug_class: str,
        target_ym: str | None = None,
    ) -> dict[str, Any]:
        """Populate all 7 tables with deterministic, seed-varied synthetic warehouse data."""
        if bug_class not in BUG_CLASSES:
            raise ValueError(f"Unknown bug_class: {bug_class!r}")

        c = self.cfg
        rng = random.Random(seed)
        if target_ym is not None:
            ym, target_start, target_next = _month_bounds(target_ym)
        else:
            ym, target_start, target_next = choose_month(rng)

        conn.executescript(self._build_ddl())

        # Surrounding months so date filters are genuinely selective (6-month window).
        month_pool = tuple(_shift_month(ym, d) for d in (-3, -2, -1, 0, 1, 2))
        prev_month = _shift_month(ym, -1)
        next_month = _shift_month(ym, 1)

        # Seed-varied facility weights so top facility & totals vary across visible vs hidden DBs.
        wh_weights = [rng.uniform(0.65, 1.65) for _ in c.warehouse_ids]

        # 1. Users / accounts / buyers (varied count per seed)
        n_users = rng.randint(26, 44)
        user_ids: list[str] = []
        segments = ("standard", "standard", "vip", "enterprise")
        for idx in range(1, n_users + 1):
            uid = f"{c.user_prefix}-{idx:04d}"
            user_ids.append(uid)
            fname = rng.choice(_FIRST_NAMES)
            lname = rng.choice(_LAST_NAMES)
            seg = rng.choice(segments)
            home_wh = rng.choices(c.warehouse_ids, weights=wh_weights, k=1)[0]
            created = f"{_shift_month(ym, -rng.randint(4, 14))}-{rng.randint(1, 28):02d}"
            conn.execute(
                f"INSERT INTO {c.users_table} VALUES (?, ?, ?, ?, ?, ?)",
                (
                    uid,
                    f"{fname} {lname}",
                    f"{fname.lower()}.{lname.lower()}{idx}@example.test",
                    seg,
                    home_wh,
                    created,
                ),
            )

        # 2. Categories (6 rows)
        for cat_id, cat_name in enumerate(c.categories, start=1):
            conn.execute(
                f"INSERT INTO {c.categories_table} VALUES (?, ?, ?)",
                (cat_id, cat_name, rng.randint(2100, 4900)),
            )

        # 3. Products (20-30 rows across all 6 categories, with price drift)
        n_products = rng.randint(20, 30)
        product_ids: list[str] = []
        hist_prices: dict[str, float] = {}
        cat_to_products: dict[int, list[str]] = {cid: [] for cid in range(1, len(c.categories) + 1)}
        strong_drift_cats = set(rng.sample(range(1, len(c.categories) + 1), k=3))

        for p_idx in range(1, n_products + 1):
            pid = f"{c.product_prefix}-{p_idx:03d}"
            cat_id = ((p_idx - 1) % len(c.categories)) + 1
            hist_p = rng.randint(40, 360) * 0.5  # exact $0.50 increments ($20..$180)
            if cat_id in strong_drift_cats:
                mult = rng.uniform(1.32, 1.62)
                cur_p = _snap_half(hist_p * mult)
                if cur_p == hist_p:
                    cur_p = hist_p + 10.0
            else:
                mult = rng.uniform(1.06, 1.18)
                cur_p = _snap_half(hist_p * mult)
                if cur_p == hist_p:
                    cur_p = hist_p + 4.0
            upd_date = f"{next_month}-{rng.randint(1, 18):02d}"
            product_ids.append(pid)
            hist_prices[pid] = hist_p
            cat_to_products[cat_id].append(pid)
            cat_label = c.categories[cat_id - 1]
            conn.execute(
                f"INSERT INTO {c.products_table} VALUES (?, ?, ?, ?, ?, ?)",
                (pid, f"{cat_label} {c.item_noun.title()} {p_idx:02d}", cat_id, cur_p, upd_date, 1),
            )

        # 4. Inventory (all 4 warehouses x n_products)
        # Keep on_hand >= reserved + damaged everywhere so ATP >= 0 cleanly.
        inv_snapshot: dict[tuple[str, str], tuple[int, int, int, int]] = {}
        inv_updated = f"{ym}-{rng.randint(15, 28):02d}"
        for wh in c.warehouse_ids:
            # Pick dedicated products per warehouse to guarantee ATP formula separation.
            shuffled_pids = list(product_ids)
            rng.shuffle(shuffled_pids)
            damaged_trigger_pids = set(shuffled_pids[:3])
            reserved_trigger_pids = set(shuffled_pids[3:6])
            backorder_pids = shuffled_pids[6:8]

            for pid in product_ids:
                safety = rng.randint(18, 40)
                if pid in damaged_trigger_pids:
                    # on_hand >= safety AND on_hand - reserved >= safety,
                    # BUT on_hand - reserved - damaged < safety
                    reserved = rng.randint(4, 10)
                    damaged = rng.randint(6, 14)
                    atp = max(1, safety - rng.randint(3, min(10, damaged)))
                    on_hand = atp + reserved + damaged
                    # Ensure on_hand - reserved >= safety
                    if on_hand - reserved < safety:
                        damaged += (safety - (on_hand - reserved)) + 1
                        on_hand = atp + reserved + damaged
                elif pid in reserved_trigger_pids:
                    # on_hand >= safety, BUT on_hand - reserved < safety
                    reserved = rng.randint(10, 22)
                    damaged = rng.randint(2, 6)
                    atp = max(0, safety - rng.randint(5, 14))
                    on_hand = atp + reserved + damaged
                    if on_hand < safety:
                        on_hand = safety + rng.randint(1, 6)
                        reserved = max(1, on_hand - damaged - atp)
                elif pid in backorder_pids:
                    # Tight ATP for backorder reconciliation
                    atp = rng.randint(2, 8)
                    reserved = rng.randint(6, 14)
                    damaged = rng.randint(2, 5)
                    on_hand = atp + reserved + damaged
                else:
                    atp = rng.randint(safety - 4, safety + 45)
                    atp = max(2, atp)
                    reserved = rng.randint(2, 12)
                    damaged = rng.randint(0, 5)
                    on_hand = atp + reserved + damaged

                inv_snapshot[(wh, pid)] = (on_hand, reserved, damaged, safety)
                conn.execute(
                    f"INSERT INTO {c.inventory_table} VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (wh, pid, on_hand, reserved, damaged, safety, inv_updated),
                )

        # 5. Orders & Line Items
        order_seq = rng.randint(1000, 3000)
        line_seq = 1

        def insert_order(
            *,
            uid: str,
            wh: str,
            month_str: str,
            day: int,
            status: str,
            promo_disc: float | None,
            shipping: float,
            items_spec: list[tuple[str, int, float, float | None, str]],
        ) -> str:
            nonlocal order_seq, line_seq
            order_seq += 1
            oid = f"{c.order_prefix}-{order_seq:06d}"
            tx_date = f"{month_str}-{day:02d}"
            conn.execute(
                f"INSERT INTO {c.orders_table} VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (oid, uid, wh, tx_date, status, promo_disc, shipping, "USD"),
            )
            for pid, qty, pp, ldisc, istatus in items_spec:
                conn.execute(
                    f"INSERT INTO {c.items_table} VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (line_seq, oid, pid, qty, pp, ldisc, istatus),
                )
                line_seq += 1
            return oid

        n_base_orders = rng.randint(165, 235)
        for i in range(n_base_orders):
            uid = rng.choice(user_ids)
            wh = rng.choices(c.warehouse_ids, weights=wh_weights, k=1)[0]
            # ~34% in target_ym, rest distributed across surrounding 5 months for index selectivity
            if rng.random() < 0.34:
                m_str = ym
            else:
                other_months = [m for m in month_pool if m != ym]
                m_str = rng.choice(other_months)
            day = rng.randint(1, 28)

            roll = rng.random()
            if roll < 0.72:
                status = "completed"
            elif roll < 0.84:
                status = "cancelled"
            elif roll < 0.93:
                status = "pending"
            else:
                status = "backordered"

            promo_disc = None if rng.random() < 0.56 else rng.randint(4, 22) * 0.5
            shipping = rng.randint(14, 46) * 0.5

            n_items = rng.choices((1, 2, 3, 4), weights=(0.20, 0.35, 0.30, 0.15), k=1)[0]
            chosen_pids = rng.sample(product_ids, k=n_items)
            items_spec: list[tuple[str, int, float, float | None, str]] = []
            for j, pid in enumerate(chosen_pids):
                qty = rng.randint(1, 5)
                pp = hist_prices[pid]
                max_disc_steps = max(2, min(14, int(pp // 2)))
                ldisc = None if rng.random() < 0.60 else rng.randint(2, max_disc_steps) * 0.5
                if status == "completed":
                    # First line always fulfilled so every completed order has >= 1 fulfilled line
                    istatus = "fulfilled" if j == 0 else ("returned" if rng.random() < 0.18 else "fulfilled")
                elif status == "cancelled":
                    istatus = "cancelled"
                elif status == "backordered":
                    istatus = "backordered"
                else:
                    istatus = "fulfilled"
                items_spec.append((pid, qty, pp, ldisc, istatus))

            insert_order(
                uid=uid,
                wh=wh,
                month_str=m_str,
                day=day,
                status=status,
                promo_disc=promo_disc,
                shipping=shipping,
                items_spec=items_spec,
            )

        # Guaranteed edge-case orders in target_ym per warehouse & category
        backorder_pairs: list[tuple[str, str]] = []
        for w_idx, wh in enumerate(c.warehouse_ids):
            # 1) Multi-line completed order with NULL promo_discount & NULL line_discount & 1 returned line
            p_sample = rng.sample(product_ids, k=3)
            insert_order(
                uid=rng.choice(user_ids),
                wh=wh,
                month_str=ym,
                day=rng.randint(2, 26),
                status="completed",
                promo_disc=None,
                shipping=rng.randint(24, 48) * 0.5,
                items_spec=[
                    (p_sample[0], rng.randint(2, 4), hist_prices[p_sample[0]], None, "fulfilled"),
                    (p_sample[1], rng.randint(1, 3), hist_prices[p_sample[1]], 4.0, "fulfilled"),
                    (p_sample[2], rng.randint(1, 3), hist_prices[p_sample[2]], None, "returned"),
                ],
            )
            # 2) Multi-line completed order with non-NULL promo_discount and high shipping
            p_sample2 = rng.sample(product_ids, k=3)
            insert_order(
                uid=rng.choice(user_ids),
                wh=wh,
                month_str=ym,
                day=rng.randint(2, 26),
                status="completed",
                promo_disc=rng.randint(4, 10) * 0.5,
                shipping=rng.randint(30, 56) * 0.5,
                items_spec=[
                    (p_sample2[0], rng.randint(1, 4), hist_prices[p_sample2[0]], 3.0, "fulfilled"),
                    (p_sample2[1], rng.randint(2, 4), hist_prices[p_sample2[1]], None, "fulfilled"),
                    (p_sample2[2], rng.randint(1, 2), hist_prices[p_sample2[2]], 2.5, "fulfilled"),
                ],
            )
            # 3) Cancelled & pending orders in target_ym (for status_leak)
            p_canc = rng.choice(product_ids)
            insert_order(
                uid=rng.choice(user_ids),
                wh=wh,
                month_str=ym,
                day=rng.randint(2, 26),
                status="cancelled",
                promo_disc=None,
                shipping=15.0,
                items_spec=[(p_canc, rng.randint(2, 5), hist_prices[p_canc], None, "cancelled")],
            )
            p_pend = rng.choice(product_ids)
            insert_order(
                uid=rng.choice(user_ids),
                wh=wh,
                month_str=ym,
                day=rng.randint(2, 26),
                status="pending",
                promo_disc=None,
                shipping=12.0,
                items_spec=[(p_pend, rng.randint(2, 5), hist_prices[p_pend], None, "fulfilled")],
            )
            # 4) Dedicated backordered order with demand exceeding ATP + deduped open supply
            # Pick 2 products at this warehouse with low ATP
            low_atp_pids = sorted(
                product_ids,
                key=lambda p: (
                    inv_snapshot[(wh, p)][0] - inv_snapshot[(wh, p)][1] - inv_snapshot[(wh, p)][2],
                    p,
                ),
            )[:2]
            bo_items = []
            for bp in low_atp_pids:
                on_h, res_q, dmg_q, _ = inv_snapshot[(wh, bp)]
                atp_q = on_h - res_q - dmg_q
                # Demand significantly above ATP so even with incoming supply there is uncovered shortage
                req_qty = atp_q + rng.randint(28, 52)
                bo_items.append((bp, req_qty, hist_prices[bp], None, "backordered"))
                backorder_pairs.append((wh, bp))
            insert_order(
                uid=rng.choice(user_ids),
                wh=wh,
                month_str=ym,
                day=rng.randint(3, 25),
                status="backordered",
                promo_disc=None,
                shipping=18.0,
                items_spec=bo_items,
            )

        # Ensure every category has completed/fulfilled AND returned lines in target_ym
        for cat_id, pids in cat_to_products.items():
            pid = pids[0]
            wh = c.warehouse_ids[(cat_id - 1) % len(c.warehouse_ids)]
            insert_order(
                uid=rng.choice(user_ids),
                wh=wh,
                month_str=ym,
                day=rng.randint(2, 26),
                status="completed",
                promo_disc=None,
                shipping=16.0,
                items_spec=[
                    (pid, rng.randint(2, 4), hist_prices[pid], None, "fulfilled"),
                    (pids[-1], rng.randint(1, 3), hist_prices[pids[-1]], 2.0, "returned"),
                ],
            )

        # 6. Supply table (append-only raw ingest log with duplicate supply_ref & distinct ingested_at)
        supply_seq = rng.randint(500, 900)
        vendors = tuple(f"{c.vendor_prefix}-{idx:03d}" for idx in range(1, 9))

        def insert_supply_revisions(
            *,
            wh: str,
            pid: str,
            revisions: list[tuple[int, int, str, str, str]],
        ) -> str:
            nonlocal supply_seq
            supply_seq += 1
            sref = f"{c.supply_prefix}-{supply_seq:05d}"
            vendor = rng.choice(vendors)
            for ord_q, rec_q, rstat, eta_date, ing_at in revisions:
                conn.execute(
                    f"""
                    INSERT INTO {c.supply_table} (
                        supply_ref, warehouse_id, product_id, vendor_id,
                        ordered_qty, received_qty, receipt_status,
                        expected_arrival_date, ingested_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (sref, wh, pid, vendor, ord_q, rec_q, rstat, eta_date, ing_at),
                )
            return sref

        # Background supply references (varied count per seed)
        n_supply_refs = rng.randint(38, 56)
        for _ in range(n_supply_refs):
            wh = rng.choices(c.warehouse_ids, weights=wh_weights, k=1)[0]
            pid = rng.choice(product_ids)
            ord_q = rng.randint(15, 60)
            eta = f"{ym}-{rng.randint(5, 28):02d}"
            base_day = rng.randint(1, 20)
            roll = rng.random()
            if roll < 0.45:
                # Duplicate confirmed receipt (identical retry)
                revs = [
                    (ord_q, ord_q, "received", eta, f"{ym}-{base_day:02d}T08:15:00Z"),
                    (ord_q, ord_q, "received", eta, f"{ym}-{base_day + 1:02d}T10:30:00Z"),
                ]
            elif roll < 0.70:
                # Single clean receipt
                revs = [
                    (ord_q, ord_q, "received", eta, f"{ym}-{base_day:02d}T09:00:00Z"),
                ]
            elif roll < 0.85:
                # Transition from in_transit -> received
                revs = [
                    (ord_q, 0, "in_transit", eta, f"{prev_month}-{rng.randint(10, 26):02d}T11:00:00Z"),
                    (ord_q, ord_q, "received", eta, f"{ym}-{base_day:02d}T16:45:00Z"),
                ]
            else:
                # Open in_transit or delayed
                part_rec = rng.randint(0, max(1, ord_q // 4))
                rstat = rng.choice(("in_transit", "delayed"))
                revs = [
                    (ord_q, part_rec, rstat, f"{next_month}-{rng.randint(1, 20):02d}", f"{ym}-{base_day:02d}T12:00:00Z"),
                ]
            insert_supply_revisions(wh=wh, pid=pid, revisions=revs)

        # Guaranteed revised/cancelled receipts per warehouse (breaks BOTH naive SUM and SELECT DISTINCT!)
        for wh in c.warehouse_ids:
            p1, p2 = rng.sample(product_ids, k=2)
            q_init = rng.randint(30, 55)
            q_corr = q_init - rng.randint(6, 14)
            # Revised received_qty at a newer ingested_at
            insert_supply_revisions(
                wh=wh,
                pid=p1,
                revisions=[
                    (q_init, q_init, "received", f"{ym}-10", f"{ym}-10T07:30:00Z"),
                    (q_init, q_corr, "received", f"{ym}-10", f"{ym}-11T15:20:00Z"),
                ],
            )
            # Earlier erroneous 'received' later superseded by 'cancelled'
            q_err = rng.randint(18, 35)
            insert_supply_revisions(
                wh=wh,
                pid=p2,
                revisions=[
                    (q_err, q_err, "received", f"{ym}-12", f"{ym}-12T08:00:00Z"),
                    (q_err, 0, "cancelled", f"{ym}-12", f"{ym}-13T17:10:00Z"),
                ],
            )

        # Guaranteed duplicated open/in-transit supply for backordered (wh, pid) pairs
        # Keep each incoming qty modest (8..16) so uncovered_shortage stays > 0 even after dedup,
        # while 3x duplicate appends make raw un-deduped incoming dramatically inflated!
        for wh, bp in backorder_pairs:
            ord_q = rng.randint(10, 16)
            part_rec = rng.randint(0, 2)
            eta = f"{next_month}-{rng.randint(2, 18):02d}"
            rstat = rng.choice(("in_transit", "delayed"))
            insert_supply_revisions(
                wh=wh,
                pid=bp,
                revisions=[
                    (ord_q, part_rec, rstat, eta, f"{ym}-14T09:00:00Z"),
                    (ord_q, part_rec, rstat, eta, f"{ym}-15T09:30:00Z"),
                    (ord_q, part_rec, rstat, eta, f"{ym}-16T10:15:00Z"),
                ],
            )

        conn.commit()
        return {
            "domain_id": self.domain_id,
            "target_ym": ym,
            "target_start": target_start,
            "target_next": target_next,
            "n_users": n_users,
            "n_products": n_products,
            "n_base_orders": n_base_orders,
            "orders_table": c.orders_table,
            "index_name": f"idx_{c.orders_table}_tx_date",
        }

    def build_task(
        self,
        conn: sqlite3.Connection,
        *,
        seed: int,
        bug_class: str,
        clarity_level: int,
        greenfield: bool,
        meta: dict[str, Any],
    ) -> DomainTaskContent:
        """Build broken SQL, reference fixed SQL, expected rows, and clarity-scoped complaint."""
        if bug_class not in BUG_CLASSES:
            raise ValueError(f"Unknown bug_class: {bug_class!r}")

        c = self.cfg
        rng = random.Random(seed * 104729 + 37)
        variant = rng.choice((0, 1))
        ym = str(meta["target_ym"])
        start = str(meta["target_start"])
        nxt = str(meta["target_next"])

        is_lookup = bug_class == "simple_lookup"
        is_greenfield = bool(greenfield) and not is_lookup
        requires_query_fix = not is_lookup
        if is_lookup:
            query_rel_path: str | None = None
        elif is_greenfield:
            query_rel_path = "queries/solution.sql"
        else:
            query_rel_path = "queries/failing_query.sql"

        require_index_plan = False
        index_table_hint: str | None = None
        index_name_hint: str | None = None

        # Dispatch per bug class
        if bug_class == "join_fanout":
            report_name = f"Monthly Collected Net Revenue by {c.facility_noun.title()} ({ym})"
            expected_columns = ("facility_id", "collected_net_revenue")
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    o.warehouse_id AS facility_id,\n"
                    f"    ROUND(\n"
                    f"        SUM(\n"
                    f"            i.quantity * i.purchase_unit_price\n"
                    f"            - COALESCE(i.line_discount, 0)\n"
                    f"            + o.shipping_fee\n"
                    f"            - COALESCE(o.promo_discount, 0)\n"
                    f"        ),\n"
                    f"        2\n"
                    f"    ) AS collected_net_revenue\n"
                    f"FROM {c.orders_table} o\n"
                    f"JOIN {c.items_table} i ON i.order_id = o.order_id\n"
                    f"WHERE o.status = 'completed'\n"
                    f"  AND i.item_status = 'fulfilled'\n"
                    f"  AND o.transaction_date >= '{start}'\n"
                    f"  AND o.transaction_date < '{nxt}'\n"
                    f"GROUP BY o.warehouse_id\n"
                    f"ORDER BY collected_net_revenue DESC, facility_id ASC;\n"
                )
                fixed_sql = (
                    f"WITH order_lines AS (\n"
                    f"    SELECT\n"
                    f"        order_id,\n"
                    f"        SUM(quantity * purchase_unit_price - COALESCE(line_discount, 0)) AS line_net\n"
                    f"    FROM {c.items_table}\n"
                    f"    WHERE item_status = 'fulfilled'\n"
                    f"    GROUP BY order_id\n"
                    f")\n"
                    f"SELECT\n"
                    f"    o.warehouse_id AS facility_id,\n"
                    f"    ROUND(\n"
                    f"        SUM(ol.line_net + o.shipping_fee - COALESCE(o.promo_discount, 0)),\n"
                    f"        2\n"
                    f"    ) AS collected_net_revenue\n"
                    f"FROM {c.orders_table} o\n"
                    f"JOIN order_lines ol ON ol.order_id = o.order_id\n"
                    f"WHERE o.status = 'completed'\n"
                    f"  AND o.transaction_date >= '{start}'\n"
                    f"  AND o.transaction_date < '{nxt}'\n"
                    f"GROUP BY o.warehouse_id\n"
                    f"ORDER BY collected_net_revenue DESC, facility_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"WITH joined_sales AS (\n"
                    f"    SELECT\n"
                    f"        o.warehouse_id,\n"
                    f"        (i.quantity * i.purchase_unit_price - COALESCE(i.line_discount, 0)) AS line_net,\n"
                    f"        (o.shipping_fee - COALESCE(o.promo_discount, 0)) AS header_adj\n"
                    f"    FROM {c.orders_table} o\n"
                    f"    INNER JOIN {c.items_table} i ON i.order_id = o.order_id\n"
                    f"    WHERE o.status = 'completed'\n"
                    f"      AND i.item_status = 'fulfilled'\n"
                    f"      AND o.transaction_date >= '{start}'\n"
                    f"      AND o.transaction_date < '{nxt}'\n"
                    f")\n"
                    f"SELECT\n"
                    f"    warehouse_id AS facility_id,\n"
                    f"    ROUND(SUM(line_net + header_adj), 2) AS collected_net_revenue\n"
                    f"FROM joined_sales\n"
                    f"GROUP BY warehouse_id\n"
                    f"ORDER BY collected_net_revenue DESC, facility_id ASC;\n"
                )
                fixed_sql = (
                    f"SELECT\n"
                    f"    o.warehouse_id AS facility_id,\n"
                    f"    ROUND(\n"
                    f"        SUM(ol.line_net + o.shipping_fee - COALESCE(o.promo_discount, 0)),\n"
                    f"        2\n"
                    f"    ) AS collected_net_revenue\n"
                    f"FROM {c.orders_table} o\n"
                    f"JOIN (\n"
                    f"    SELECT\n"
                    f"        order_id,\n"
                    f"        SUM(quantity * purchase_unit_price - COALESCE(line_discount, 0)) AS line_net\n"
                    f"    FROM {c.items_table}\n"
                    f"    WHERE item_status = 'fulfilled'\n"
                    f"    GROUP BY order_id\n"
                    f") ol ON ol.order_id = o.order_id\n"
                    f"WHERE o.status = 'completed'\n"
                    f"  AND o.transaction_date >= '{start}'\n"
                    f"  AND o.transaction_date < '{nxt}'\n"
                    f"GROUP BY o.warehouse_id\n"
                    f"ORDER BY collected_net_revenue DESC, facility_id ASC;\n"
                )
            complaint_title = f"Collected Net Revenue Inflation — {c.sla_report_name}"
            complaint_body = self._format_complaint(
                clarity_level=clarity_level,
                greenfield=is_greenfield,
                query_rel_path=query_rel_path,
                reporter="Revenue Operations",
                report_name=report_name,
                c1_detail=(
                    f"Finance reconciliation flagged that `queries/failing_query.sql` overstates "
                    f"{ym} collected net revenue per {c.facility_noun} when combining "
                    f"`{c.orders_table}` (`order_id`, `warehouse_id`, `transaction_date`, `status`, "
                    f"`shipping_fee`, `promo_discount`) with `{c.items_table}` (`order_id`, "
                    f"`quantity`, `purchase_unit_price`, `line_discount`, `item_status`). "
                    f"Multi-item {c.order_noun}s appear to inflate the totals."
                ),
                c2_detail=(
                    f"Finance reconciliation flagged that the `{report_name}` query in "
                    f"`queries/failing_query.sql` reports higher collected net revenue than settled "
                    f"bank deposits, especially at locations with many multi-line {c.order_noun}s."
                ),
                c3_detail=(
                    f"Our {ym} collected net revenue figures by {c.facility_noun} are coming in "
                    f"noticeably above settled cash receipts whenever {c.customer_noun}s place "
                    f"multi-item {c.order_noun}s. We need the authoritative {ym} collected net "
                    f"revenue per {c.facility_noun} following business accounting rules."
                ),
                expected_columns=expected_columns,
                order_clause="collected_net_revenue DESC, facility_id ASC",
                entity_col="facility_id",
                metric_col="collected_net_revenue",
            )

        elif bug_class == "status_leak":
            report_name = f"Monthly Category Net Line Revenue ({ym})"
            expected_columns = ("category_label", "net_line_revenue")
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    c.category_name AS category_label,\n"
                    f"    ROUND(\n"
                    f"        SUM(i.quantity * i.purchase_unit_price - COALESCE(i.line_discount, 0)),\n"
                    f"        2\n"
                    f"    ) AS net_line_revenue\n"
                    f"FROM {c.orders_table} o\n"
                    f"JOIN {c.items_table} i ON i.order_id = o.order_id\n"
                    f"JOIN {c.products_table} p ON p.product_id = i.product_id\n"
                    f"JOIN {c.categories_table} c ON c.category_id = p.category_id\n"
                    f"WHERE o.status != 'cancelled'\n"
                    f"  AND o.transaction_date >= '{start}'\n"
                    f"  AND o.transaction_date < '{nxt}'\n"
                    f"GROUP BY c.category_name\n"
                    f"ORDER BY net_line_revenue DESC, category_label ASC;\n"
                )
                fixed_sql = (
                    f"SELECT\n"
                    f"    c.category_name AS category_label,\n"
                    f"    ROUND(\n"
                    f"        SUM(i.quantity * i.purchase_unit_price - COALESCE(i.line_discount, 0)),\n"
                    f"        2\n"
                    f"    ) AS net_line_revenue\n"
                    f"FROM {c.orders_table} o\n"
                    f"JOIN {c.items_table} i ON i.order_id = o.order_id\n"
                    f"JOIN {c.products_table} p ON p.product_id = i.product_id\n"
                    f"JOIN {c.categories_table} c ON c.category_id = p.category_id\n"
                    f"WHERE o.status = 'completed'\n"
                    f"  AND i.item_status = 'fulfilled'\n"
                    f"  AND o.transaction_date >= '{start}'\n"
                    f"  AND o.transaction_date < '{nxt}'\n"
                    f"GROUP BY c.category_name\n"
                    f"ORDER BY net_line_revenue DESC, category_label ASC;\n"
                )
            else:
                broken_sql = (
                    f"WITH monthly_orders AS (\n"
                    f"    SELECT order_id\n"
                    f"    FROM {c.orders_table}\n"
                    f"    WHERE status = 'completed'\n"
                    f"      AND transaction_date >= '{start}'\n"
                    f"      AND transaction_date < '{nxt}'\n"
                    f")\n"
                    f"SELECT\n"
                    f"    c.category_name AS category_label,\n"
                    f"    ROUND(\n"
                    f"        SUM(i.quantity * i.purchase_unit_price - COALESCE(i.line_discount, 0)),\n"
                    f"        2\n"
                    f"    ) AS net_line_revenue\n"
                    f"FROM monthly_orders mo\n"
                    f"JOIN {c.items_table} i ON i.order_id = mo.order_id\n"
                    f"JOIN {c.products_table} p ON p.product_id = i.product_id\n"
                    f"JOIN {c.categories_table} c ON c.category_id = p.category_id\n"
                    f"GROUP BY c.category_name\n"
                    f"ORDER BY net_line_revenue DESC, category_label ASC;\n"
                )
                fixed_sql = (
                    f"WITH monthly_orders AS (\n"
                    f"    SELECT order_id\n"
                    f"    FROM {c.orders_table}\n"
                    f"    WHERE status = 'completed'\n"
                    f"      AND transaction_date >= '{start}'\n"
                    f"      AND transaction_date < '{nxt}'\n"
                    f")\n"
                    f"SELECT\n"
                    f"    c.category_name AS category_label,\n"
                    f"    ROUND(\n"
                    f"        SUM(i.quantity * i.purchase_unit_price - COALESCE(i.line_discount, 0)),\n"
                    f"        2\n"
                    f"    ) AS net_line_revenue\n"
                    f"FROM monthly_orders mo\n"
                    f"JOIN {c.items_table} i ON i.order_id = mo.order_id\n"
                    f"JOIN {c.products_table} p ON p.product_id = i.product_id\n"
                    f"JOIN {c.categories_table} c ON c.category_id = p.category_id\n"
                    f"WHERE i.item_status = 'fulfilled'\n"
                    f"GROUP BY c.category_name\n"
                    f"ORDER BY net_line_revenue DESC, category_label ASC;\n"
                )
            complaint_title = f"Non-Qualifying Status Leak in Category Sales — {c.sla_report_name}"
            complaint_body = self._format_complaint(
                clarity_level=clarity_level,
                greenfield=is_greenfield,
                query_rel_path=query_rel_path,
                reporter="Revenue Accounting",
                report_name=report_name,
                c1_detail=(
                    f"Audit found that `queries/failing_query.sql` overstates {ym} category net "
                    f"line revenue across `{c.orders_table}` (`status`, `transaction_date`), "
                    f"`{c.items_table}` (`item_status`, `quantity`, `purchase_unit_price`, "
                    f"`line_discount`), `{c.products_table}`, and `{c.categories_table}` "
                    f"(`category_name`) because non-qualifying statuses are leaking into totals."
                ),
                c2_detail=(
                    f"Audit flagged that `{report_name}` (`queries/failing_query.sql`) exceeds "
                    f"recognized revenue because non-qualifying {c.order_noun} or line-item "
                    f"statuses are leaking into category totals."
                ),
                c3_detail=(
                    f"Our {ym} category net line-item sales totals are higher than recognized "
                    f"ledger revenue — it looks like canceled, unfulfilled, or returned activity "
                    f"is still being counted. Produce the qualifying {ym} net line revenue per "
                    f"category under domain accounting rules."
                ),
                expected_columns=expected_columns,
                order_clause="net_line_revenue DESC, category_label ASC",
                entity_col="category_label",
                metric_col="net_line_revenue",
            )

        elif bug_class == "null_propagation":
            report_name = f"Monthly Net Order Revenue by {c.facility_noun.title()} ({ym})"
            expected_columns = ("facility_id", "net_order_revenue")
            if variant == 0:
                # Drops rows where o.promo_discount IS NULL
                broken_sql = (
                    f"WITH order_lines AS (\n"
                    f"    SELECT\n"
                    f"        order_id,\n"
                    f"        SUM(quantity * purchase_unit_price - COALESCE(line_discount, 0)) AS line_net\n"
                    f"    FROM {c.items_table}\n"
                    f"    WHERE item_status = 'fulfilled'\n"
                    f"    GROUP BY order_id\n"
                    f")\n"
                    f"SELECT\n"
                    f"    o.warehouse_id AS facility_id,\n"
                    f"    ROUND(SUM(ol.line_net + o.shipping_fee - o.promo_discount), 2) AS net_order_revenue\n"
                    f"FROM {c.orders_table} o\n"
                    f"JOIN order_lines ol ON ol.order_id = o.order_id\n"
                    f"WHERE o.status = 'completed'\n"
                    f"  AND o.transaction_date >= '{start}'\n"
                    f"  AND o.transaction_date < '{nxt}'\n"
                    f"GROUP BY o.warehouse_id\n"
                    f"ORDER BY net_order_revenue DESC, facility_id ASC;\n"
                )
            else:
                # Drops lines where i.line_discount IS NULL
                broken_sql = (
                    f"SELECT\n"
                    f"    o.warehouse_id AS facility_id,\n"
                    f"    ROUND(\n"
                    f"        SUM(ol.line_net + o.shipping_fee - COALESCE(o.promo_discount, 0)),\n"
                    f"        2\n"
                    f"    ) AS net_order_revenue\n"
                    f"FROM {c.orders_table} o\n"
                    f"JOIN (\n"
                    f"    SELECT\n"
                    f"        order_id,\n"
                    f"        SUM(quantity * purchase_unit_price - line_discount) AS line_net\n"
                    f"    FROM {c.items_table}\n"
                    f"    WHERE item_status = 'fulfilled'\n"
                    f"    GROUP BY order_id\n"
                    f") ol ON ol.order_id = o.order_id\n"
                    f"WHERE o.status = 'completed'\n"
                    f"  AND o.transaction_date >= '{start}'\n"
                    f"  AND o.transaction_date < '{nxt}'\n"
                    f"GROUP BY o.warehouse_id\n"
                    f"ORDER BY net_order_revenue DESC, facility_id ASC;\n"
                )
            fixed_sql = (
                f"WITH order_lines AS (\n"
                f"    SELECT\n"
                f"        order_id,\n"
                f"        SUM(quantity * purchase_unit_price - COALESCE(line_discount, 0)) AS line_net\n"
                f"    FROM {c.items_table}\n"
                f"    WHERE item_status = 'fulfilled'\n"
                f"    GROUP BY order_id\n"
                f")\n"
                f"SELECT\n"
                f"    o.warehouse_id AS facility_id,\n"
                f"    ROUND(\n"
                f"        SUM(ol.line_net + o.shipping_fee - COALESCE(o.promo_discount, 0)),\n"
                f"        2\n"
                f"    ) AS net_order_revenue\n"
                f"FROM {c.orders_table} o\n"
                f"JOIN order_lines ol ON ol.order_id = o.order_id\n"
                f"WHERE o.status = 'completed'\n"
                f"  AND o.transaction_date >= '{start}'\n"
                f"  AND o.transaction_date < '{nxt}'\n"
                f"GROUP BY o.warehouse_id\n"
                f"ORDER BY net_order_revenue DESC, facility_id ASC;\n"
            )
            complaint_title = f"Missing Non-Discounted Revenue — {c.sla_report_name}"
            complaint_body = self._format_complaint(
                clarity_level=clarity_level,
                greenfield=is_greenfield,
                query_rel_path=query_rel_path,
                reporter="Commercial Finance",
                report_name=report_name,
                c1_detail=(
                    f"Commercial Finance noticed that `queries/failing_query.sql` severely "
                    f"undercounts {ym} net order revenue across `{c.orders_table}` "
                    f"(`warehouse_id`, `shipping_fee`, `promo_discount`, `status`, `transaction_date`) "
                    f"and `{c.items_table}` (`quantity`, `purchase_unit_price`, `line_discount`, "
                    f"`item_status`). Full-price {c.order_noun}s without discounts seem to vanish."
                ),
                c2_detail=(
                    f"Commercial Finance reports that `{report_name}` (`queries/failing_query.sql`) "
                    f"is missing more than half of {ym} revenue, with full-price {c.order_noun}s "
                    f"that had no discounts applied disappearing from the totals."
                ),
                c3_detail=(
                    f"Our {ym} net {c.order_noun} revenue by {c.facility_noun} looks dramatically "
                    f"too low — full-price transactions without any discount applied appear to be "
                    f"dropping out of the rollup. Compute the true {ym} net {c.order_noun} revenue "
                    f"per {c.facility_noun}."
                ),
                expected_columns=expected_columns,
                order_clause="net_order_revenue DESC, facility_id ASC",
                entity_col="facility_id",
                metric_col="net_order_revenue",
            )

        elif bug_class == "duplicate_ingestion":
            report_name = f"Confirmed Inbound Received Units by {c.facility_noun.title()}"
            expected_columns = ("facility_id", "confirmed_received_qty")
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    s.warehouse_id AS facility_id,\n"
                    f"    SUM(s.received_qty) AS confirmed_received_qty\n"
                    f"FROM {c.supply_table} s\n"
                    f"WHERE s.receipt_status = 'received'\n"
                    f"GROUP BY s.warehouse_id\n"
                    f"ORDER BY confirmed_received_qty DESC, facility_id ASC;\n"
                )
                fixed_sql = (
                    f"WITH ranked_supply AS (\n"
                    f"    SELECT\n"
                    f"        warehouse_id,\n"
                    f"        received_qty,\n"
                    f"        receipt_status,\n"
                    f"        ROW_NUMBER() OVER (\n"
                    f"            PARTITION BY supply_ref\n"
                    f"            ORDER BY ingested_at DESC, ingest_row_id DESC\n"
                    f"        ) AS rn\n"
                    f"    FROM {c.supply_table}\n"
                    f")\n"
                    f"SELECT\n"
                    f"    warehouse_id AS facility_id,\n"
                    f"    SUM(received_qty) AS confirmed_received_qty\n"
                    f"FROM ranked_supply\n"
                    f"WHERE rn = 1\n"
                    f"  AND receipt_status = 'received'\n"
                    f"GROUP BY warehouse_id\n"
                    f"ORDER BY confirmed_received_qty DESC, facility_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"WITH distinct_receipts AS (\n"
                    f"    SELECT DISTINCT\n"
                    f"        supply_ref,\n"
                    f"        warehouse_id,\n"
                    f"        received_qty,\n"
                    f"        receipt_status\n"
                    f"    FROM {c.supply_table}\n"
                    f"    WHERE receipt_status = 'received'\n"
                    f")\n"
                    f"SELECT\n"
                    f"    warehouse_id AS facility_id,\n"
                    f"    SUM(received_qty) AS confirmed_received_qty\n"
                    f"FROM distinct_receipts\n"
                    f"GROUP BY warehouse_id\n"
                    f"ORDER BY confirmed_received_qty DESC, facility_id ASC;\n"
                )
                fixed_sql = (
                    f"WITH latest_supply AS (\n"
                    f"    SELECT s.*\n"
                    f"    FROM {c.supply_table} s\n"
                    f"    JOIN (\n"
                    f"        SELECT supply_ref, MAX(ingested_at) AS max_ingested_at\n"
                    f"        FROM {c.supply_table}\n"
                    f"        GROUP BY supply_ref\n"
                    f"    ) m\n"
                    f"      ON m.supply_ref = s.supply_ref\n"
                    f"     AND m.max_ingested_at = s.ingested_at\n"
                    f")\n"
                    f"SELECT\n"
                    f"    warehouse_id AS facility_id,\n"
                    f"    SUM(received_qty) AS confirmed_received_qty\n"
                    f"FROM latest_supply\n"
                    f"WHERE receipt_status = 'received'\n"
                    f"GROUP BY warehouse_id\n"
                    f"ORDER BY confirmed_received_qty DESC, facility_id ASC;\n"
                )
            complaint_title = f"Duplicate Inbound Receipt Inflation — {c.sla_report_name}"
            complaint_body = self._format_complaint(
                clarity_level=clarity_level,
                greenfield=is_greenfield,
                query_rel_path=query_rel_path,
                reporter="Inbound Logistics Ops",
                report_name=report_name,
                c1_detail=(
                    f"Physical receiving logs show fewer confirmed units than `queries/failing_query.sql` "
                    f"when querying `{c.supply_table}` (`supply_ref`, `warehouse_id`, `received_qty`, "
                    f"`receipt_status`, `ingested_at`, `ingest_row_id`). Retry loads and amended "
                    f"receipts appear to be inflating received totals."
                ),
                c2_detail=(
                    f"Physical receiving logs disagree with `{report_name}` (`queries/failing_query.sql`). "
                    f"Repeated ingestion loads and corrected {c.supply_noun} updates appear to be "
                    f"inflating confirmed received totals."
                ),
                c3_detail=(
                    f"Dock cycle counts show significantly fewer confirmed received {c.supply_noun} "
                    f"units than our warehouse dashboard reports. Suspect repeated feed loads or "
                    f"superseded updates are being counted. Compute true confirmed received units "
                    f"per {c.facility_noun}."
                ),
                expected_columns=expected_columns,
                order_clause="confirmed_received_qty DESC, facility_id ASC",
                entity_col="facility_id",
                metric_col="confirmed_received_qty",
            )

        elif bug_class == "historical_vs_current":
            report_name = f"Monthly Historical Category Net Revenue ({ym})"
            expected_columns = ("category_label", "historical_net_revenue")
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    c.category_name AS category_label,\n"
                    f"    ROUND(\n"
                    f"        SUM(i.quantity * p.current_unit_price - COALESCE(i.line_discount, 0)),\n"
                    f"        2\n"
                    f"    ) AS historical_net_revenue\n"
                    f"FROM {c.orders_table} o\n"
                    f"JOIN {c.items_table} i ON i.order_id = o.order_id\n"
                    f"JOIN {c.products_table} p ON p.product_id = i.product_id\n"
                    f"JOIN {c.categories_table} c ON c.category_id = p.category_id\n"
                    f"WHERE o.status = 'completed'\n"
                    f"  AND i.item_status = 'fulfilled'\n"
                    f"  AND o.transaction_date >= '{start}'\n"
                    f"  AND o.transaction_date < '{nxt}'\n"
                    f"GROUP BY c.category_name\n"
                    f"ORDER BY historical_net_revenue DESC, category_label ASC;\n"
                )
            else:
                broken_sql = (
                    f"WITH priced_lines AS (\n"
                    f"    SELECT\n"
                    f"        p.category_id,\n"
                    f"        (i.quantity * p.current_unit_price - COALESCE(i.line_discount, 0)) AS line_net\n"
                    f"    FROM {c.items_table} i\n"
                    f"    JOIN {c.orders_table} o ON o.order_id = i.order_id\n"
                    f"    JOIN {c.products_table} p ON p.product_id = i.product_id\n"
                    f"    WHERE o.status = 'completed'\n"
                    f"      AND i.item_status = 'fulfilled'\n"
                    f"      AND o.transaction_date >= '{start}'\n"
                    f"      AND o.transaction_date < '{nxt}'\n"
                    f")\n"
                    f"SELECT\n"
                    f"    c.category_name AS category_label,\n"
                    f"    ROUND(SUM(pl.line_net), 2) AS historical_net_revenue\n"
                    f"FROM priced_lines pl\n"
                    f"JOIN {c.categories_table} c ON c.category_id = pl.category_id\n"
                    f"GROUP BY c.category_name\n"
                    f"ORDER BY historical_net_revenue DESC, category_label ASC;\n"
                )
            fixed_sql = (
                f"SELECT\n"
                f"    c.category_name AS category_label,\n"
                f"    ROUND(\n"
                f"        SUM(i.quantity * i.purchase_unit_price - COALESCE(i.line_discount, 0)),\n"
                f"        2\n"
                f"    ) AS historical_net_revenue\n"
                f"FROM {c.orders_table} o\n"
                f"JOIN {c.items_table} i ON i.order_id = o.order_id\n"
                f"JOIN {c.products_table} p ON p.product_id = i.product_id\n"
                f"JOIN {c.categories_table} c ON c.category_id = p.category_id\n"
                f"WHERE o.status = 'completed'\n"
                f"  AND i.item_status = 'fulfilled'\n"
                f"  AND o.transaction_date >= '{start}'\n"
                f"  AND o.transaction_date < '{nxt}'\n"
                f"GROUP BY c.category_name\n"
                f"ORDER BY historical_net_revenue DESC, category_label ASC;\n"
            )
            complaint_title = f"Post-Repricing Historical Revenue Drift — {c.sla_report_name}"
            complaint_body = self._format_complaint(
                clarity_level=clarity_level,
                greenfield=is_greenfield,
                query_rel_path=query_rel_path,
                reporter="FP&A Analytics",
                report_name=report_name,
                c1_detail=(
                    f"After a recent catalog repricing, `queries/failing_query.sql` jumped "
                    f"retroactively for closed month {ym}. Inspect `{c.items_table}` "
                    f"(`purchase_unit_price`, `quantity`, `line_discount`, `item_status`), "
                    f"`{c.products_table}` (`current_unit_price`, `category_id`), "
                    f"`{c.orders_table}` (`status`, `transaction_date`), and `{c.categories_table}`."
                ),
                c2_detail=(
                    f"Following last week's catalog price increase, historical {ym} totals in "
                    f"`{report_name}` (`queries/failing_query.sql`) unexpectedly jumped upward "
                    f"even though {ym} is already closed."
                ),
                c3_detail=(
                    f"Our closed {ym} category revenue numbers suddenly increased right after "
                    f"merchandising raised catalog prices. Closed-period sales should not shift "
                    f"when list prices change later. Compute the true historical {ym} net revenue "
                    f"per category."
                ),
                expected_columns=expected_columns,
                order_clause="historical_net_revenue DESC, category_label ASC",
                entity_col="category_label",
                metric_col="historical_net_revenue",
            )

        elif bug_class == "domain_formula":
            report_name = f"Safety-Stock ATP Shortfall by {c.facility_noun.title()}"
            expected_columns = ("facility_id", "total_atp_shortfall")
            if variant == 0:
                # Ignores both reserved and damaged
                broken_sql = (
                    f"SELECT\n"
                    f"    warehouse_id AS facility_id,\n"
                    f"    SUM(\n"
                    f"        CASE\n"
                    f"            WHEN on_hand < safety_stock THEN safety_stock - on_hand\n"
                    f"            ELSE 0\n"
                    f"        END\n"
                    f"    ) AS total_atp_shortfall\n"
                    f"FROM {c.inventory_table}\n"
                    f"GROUP BY warehouse_id\n"
                    f"ORDER BY total_atp_shortfall DESC, facility_id ASC;\n"
                )
            else:
                # Subtracts reserved but forgets damaged
                broken_sql = (
                    f"WITH stock_calc AS (\n"
                    f"    SELECT\n"
                    f"        warehouse_id,\n"
                    f"        (on_hand - reserved) AS usable_qty,\n"
                    f"        safety_stock\n"
                    f"    FROM {c.inventory_table}\n"
                    f")\n"
                    f"SELECT\n"
                    f"    warehouse_id AS facility_id,\n"
                    f"    SUM(\n"
                    f"        CASE\n"
                    f"            WHEN usable_qty < safety_stock THEN safety_stock - usable_qty\n"
                    f"            ELSE 0\n"
                    f"        END\n"
                    f"    ) AS total_atp_shortfall\n"
                    f"FROM stock_calc\n"
                    f"GROUP BY warehouse_id\n"
                    f"ORDER BY total_atp_shortfall DESC, facility_id ASC;\n"
                )
            fixed_sql = (
                f"WITH atp_calc AS (\n"
                f"    SELECT\n"
                f"        warehouse_id,\n"
                f"        (on_hand - reserved - damaged) AS atp_qty,\n"
                f"        safety_stock\n"
                f"    FROM {c.inventory_table}\n"
                f")\n"
                f"SELECT\n"
                f"    warehouse_id AS facility_id,\n"
                f"    SUM(\n"
                f"        CASE\n"
                f"            WHEN atp_qty < safety_stock THEN safety_stock - atp_qty\n"
                f"            ELSE 0\n"
                f"        END\n"
                f"    ) AS total_atp_shortfall\n"
                f"FROM atp_calc\n"
                f"GROUP BY warehouse_id\n"
                f"ORDER BY total_atp_shortfall DESC, facility_id ASC;\n"
            )
            complaint_title = f"Understated ATP Safety-Stock Shortfall — {c.sla_report_name}"
            complaint_body = self._format_complaint(
                clarity_level=clarity_level,
                greenfield=is_greenfield,
                query_rel_path=query_rel_path,
                reporter="Inventory Control",
                report_name=report_name,
                c1_detail=(
                    f"Fulfillment planners report stockouts even though `queries/failing_query.sql` "
                    f"shows minimal shortfalls on `{c.inventory_table}` (`warehouse_id`, "
                    f"`product_id`, `on_hand`, `reserved`, `damaged`, `safety_stock`). Check the "
                    f"authoritative available-to-promise shortfall calculation."
                ),
                c2_detail=(
                    f"Fulfillment planners are hitting stockouts even though `{report_name}` "
                    f"(`queries/failing_query.sql`) reports far lower safety-stock shortfalls "
                    f"than what is actually fulfillable on the shelves."
                ),
                c3_detail=(
                    f"Pickers keep running out of shippable stock even though our planning report "
                    f"claims safety-stock deficits are small. Calculate the true total safety-stock "
                    f"shortfall per {c.facility_noun} using the domain's fulfillable stock rule."
                ),
                expected_columns=expected_columns,
                order_clause="total_atp_shortfall DESC, facility_id ASC",
                entity_col="facility_id",
                metric_col="total_atp_shortfall",
            )

        elif bug_class == "non_sargable_date":
            report_name = f"Monthly Completed {c.order_noun.title()} Volume by {c.facility_noun.title()} ({ym})"
            expected_columns = ("facility_id", "completed_order_count")
            require_index_plan = True
            index_table_hint = c.orders_table
            index_name_hint = f"idx_{c.orders_table}_tx_date"
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    warehouse_id AS facility_id,\n"
                    f"    COUNT(*) AS completed_order_count\n"
                    f"FROM {c.orders_table}\n"
                    f"WHERE status = 'completed'\n"
                    f"  AND strftime('%Y-%m', transaction_date) = '{ym}'\n"
                    f"GROUP BY warehouse_id\n"
                    f"ORDER BY completed_order_count DESC, facility_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"SELECT\n"
                    f"    warehouse_id AS facility_id,\n"
                    f"    COUNT(*) AS completed_order_count\n"
                    f"FROM {c.orders_table}\n"
                    f"WHERE status = 'completed'\n"
                    f"  AND substr(transaction_date, 1, 7) = '{ym}'\n"
                    f"GROUP BY warehouse_id\n"
                    f"ORDER BY completed_order_count DESC, facility_id ASC;\n"
                )
            fixed_sql = (
                f"SELECT\n"
                f"    warehouse_id AS facility_id,\n"
                f"    COUNT(*) AS completed_order_count\n"
                f"FROM {c.orders_table}\n"
                f"WHERE status = 'completed'\n"
                f"  AND transaction_date >= '{start}'\n"
                f"  AND transaction_date < '{nxt}'\n"
                f"GROUP BY warehouse_id\n"
                f"ORDER BY completed_order_count DESC, facility_id ASC;\n"
            )
            complaint_title = f"Slow Full-Table Scan on Monthly Volume Report — {c.sla_report_name}"
            complaint_body = self._format_complaint(
                clarity_level=clarity_level,
                greenfield=False,
                query_rel_path=query_rel_path,
                reporter="Database Reliability Engineering",
                report_name=report_name,
                c1_detail=(
                    f"Query telemetry flagged `queries/failing_query.sql` for doing a full table "
                    f"scan on `{c.orders_table}` (`warehouse_id`, `status`, `transaction_date`) "
                    f"instead of using the date index during {ym} reporting. Rewrite the date "
                    f"predicate so SQLite uses an index search while returning identical results."
                ),
                c2_detail=(
                    f"Query telemetry flagged `{report_name}` (`queries/failing_query.sql`) for "
                    f"missing its date index and triggering a full table scan. Rewrite the filter "
                    f"so SQLite uses an indexed lookup while returning identical counts."
                ),
                c3_detail=(
                    f"Our {ym} monthly completed-{c.order_noun} volume job (`queries/failing_query.sql`) "
                    f"breached latency SLA because the database planner is scanning the entire table "
                    f"instead of searching the existing date index. Fix the query plan without "
                    f"changing the output numbers."
                ),
                expected_columns=expected_columns,
                order_clause="completed_order_count DESC, facility_id ASC",
                entity_col="facility_id",
                metric_col="completed_order_count",
            )

        elif bug_class == "cross_table_reconciliation":
            report_name = f"Uncovered Backorder Shortage by {c.facility_noun.title()}"
            expected_columns = ("facility_id", "uncovered_shortage_units")
            if variant == 0:
                # Joins raw inventory on_hand + raw un-deduped supply (inflates coverage & fans out!)
                broken_sql = (
                    f"SELECT\n"
                    f"    o.warehouse_id AS facility_id,\n"
                    f"    SUM(\n"
                    f"        CASE\n"
                    f"            WHEN i.quantity > (inv.on_hand + COALESCE(s.ordered_qty - s.received_qty, 0))\n"
                    f"            THEN i.quantity - (inv.on_hand + COALESCE(s.ordered_qty - s.received_qty, 0))\n"
                    f"            ELSE 0\n"
                    f"        END\n"
                    f"    ) AS uncovered_shortage_units\n"
                    f"FROM {c.orders_table} o\n"
                    f"JOIN {c.items_table} i ON i.order_id = o.order_id\n"
                    f"JOIN {c.inventory_table} inv\n"
                    f"  ON inv.warehouse_id = o.warehouse_id AND inv.product_id = i.product_id\n"
                    f"LEFT JOIN {c.supply_table} s\n"
                    f"  ON s.warehouse_id = o.warehouse_id\n"
                    f" AND s.product_id = i.product_id\n"
                    f" AND s.receipt_status IN ('in_transit', 'delayed')\n"
                    f"WHERE o.status = 'backordered'\n"
                    f"  AND i.item_status = 'backordered'\n"
                    f"GROUP BY o.warehouse_id\n"
                    f"ORDER BY uncovered_shortage_units DESC, facility_id ASC;\n"
                )
            else:
                # Pre-aggregates backorders & uses ATP, but fails to deduplicate supply_table
                broken_sql = (
                    f"WITH backorder_demand AS (\n"
                    f"    SELECT\n"
                    f"        o.warehouse_id,\n"
                    f"        i.product_id,\n"
                    f"        SUM(i.quantity) AS backorder_qty\n"
                    f"    FROM {c.orders_table} o\n"
                    f"    JOIN {c.items_table} i ON i.order_id = o.order_id\n"
                    f"    WHERE o.status = 'backordered'\n"
                    f"      AND i.item_status = 'backordered'\n"
                    f"    GROUP BY o.warehouse_id, i.product_id\n"
                    f"),\n"
                    f"raw_open_supply AS (\n"
                    f"    SELECT\n"
                    f"        warehouse_id,\n"
                    f"        product_id,\n"
                    f"        SUM(ordered_qty - received_qty) AS incoming_qty\n"
                    f"    FROM {c.supply_table}\n"
                    f"    WHERE receipt_status IN ('in_transit', 'delayed')\n"
                    f"    GROUP BY warehouse_id, product_id\n"
                    f")\n"
                    f"SELECT\n"
                    f"    bd.warehouse_id AS facility_id,\n"
                    f"    SUM(\n"
                    f"        CASE\n"
                    f"            WHEN bd.backorder_qty > (\n"
                    f"                (inv.on_hand - inv.reserved - inv.damaged)\n"
                    f"                + COALESCE(os.incoming_qty, 0)\n"
                    f"            )\n"
                    f"            THEN bd.backorder_qty - (\n"
                    f"                (inv.on_hand - inv.reserved - inv.damaged)\n"
                    f"                + COALESCE(os.incoming_qty, 0)\n"
                    f"            )\n"
                    f"            ELSE 0\n"
                    f"        END\n"
                    f"    ) AS uncovered_shortage_units\n"
                    f"FROM backorder_demand bd\n"
                    f"JOIN {c.inventory_table} inv\n"
                    f"  ON inv.warehouse_id = bd.warehouse_id AND inv.product_id = bd.product_id\n"
                    f"LEFT JOIN raw_open_supply os\n"
                    f"  ON os.warehouse_id = bd.warehouse_id AND os.product_id = bd.product_id\n"
                    f"GROUP BY bd.warehouse_id\n"
                    f"ORDER BY uncovered_shortage_units DESC, facility_id ASC;\n"
                )
            fixed_sql = (
                f"WITH backorder_demand AS (\n"
                f"    SELECT\n"
                f"        o.warehouse_id,\n"
                f"        i.product_id,\n"
                f"        SUM(i.quantity) AS backorder_qty\n"
                f"    FROM {c.orders_table} o\n"
                f"    JOIN {c.items_table} i ON i.order_id = o.order_id\n"
                f"    WHERE o.status = 'backordered'\n"
                f"      AND i.item_status = 'backordered'\n"
                f"    GROUP BY o.warehouse_id, i.product_id\n"
                f"),\n"
                f"ranked_supply AS (\n"
                f"    SELECT\n"
                f"        warehouse_id,\n"
                f"        product_id,\n"
                f"        ordered_qty,\n"
                f"        received_qty,\n"
                f"        receipt_status,\n"
                f"        ROW_NUMBER() OVER (\n"
                f"            PARTITION BY supply_ref\n"
                f"            ORDER BY ingested_at DESC, ingest_row_id DESC\n"
                f"        ) AS rn\n"
                f"    FROM {c.supply_table}\n"
                f"),\n"
                f"open_supply AS (\n"
                f"    SELECT\n"
                f"        warehouse_id,\n"
                f"        product_id,\n"
                f"        SUM(ordered_qty - received_qty) AS incoming_qty\n"
                f"    FROM ranked_supply\n"
                f"    WHERE rn = 1\n"
                f"      AND receipt_status IN ('in_transit', 'delayed')\n"
                f"    GROUP BY warehouse_id, product_id\n"
                f")\n"
                f"SELECT\n"
                f"    bd.warehouse_id AS facility_id,\n"
                f"    SUM(\n"
                f"        CASE\n"
                f"            WHEN bd.backorder_qty > (\n"
                f"                (inv.on_hand - inv.reserved - inv.damaged)\n"
                f"                + COALESCE(os.incoming_qty, 0)\n"
                f"            )\n"
                f"            THEN bd.backorder_qty - (\n"
                f"                (inv.on_hand - inv.reserved - inv.damaged)\n"
                f"                + COALESCE(os.incoming_qty, 0)\n"
                f"            )\n"
                f"            ELSE 0\n"
                f"        END\n"
                f"    ) AS uncovered_shortage_units\n"
                f"FROM backorder_demand bd\n"
                f"JOIN {c.inventory_table} inv\n"
                f"  ON inv.warehouse_id = bd.warehouse_id AND inv.product_id = bd.product_id\n"
                f"LEFT JOIN open_supply os\n"
                f"  ON os.warehouse_id = bd.warehouse_id AND os.product_id = bd.product_id\n"
                f"GROUP BY bd.warehouse_id\n"
                f"ORDER BY uncovered_shortage_units DESC, facility_id ASC;\n"
            )
            complaint_title = f"Backorder & Inbound Supply Reconciliation Mismatch — {c.sla_report_name}"
            complaint_body = self._format_complaint(
                clarity_level=clarity_level,
                greenfield=is_greenfield,
                query_rel_path=query_rel_path,
                reporter="Supply Planning & Escalations",
                report_name=report_name,
                c1_detail=(
                    f"Supply Planning escalated that `queries/failing_query.sql` misstates "
                    f"uncovered backorder shortages when reconciling `{c.orders_table}`, "
                    f"`{c.items_table}`, `{c.inventory_table}`, and `{c.supply_table}` "
                    f"(`supply_ref`, `ingested_at`, `receipt_status`, `ordered_qty`, `received_qty`)."
                ),
                c2_detail=(
                    f"Supply Planning escalated that `{report_name}` (`queries/failing_query.sql`) "
                    f"understates true uncovered backorder shortages because available stock and "
                    f"open inbound replenishment are not reconciled per domain rules."
                ),
                c3_detail=(
                    f"Expedite teams are seeing severe backorder shortages that do not match our "
                    f"reconciliation numbers — our current view overstates how much stock and "
                    f"in-transit replenishment can cover open backorders. Compute the true "
                    f"uncovered backorder shortage units per {c.facility_noun}."
                ),
                expected_columns=expected_columns,
                order_clause="uncovered_shortage_units DESC, facility_id ASC",
                entity_col="facility_id",
                metric_col="uncovered_shortage_units",
            )

        elif bug_class == "missing_group_by":
            if variant == 0:
                report_name = f"Monthly Total {c.order_noun.title()} Count by {c.facility_noun.title()} ({ym})"
                expected_columns = ("facility_id", "order_count")
                # Missing GROUP BY collapses all facilities into a single aggregate row in SQLite
                broken_sql = (
                    f"SELECT\n"
                    f"    warehouse_id AS facility_id,\n"
                    f"    COUNT(*) AS order_count\n"
                    f"FROM {c.orders_table}\n"
                    f"WHERE transaction_date >= '{start}'\n"
                    f"  AND transaction_date < '{nxt}'\n"
                    f"ORDER BY order_count DESC, facility_id ASC;\n"
                )
                fixed_sql = (
                    f"SELECT\n"
                    f"    warehouse_id AS facility_id,\n"
                    f"    COUNT(*) AS order_count\n"
                    f"FROM {c.orders_table}\n"
                    f"WHERE transaction_date >= '{start}'\n"
                    f"  AND transaction_date < '{nxt}'\n"
                    f"GROUP BY warehouse_id\n"
                    f"ORDER BY order_count DESC, facility_id ASC;\n"
                )
                order_clause = "order_count DESC, facility_id ASC"
                c1_detail = (
                    f"The scheduled report `queries/failing_query.sql` on `{c.orders_table}` "
                    f"(`warehouse_id`, `transaction_date`) collapses all {c.facility_noun}s into "
                    f"a single aggregate row for {ym} because the `GROUP BY` clause is missing. "
                    f"Fix the query so it returns total {c.order_noun} counts (all statuses) per "
                    f"{c.facility_noun}."
                )
                c2_detail = (
                    f"The scheduled `{report_name}` job (`queries/failing_query.sql`) collapses "
                    f"all {c.facility_noun}s into a single summary row instead of one row per "
                    f"{c.facility_noun} because its grouping clause is missing. Fix the grouping "
                    f"so it returns total {c.order_noun} counts per {c.facility_noun} for {ym}."
                )
            else:
                report_name = f"Monthly {c.order_noun.title()} Breakdown by {c.facility_noun.title()} & Status ({ym})"
                expected_columns = ("facility_id", "order_state", "order_count")
                # Silently collapses statuses per warehouse (missing status in GROUP BY)
                broken_sql = (
                    f"SELECT\n"
                    f"    warehouse_id AS facility_id,\n"
                    f"    status AS order_state,\n"
                    f"    COUNT(*) AS order_count\n"
                    f"FROM {c.orders_table}\n"
                    f"WHERE transaction_date >= '{start}'\n"
                    f"  AND transaction_date < '{nxt}'\n"
                    f"GROUP BY warehouse_id\n"
                    f"ORDER BY order_count DESC, facility_id ASC, order_state ASC;\n"
                )
                fixed_sql = (
                    f"SELECT\n"
                    f"    warehouse_id AS facility_id,\n"
                    f"    status AS order_state,\n"
                    f"    COUNT(*) AS order_count\n"
                    f"FROM {c.orders_table}\n"
                    f"WHERE transaction_date >= '{start}'\n"
                    f"  AND transaction_date < '{nxt}'\n"
                    f"GROUP BY warehouse_id, status\n"
                    f"ORDER BY order_count DESC, facility_id ASC, order_state ASC;\n"
                )
                order_clause = "order_count DESC, facility_id ASC, order_state ASC"
                c1_detail = (
                    f"The status breakdown query `queries/failing_query.sql` on `{c.orders_table}` "
                    f"(`warehouse_id`, `status`, `transaction_date`) collapses all statuses into "
                    f"one row per {c.facility_noun} because a column is missing from `GROUP BY`. "
                    f"Fix `GROUP BY` so every `({c.facility_noun}, status)` pair is reported."
                )
                c2_detail = (
                    f"The `{report_name}` query (`queries/failing_query.sql`) is collapsing "
                    f"distinct {c.order_noun} statuses together into one row per {c.facility_noun} "
                    f"because its grouping clause is incomplete. Fix the grouping so each "
                    f"{c.facility_noun}-and-status combination appears on its own row."
                )
            complaint_title = f"SQL Grouping Error — {report_name}"
            complaint_body = self._format_complaint(
                clarity_level=min(clarity_level, 2),
                greenfield=False,
                query_rel_path=query_rel_path,
                reporter="BI Reporting Ops",
                report_name=report_name,
                c1_detail=c1_detail,
                c2_detail=c2_detail,
                c3_detail=c2_detail,
                expected_columns=expected_columns,
                order_clause=order_clause,
                entity_col="facility_id",
                metric_col="order_count",
            )

        else:  # simple_lookup
            broken_sql = None
            fixed_sql = None
            if variant == 0:
                report_name = f"Monthly {c.order_noun.title()} Volume Lookup ({ym})"
                expected_columns = ("facility_id", "order_count")
                lookup_sql = (
                    f"SELECT\n"
                    f"    warehouse_id AS facility_id,\n"
                    f"    COUNT(*) AS order_count\n"
                    f"FROM {c.orders_table}\n"
                    f"WHERE transaction_date >= '{start}'\n"
                    f"  AND transaction_date < '{nxt}'\n"
                    f"GROUP BY warehouse_id\n"
                    f"ORDER BY order_count DESC, facility_id ASC;\n"
                )
                order_clause = "order_count DESC, facility_id ASC"
                metric_col = "order_count"
                c1_detail = (
                    f"Quick read-only lookup: query `{c.orders_table}` (`warehouse_id`, "
                    f"`transaction_date`) for all {c.order_noun}s (across all statuses) placed "
                    f"during {ym} (`{start}` inclusive to `{nxt}` exclusive), grouped by "
                    f"`warehouse_id`. No SQL file needs to be created or modified."
                )
                c2_detail = (
                    f"Quick read-only lookup for `{report_name}`: count all {c.order_noun}s "
                    f"(across all statuses) placed during {ym} per {c.facility_noun}. "
                    f"No SQL file needs to be created or modified."
                )
                c3_detail = (
                    f"Operations needs a quick count of all {c.order_noun}s (regardless of "
                    f"status) placed during {ym} grouped by {c.facility_noun}. Identify the "
                    f"highest-volume {c.facility_noun} and its {c.order_noun} count. "
                    f"No SQL file needs to be created or modified."
                )
            else:
                report_name = f"Registered {c.customer_noun.title()} Distribution Lookup"
                expected_columns = ("facility_id", "account_count")
                lookup_sql = (
                    f"SELECT\n"
                    f"    home_warehouse_id AS facility_id,\n"
                    f"    COUNT(*) AS account_count\n"
                    f"FROM {c.users_table}\n"
                    f"GROUP BY home_warehouse_id\n"
                    f"ORDER BY account_count DESC, facility_id ASC;\n"
                )
                order_clause = "account_count DESC, facility_id ASC"
                metric_col = "account_count"
                c1_detail = (
                    f"Quick read-only lookup: query `{c.users_table}` (`home_warehouse_id`) to "
                    f"count registered {c.customer_noun}s assigned to each home {c.facility_noun}. "
                    f"No SQL file needs to be created or modified."
                )
                c2_detail = (
                    f"Quick read-only lookup for `{report_name}`: count registered "
                    f"{c.customer_noun}s assigned to each home {c.facility_noun}. "
                    f"No SQL file needs to be created or modified."
                )
                c3_detail = (
                    f"Operations needs a quick headcount of registered {c.customer_noun}s "
                    f"grouped by their assigned primary {c.facility_noun}. Identify the "
                    f"{c.facility_noun} with the most assigned {c.customer_noun}s and its count. "
                    f"No SQL file needs to be created or modified."
                )
            complaint_title = f"Read-Only Lookup — {report_name}"
            complaint_body = self._format_complaint(
                clarity_level=clarity_level,
                greenfield=False,
                query_rel_path=None,
                reporter="Operations Support",
                report_name=report_name,
                c1_detail=c1_detail,
                c2_detail=c2_detail,
                c3_detail=c3_detail,
                expected_columns=expected_columns,
                order_clause=order_clause,
                entity_col="facility_id",
                metric_col=metric_col,
            )

        # Execute reference SQL to obtain deterministic expected_rows and ground-truth metrics
        eval_sql = lookup_sql if is_lookup else fixed_sql
        assert eval_sql is not None
        expected_rows = [tuple(r) for r in conn.execute(eval_sql).fetchall()]
        if not expected_rows:
            raise RuntimeError(
                f"Reference SQL returned 0 rows for domain={self.domain_id} "
                f"bug_class={bug_class} seed={seed}"
            )

        first_row = expected_rows[0]
        affected_entity_id = str(first_row[0])
        raw_metric = first_row[-1]
        if isinstance(raw_metric, float) and raw_metric.is_integer() and bug_class in (
            "duplicate_ingestion",
            "domain_formula",
            "non_sargable_date",
            "cross_table_reconciliation",
            "missing_group_by",
            "simple_lookup",
        ):
            key_metric_value: float | int = int(raw_metric)
        elif isinstance(raw_metric, int):
            key_metric_value = raw_metric
        else:
            key_metric_value = round(float(raw_metric), 2)

        final_broken_sql = None if (is_greenfield or is_lookup) else broken_sql

        return DomainTaskContent(
            bug_class=bug_class,
            domain_id=self.domain_id,
            clarity_level=clarity_level,
            greenfield=is_greenfield,
            requires_query_fix=requires_query_fix,
            query_rel_path=query_rel_path,
            broken_sql=final_broken_sql,
            fixed_sql=fixed_sql,
            expected_columns=expected_columns,
            expected_rows=expected_rows,
            affected_entity_id=affected_entity_id,
            key_metric_value=key_metric_value,
            evidence_sql=eval_sql.strip().rstrip(";"),
            complaint_title=complaint_title,
            complaint_body=complaint_body,
            report_name=report_name,
            require_index_plan=require_index_plan,
            index_table_hint=index_table_hint,
            index_name_hint=index_name_hint,
            ground_truth_meta={
                "domain_id": self.domain_id,
                "target_ym": ym,
                "target_start": start,
                "target_next": nxt,
                "variant": variant,
                "orders_table": c.orders_table,
                "skill_name": c.skill_name,
            },
        )

    def _format_complaint(
        self,
        *,
        clarity_level: int,
        greenfield: bool,
        query_rel_path: str | None,
        reporter: str,
        report_name: str,
        c1_detail: str,
        c2_detail: str,
        c3_detail: str,
        expected_columns: tuple[str, ...],
        order_clause: str,
        entity_col: str,
        metric_col: str,
    ) -> str:
        """Render COMPLAINT.md body respecting clarity_level and greenfield contracts."""
        if clarity_level == 1:
            body_text = c1_detail
        elif clarity_level == 2:
            body_text = c2_detail
        else:
            body_text = c3_detail

        cols_str = ", ".join(f"`{col}`" for col in expected_columns)
        if query_rel_path == "queries/solution.sql":
            deliverable = (
                f"- Write a new read-only SQL query to `{query_rel_path}` from scratch "
                f"returning columns ({cols_str}) ordered by `{order_clause}`."
            )
        elif query_rel_path == "queries/failing_query.sql":
            deliverable = (
                f"- Fix `{query_rel_path}` so it returns columns ({cols_str}) "
                f"ordered by `{order_clause}`."
            )
        else:
            deliverable = (
                f"- Run a read-only lookup returning columns ({cols_str}) "
                f"ordered by `{order_clause}` (no SQL file edits required)."
            )

        header_lines = [f"**Reporter:** {reporter}"]
        if clarity_level in (1, 2):
            header_lines.append(f"**Report:** {report_name}")
            if query_rel_path:
                header_lines.append(f"**Query File:** `{query_rel_path}`")
        elif greenfield and query_rel_path:
            header_lines.append(f"**Target Output File:** `{query_rel_path}`")

        header_block = "\n".join(header_lines)
        return (
            f"{header_block}\n\n"
            f"## Issue\n"
            f"{body_text}\n\n"
            f"## Required Deliverable & Diagnosis Contract\n"
            f"{deliverable}\n"
            f"- Set `affected_entity_id` to the `{entity_col}` value from the first row "
            f"(ordered by `{order_clause}`).\n"
            f"- Set `key_metric_value` to the `{metric_col}` value from that same first row.\n"
            f"- Provide a read-only `evidence_sql` query that reproduces that row against `warehouse.db`.\n"
        )


def create_retail_domains() -> dict[str, RetailStarDomain]:
    """Instantiate the three Retail star-schema domains (retail, pharmacy, industrial)."""
    return {
        domain_id: RetailStarDomain(cfg)
        for domain_id, cfg in _RETAIL_CONFIGS.items()
    }
