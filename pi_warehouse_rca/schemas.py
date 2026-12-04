"""Strictly disjoint star-schema Domain Packs and skill definitions for Pi-Warehouse-RCA."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SkillDefinition:
    name: str
    rel_path: str
    description: str
    content: str


@dataclass(frozen=True)
class WarehouseDomainPack:
    pack_id: str
    vertical: str
    skill_name: str
    skill_path: str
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
    sla_report_name: str

    @property
    def all_tables(self) -> tuple[str, ...]:
        return (
            self.users_table,
            self.categories_table,
            self.products_table,
            self.orders_table,
            self.items_table,
            self.inventory_table,
            self.supply_table,
        )


DOMAIN_PACKS: dict[str, WarehouseDomainPack] = {
    # Pack A: Training + Validation — Retail Commerce Warehouse
    "train": WarehouseDomainPack(
        pack_id="train",
        vertical="Retail Commerce Warehouse",
        skill_name="retail-warehouse",
        skill_path=".pi/skills/retail-warehouse/SKILL.md",
        skill_description=(
            "Retail Commerce star schema, grain, net revenue, ATP inventory, "
            "supply dedup, and indexed SQL rules."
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
        sla_report_name="Retail Commerce Daily Fulfillment & Revenue SLA",
    ),
    # Pack B: Held-Out Primary Eval — Pharmacy & Medical Supply Warehouse
    "eval_heldout": WarehouseDomainPack(
        pack_id="eval_heldout",
        vertical="Pharmacy & Medical Supply Warehouse",
        skill_name="pharmacy-warehouse",
        skill_path=".pi/skills/pharmacy-warehouse/SKILL.md",
        skill_description=(
            "Pharmacy & Medical Supply star schema, grain, billing revenue, depot stock, "
            "vendor shipment dedup, and indexed SQL rules."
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
        sla_report_name="Clinical Depot Dispensing & Settlement SLA",
    ),
    # Pack C: Out-of-Distribution Multi-Table Eval — Industrial B2B Parts Warehouse
    "eval_ood": WarehouseDomainPack(
        pack_id="eval_ood",
        vertical="Industrial B2B Parts Warehouse",
        skill_name="industrial-warehouse",
        skill_path=".pi/skills/industrial-warehouse/SKILL.md",
        skill_description=(
            "Industrial B2B Parts star schema, grain, PO revenue, bin inventory, "
            "restock lot dedup, and indexed SQL rules."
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
        sla_report_name="Industrial B2B Parts Fulfillment & Margin SLA",
    ),
}


DISTRACTOR_SKILLS: tuple[SkillDefinition, ...] = (
    SkillDefinition(
        name="marketing-attribution",
        rel_path=".pi/skills/marketing-attribution/SKILL.md",
        description="Multi-touch ad attribution, UTM campaign decay weights, and paid-media ROAS formulas.",
        content="""# Marketing Attribution & Paid Media Skill

## Scope
Defines campaign touchpoint attribution for paid search, display, and affiliate channels.
This skill applies ONLY to marketing analytics tables (`fact_ad_impressions`, `fact_utm_clicks`,
`dim_campaigns`) and does NOT govern warehouse fulfillment, inventory, or ledger revenue queries.

## Attribution Rules
1. **7-Day Time-Decay Model**: Weight each qualifying click by `EXP(-0.693 * days_before_conversion / 3.5)`.
2. **ROAS Calculation**: `attributed_revenue_usd / NULLIF(ad_spend_usd, 0)`.
3. **Bot Filtering**: Exclude rows where `bot_score >= 0.85` or `utm_source = 'internal_qa'`.
4. **Conversion Window**: Only count clicks within 7 days prior to session checkout timestamp.
""",
    ),
    SkillDefinition(
        name="hr-payroll-schema",
        rel_path=".pi/skills/hr-payroll-schema/SKILL.md",
        description="HRIS employee directory, shift overtime multipliers, and bi-weekly payroll withholding rules.",
        content="""# HRIS & Payroll Schema Skill

## Scope
Defines internal workforce tables (`dim_employees`, `fact_shift_punches`, `fact_payroll_runs`)
used by People Operations and Payroll Accounting. Not applicable to customer orders or stock tables.

## Payroll Formulas
1. **Overtime Threshold**: Hours beyond 40.0 per ISO workweek are paid at `1.5x` base hourly rate.
2. **Night Shift Differential**: Add `$2.25/hr` for shifts starting between `22:00` and `05:00` local time.
3. **FICA Wage Base**: Cap OASDI employer/employee withholding at the annual statutory wage ceiling.
4. **PTO Accrual**: Accrue `0.0385` hours per regular hour worked; exclude unpaid leave codes.
""",
    ),
)


SCENARIO_TYPES: tuple[str, ...] = (
    "basket_fanout_revenue_inflation",
    "inventory_reserved_mismatch",
    "historical_vs_catalog_price_drift",
    "cancelled_returned_item_leak",
    "supply_duplicate_receipt_inflation",
    "null_promo_discount_propagation",
    "missing_index_non_sargable_scan",
    "cross_table_backorder_reconciliation",
    "simple_order_status_lookup",
    "missing_group_by_column",
)


def build_warehouse_ddl(pack: WarehouseDomainPack) -> str:
    """Generate SQLite star-schema DDL and real indexes for a domain pack."""
    return f"""
CREATE TABLE {pack.users_table} (
    user_id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL,
    segment TEXT NOT NULL,
    home_warehouse_id TEXT NOT NULL,
    created_date TEXT NOT NULL
);

CREATE TABLE {pack.categories_table} (
    category_id INTEGER PRIMARY KEY,
    category_name TEXT NOT NULL UNIQUE,
    margin_target_bps INTEGER NOT NULL
);

CREATE TABLE {pack.products_table} (
    product_id TEXT PRIMARY KEY,
    product_name TEXT NOT NULL,
    category_id INTEGER NOT NULL REFERENCES {pack.categories_table}(category_id),
    unit_price_cents INTEGER NOT NULL,
    price_updated_date TEXT NOT NULL,
    is_active INTEGER NOT NULL
);

CREATE TABLE {pack.orders_table} (
    order_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES {pack.users_table}(user_id),
    warehouse_id TEXT NOT NULL,
    transaction_date TEXT NOT NULL,
    status TEXT NOT NULL,
    promo_discount_cents INTEGER,
    shipping_cents INTEGER NOT NULL,
    currency TEXT NOT NULL
);

CREATE TABLE {pack.items_table} (
    line_id INTEGER PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES {pack.orders_table}(order_id),
    product_id TEXT NOT NULL REFERENCES {pack.products_table}(product_id),
    quantity INTEGER NOT NULL,
    unit_price_at_purchase_cents INTEGER NOT NULL,
    discount_cents INTEGER,
    item_status TEXT NOT NULL
);

CREATE TABLE {pack.inventory_table} (
    warehouse_id TEXT NOT NULL,
    product_id TEXT NOT NULL REFERENCES {pack.products_table}(product_id),
    on_hand_qty INTEGER NOT NULL,
    reserved_qty INTEGER NOT NULL,
    damaged_qty INTEGER NOT NULL,
    reorder_point INTEGER NOT NULL,
    updated_date TEXT NOT NULL,
    PRIMARY KEY (warehouse_id, product_id)
);

CREATE TABLE {pack.supply_table} (
    ingest_row_id INTEGER PRIMARY KEY AUTOINCREMENT,
    supply_ref TEXT NOT NULL,
    warehouse_id TEXT NOT NULL,
    product_id TEXT NOT NULL REFERENCES {pack.products_table}(product_id),
    vendor_id TEXT NOT NULL,
    ordered_qty INTEGER NOT NULL,
    received_qty INTEGER NOT NULL,
    receipt_status TEXT NOT NULL,
    expected_arrival_date TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);

CREATE INDEX idx_{pack.orders_table}_tx_date
    ON {pack.orders_table}(transaction_date);
CREATE INDEX idx_{pack.orders_table}_user_date
    ON {pack.orders_table}(user_id, transaction_date);
CREATE INDEX idx_{pack.orders_table}_wh_status
    ON {pack.orders_table}(warehouse_id, status);
CREATE INDEX idx_{pack.items_table}_order
    ON {pack.items_table}(order_id);
CREATE INDEX idx_{pack.items_table}_product
    ON {pack.items_table}(product_id);
CREATE INDEX idx_{pack.supply_table}_wh_prod
    ON {pack.supply_table}(warehouse_id, product_id, receipt_status);
"""


def build_domain_skill_markdown(pack: WarehouseDomainPack) -> str:
    """Build the authoritative domain warehouse SKILL.md for a domain pack."""
    return f"""# {pack.vertical} Analytics & Fulfillment Skill (`{pack.skill_name}`)

## 1. Star Schema & Table Grain
| Table | Grain | Key Columns & Relationships |
|---|---|---|
| `{pack.users_table}` | 1 row per customer/account | PK `user_id`, `segment`, `home_warehouse_id` |
| `{pack.categories_table}` | 1 row per category | PK `category_id`, UNIQUE `category_name` |
| `{pack.products_table}` | 1 row per catalog item | PK `product_id`, FK `category_id`, `unit_price_cents` (**current** catalog price only) |
| `{pack.orders_table}` | 1 row per order | PK `order_id`, FK `user_id`, `warehouse_id`, `transaction_date` (`YYYY-MM-DD`, indexed), `status`, `promo_discount_cents` (nullable, **order-level**), `shipping_cents` (**order-level**) |
| `{pack.items_table}` | 1 row per order line item | PK `line_id`, FK `order_id`, FK `product_id`, `quantity`, `unit_price_at_purchase_cents` (**historical** price), `discount_cents` (nullable, **line-level**), `item_status` |
| `{pack.inventory_table}` | 1 row per `(warehouse_id, product_id)` | PK `(warehouse_id, product_id)`, `on_hand_qty`, `reserved_qty`, `damaged_qty` |
| `{pack.supply_table}` | Raw ETL append log (may contain duplicate `supply_ref` rows) | PK `ingest_row_id`, `supply_ref`, `warehouse_id`, `product_id`, `ordered_qty`, `received_qty`, `receipt_status`, `expected_arrival_date` |

## 2. Canonical Business Formulas & SQL Rules

### A. Net Revenue & Basket Fanout Prevention
- **Qualifying Statuses**: Finance revenue metrics MUST filter to `o.status = 'completed'` AND `i.item_status = 'fulfilled'`. Exclude `cancelled`, `returned`, `pending`, `backordered`, and `failed_stockout`.
- **Historical Price Rule**: ALWAYS compute line gross using `i.quantity * i.unit_price_at_purchase_cents`. NEVER join `{pack.products_table}.unit_price_cents` for historical revenue because catalog prices change over time.
- **NULL Discount Safety**: Both `i.discount_cents` and `o.promo_discount_cents` are nullable (`NULL` means zero discount). ALWAYS wrap them in `COALESCE(..., 0)` so SQL `NULL` propagation does not drop non-discounted rows.
- **Line-Level Net Revenue**:
  `SUM(i.quantity * i.unit_price_at_purchase_cents - COALESCE(i.discount_cents, 0))`
- **Order-Level Collected Net Revenue (Fanout-Safe)**:
  `shipping_cents` and `promo_discount_cents` exist at `{pack.orders_table}` grain (1 per order). NEVER sum them after joining `{pack.items_table}` directly! Aggregate `{pack.items_table}` to `order_id` grain in a CTE/subquery first, then join `{pack.orders_table}` 1-to-1 and compute:
  `SUM(ol.line_net_cents + o.shipping_cents - COALESCE(o.promo_discount_cents, 0))`

### B. Available-to-Promise (ATP) Inventory
- True fulfillable stock is ALWAYS:
  `available_qty = on_hand_qty - reserved_qty - damaged_qty`
- Never check `on_hand_qty > 0` alone to determine if an item is available for fulfillment. An item is in stock iff `(on_hand_qty - reserved_qty - damaged_qty) > 0`.

### C. Inbound Supply Deduplication & Status
- `{pack.supply_table}` is an append-only raw ingest table that may contain duplicate rows sharing the same `supply_ref`.
- ALWAYS deduplicate by `supply_ref` keeping the row with the maximum `ingest_row_id`:
  `WHERE ingest_row_id IN (SELECT MAX(ingest_row_id) FROM {pack.supply_table} GROUP BY supply_ref)`
- **Confirmed Received Stock**: Filter deduplicated rows to `receipt_status = 'received'` and sum `received_qty`.
- **Incoming Supply (for Backorder Reconciliation)**: Filter deduplicated rows to `receipt_status IN ('in_transit', 'delayed')` and sum `(ordered_qty - received_qty)`.

### D. Backorder Shortage Reconciliation
- For backordered orders (`o.status = 'backordered'` AND `i.item_status = 'backordered'`), compute:
  - `available_qty = inv.on_hand_qty - inv.reserved_qty - inv.damaged_qty`
  - `shortage_qty = CASE WHEN i.quantity > available_qty THEN i.quantity - available_qty ELSE 0 END`
  - `incoming_qty = COALESCE(inc.incoming_qty, 0)` from deduplicated `in_transit`/`delayed` supply grouped by `(warehouse_id, product_id)`.

### E. Indexed Date Range Queries (SARGable Predicates)
- `{pack.orders_table}.transaction_date` has index `idx_{pack.orders_table}_tx_date`.
- NEVER wrap `transaction_date` in `substr(...)`, `strftime(...)`, or `LIKE` in `WHERE`.
- ALWAYS use a half-open indexed range predicate, e.g. for `2026-02`:
  `o.transaction_date >= '2026-02-01' AND o.transaction_date < '2026-03-01'`
"""


def get_workspace_skills(domain_pack: str) -> tuple[SkillDefinition, ...]:
    """Return the domain skill plus both distractor skills for a given domain pack."""
    pack = DOMAIN_PACKS[domain_pack]
    domain_skill = SkillDefinition(
        name=pack.skill_name,
        rel_path=pack.skill_path,
        description=pack.skill_description,
        content=build_domain_skill_markdown(pack),
    )
    return (domain_skill,) + DISTRACTOR_SKILLS


def verify_domain_disjointness() -> None:
    """Assert zero overlap in table names, skill names, warehouse IDs, or categories across packs."""
    seen_tables: set[str] = set()
    seen_skills: set[str] = {s.name for s in DISTRACTOR_SKILLS}
    seen_skill_paths: set[str] = {s.rel_path for s in DISTRACTOR_SKILLS}
    seen_warehouses: set[str] = set()
    seen_categories: set[str] = set()
    seen_prefixes: set[str] = set()

    for pack in DOMAIN_PACKS.values():
        table_set = set(pack.all_tables)
        assert len(table_set) == 7, f"Pack {pack.pack_id} must have 7 distinct tables"
        assert not (seen_tables & table_set), f"Overlapping tables in {pack.pack_id}: {seen_tables & table_set}"
        assert pack.skill_name not in seen_skills, f"Overlapping skill name in {pack.pack_id}: {pack.skill_name}"
        assert pack.skill_path not in seen_skill_paths, f"Overlapping skill path in {pack.pack_id}: {pack.skill_path}"

        wh_set = set(pack.warehouse_ids)
        assert not (seen_warehouses & wh_set), f"Overlapping warehouses in {pack.pack_id}: {seen_warehouses & wh_set}"

        cat_set = set(pack.categories)
        assert not (seen_categories & cat_set), f"Overlapping categories in {pack.pack_id}: {seen_categories & cat_set}"

        prefix_set = {
            pack.user_prefix,
            pack.product_prefix,
            pack.order_prefix,
            pack.supply_prefix,
            pack.vendor_prefix,
        }
        assert len(prefix_set) == 5, f"Duplicate prefixes inside {pack.pack_id}"
        assert not (seen_prefixes & prefix_set), f"Overlapping prefixes in {pack.pack_id}: {seen_prefixes & prefix_set}"

        seen_tables |= table_set
        seen_skills.add(pack.skill_name)
        seen_skill_paths.add(pack.skill_path)
        seen_warehouses |= wh_set
        seen_categories |= cat_set
        seen_prefixes |= prefix_set
