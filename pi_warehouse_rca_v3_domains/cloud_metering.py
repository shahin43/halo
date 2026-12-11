"""Training-only v3 domain: Cloud Infrastructure Metering & FinOps (8-table schema).

100% disjoint in schema and vocabulary from all v2 domains (`retail`, `pharmacy`,
`industrial`, `marketing_attribution`, `employee_benefits`, `subscription_billing`)
and from `logistics_fleet`.

8 tables:
- `dim_orgs`: tenant organizations with cost_tier and org_status
- `dim_regions`: cloud regions with geo_zone, mutable current_gpu_hour_rate, and region_status
- `dim_sku_price_history`: historical monthly unit rate by (sku_code, region_id, effective_month)
- `fact_clusters`: provisioned compute clusters per org and region
- `fact_usage_batches`: billing-window usage batch headers with nullable committed_discount_usd
- `fact_usage_items`: 1:M usage items (2-4 items per batch) by SKU & resource class
- `raw_meter_events`: append-only metering event stream with duplicates, superseding event_state, and indexed event_date
- `fact_spot_credits`: spot preemption / SLA interruption credits with credit_amount_usd & credit_status
"""

from __future__ import annotations

import random
import sqlite3
from typing import Any

from pi_warehouse_rca_v2.domains.base import (
    BUG_CLASSES,
    BaseWarehouseDomain,
    DomainTaskContent,
    SkillDoc,
    choose_month,
)

_DDL = """
CREATE TABLE dim_orgs (
    org_id TEXT PRIMARY KEY,
    org_name TEXT NOT NULL,
    cost_tier TEXT NOT NULL,
    billing_currency TEXT NOT NULL,
    org_status TEXT NOT NULL
);

CREATE TABLE dim_regions (
    region_id TEXT PRIMARY KEY,
    region_name TEXT NOT NULL,
    geo_zone TEXT NOT NULL,
    current_gpu_hour_rate REAL NOT NULL,
    region_status TEXT NOT NULL
);

CREATE TABLE dim_sku_price_history (
    sku_price_id TEXT PRIMARY KEY,
    sku_code TEXT NOT NULL,
    region_id TEXT NOT NULL REFERENCES dim_regions(region_id),
    effective_month TEXT NOT NULL,
    historical_unit_rate REAL NOT NULL
);

CREATE TABLE fact_clusters (
    cluster_id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES dim_orgs(org_id),
    region_id TEXT NOT NULL REFERENCES dim_regions(region_id),
    primary_sku TEXT NOT NULL,
    provisioned_nodes INTEGER NOT NULL,
    created_date TEXT NOT NULL,
    cluster_status TEXT NOT NULL
);

CREATE TABLE fact_usage_batches (
    batch_id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES dim_orgs(org_id),
    cluster_id TEXT NOT NULL REFERENCES fact_clusters(cluster_id),
    region_id TEXT NOT NULL REFERENCES dim_regions(region_id),
    usage_date TEXT NOT NULL,
    batch_status TEXT NOT NULL,
    gross_compute_usd REAL NOT NULL,
    committed_discount_usd REAL
);

CREATE TABLE fact_usage_items (
    item_id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL REFERENCES fact_usage_batches(batch_id),
    sku_code TEXT NOT NULL,
    resource_class TEXT NOT NULL,
    usage_units REAL NOT NULL,
    item_cost_usd REAL NOT NULL
);

CREATE TABLE raw_meter_events (
    meter_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    meter_event_id TEXT NOT NULL,
    org_id TEXT NOT NULL REFERENCES dim_orgs(org_id),
    cluster_id TEXT NOT NULL REFERENCES fact_clusters(cluster_id),
    sku_code TEXT NOT NULL,
    event_date TEXT NOT NULL,
    metered_units REAL NOT NULL,
    metered_cost_usd REAL NOT NULL,
    event_state TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);

CREATE INDEX idx_raw_meter_events_date ON raw_meter_events(event_date);

CREATE TABLE fact_spot_credits (
    credit_id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES dim_orgs(org_id),
    batch_id TEXT NOT NULL REFERENCES fact_usage_batches(batch_id),
    credit_date TEXT NOT NULL,
    credit_amount_usd REAL NOT NULL,
    credit_status TEXT NOT NULL
);
"""

_ORG_PREFIXES: tuple[str, ...] = (
    "Helix", "Tensor", "Lattice", "Aether", "Quasar", "Vortex", "Cirrus", "Pulse",
    "Nebula", "Obsidian", "Vector", "Chronos", "Photon", "Vertex", "Polaris", "Flux",
    "Cipher", "Catalyst", "Arcadia", "Hyperion", "Monolith", "Kinetix", "Boreal", "Synapse",
)
_ORG_SUFFIXES: tuple[str, ...] = (
    "AI", "Compute", "Robotics", "Genomics", "Labs", "Interactive", "Data", "Foundry",
)
_COST_TIERS: tuple[str, ...] = ("enterprise", "scaleup", "growth", "core")
_REGIONS: tuple[tuple[str, str, str, float, str], ...] = (
    ("us-east-1", "US East Virginia", "americas", 4.10, "active"),
    ("us-west-2", "US West Oregon", "americas", 3.95, "active"),
    ("eu-central-1", "EU Central Frankfurt", "emea", 4.45, "active"),
    ("eu-west-1", "EU West Dublin", "emea", 4.25, "active"),
    ("ap-south-1", "AP South Mumbai", "apac", 3.80, "active"),
    ("ap-northeast-1", "AP Northeast Tokyo Legacy", "apac", 4.65, "draining"),
)
_SKUS: tuple[tuple[str, str, float], ...] = (
    ("GPU-H100", "accelerator", 3.85),
    ("GPU-A100", "accelerator", 2.30),
    ("CPU-C7G", "compute_core", 0.42),
    ("MEM-R7I", "compute_core", 0.58),
    ("STOR-NVME", "block_io", 0.24),
    ("NET-EGRESS", "inter_az_egress", 0.16),
)


def _shift_month(ym: str, delta: int) -> str:
    year, month = (int(x) for x in ym.split("-"))
    total = year * 12 + (month - 1) + delta
    ny, nm = divmod(total, 12)
    return f"{ny:04d}-{nm + 1:02d}"


def _month_bounds(ym: str) -> tuple[str, str, str]:
    start = f"{ym}-01"
    nxt = f"{_shift_month(ym, 1)}-01"
    return ym, start, nxt


def _rand_date_in_month(rng: random.Random, ym: str) -> str:
    return f"{ym}-{rng.randint(1, 28):02d}"


def _skill_markdown() -> str:
    return """---
name: cloud-metering
description: "Cloud infrastructure metering & FinOps rules: production org/region/batch status filters, usage-batch-to-item 1:M fan-out prevention, nullable committed discount handling, append-only meter event deduplication, historical SKU pricing, net metered compute spend formula, and spot credit reconciliation."
---

# Cloud Infrastructure Metering & FinOps Rules (`cloud-metering`)

Use these authoritative Cloud FinOps & Metering warehouse definitions whenever
building, auditing, or fixing cloud usage, spend, or credit queries.

## 1. Organization, Region & Batch Eligibility Filters
- **Production orgs only**: Executive compute spend, metered usage, and FinOps reconciliation
  reports include only `dim_orgs.org_status = 'production'`. Exclude `'sandbox'` and
  `'decommissioned'` orgs.
- **Active regions only**: Active usage-batch spend and committed-discount rollups include only
  `dim_regions.region_status = 'active'`. Exclude `'draining'` regions.
- **Valid usage batches**: Include only `fact_usage_batches.batch_status IN ('finalized', 'provisional')`
  within the reporting month (`usage_date >= '<month_start>' AND usage_date < '<next_month_start>'`).
  Exclude `'aborted'` and `'replayed'` batches.

## 2. Usage Batch Header vs. Item 1:M Fan-Out Rule
- `fact_usage_batches` is at usage-batch header grain (`gross_compute_usd`,
  `committed_discount_usd`), while `fact_usage_items` has 2–4 SKU/resource-class rows per batch.
- **NEVER** sum `fact_usage_batches.gross_compute_usd` or `committed_discount_usd` directly
  after joining `fact_usage_items`. Pre-aggregate item counts or item metrics by `batch_id`
  in a CTE/subquery before joining back to `fact_usage_batches`.

## 3. Nullable Committed-Use Discounts (`committed_discount_usd`)
- `fact_usage_batches.committed_discount_usd` is `NULL` whenever an organization has no
  committed-use discount applied to that batch.
- **Net Batch Spend USD** per valid batch is strictly:
  `gross_compute_usd - COALESCE(committed_discount_usd, 0.0)`
  Never compute `gross_compute_usd - committed_discount_usd` without `COALESCE(..., 0.0)`,
  as SQL `NULL` arithmetic silently drops undiscounted batches from `SUM(...)`.

## 4. Append-Only Meter Events Deduplication (`raw_meter_events`)
- `raw_meter_events` is an append-only metering ingestion log containing duplicate and
  superseding rows for the same `meter_event_id` (including state transitions such as
  `'accepted'` -> `'voided'` and identical timestamps with corrected metered cost).
- **Canonical dedup rule**: Deduplicate by `meter_event_id` **before** filtering
  `event_state` or aggregating:
  ```sql
  ROW_NUMBER() OVER (PARTITION BY meter_event_id ORDER BY ingested_at DESC, meter_seq DESC) = 1
  ```
- **Accepted meter events**: Keep only deduplicated rows (`rn = 1`) with
  `event_state = 'accepted'` and `event_date >= '<month_start>' AND event_date < '<next_month_start>'`.
  Exclude `'pending'`, `'rejected'`, and `'voided'`.

## 5. Historical SKU Pricing (`dim_sku_price_history`)
- `dim_regions.current_gpu_hour_rate` is a mutable current list rate and MUST NOT be used
  for historical monthly compute costing.
- Historical SKU-priced usage cost for reporting month `YYYY-MM` MUST join
  `dim_sku_price_history` on `(sku_code, region_id, effective_month = 'YYYY-MM')` and
  multiply `usage_units * historical_unit_rate`.

## 6. Net Metered Compute Spend Formula (`net_metered_compute_usd`)
For reporting month `YYYY-MM` (`[month_start, next_month_start)`) and production orgs
(`dim_orgs.org_status = 'production'`) with positive `accepted_metered_usd`, aggregate each
fact stream in its own independent CTE before combining by `org_id`:
1. `accepted_metered_usd`: Deduplicate `raw_meter_events` by `meter_event_id`
   (`ORDER BY ingested_at DESC, meter_seq DESC`), keep `rn = 1 AND event_state = 'accepted'`
   with `event_date >= start AND event_date < next_start`, and sum `metered_cost_usd` per `org_id`.
2. `applied_spot_credits_usd`: Aggregate `fact_spot_credits` with `credit_status = 'applied'`
   and `credit_date >= start AND credit_date < next_start`, summing `credit_amount_usd` per `org_id`.
   Exclude `'pending'` and `'expired'` credits.
3. `committed_discounts_usd`: Aggregate `fact_usage_batches b` joined to `dim_regions r` on
   `r.region_id = b.region_id` with `r.region_status = 'active'`,
   `b.batch_status IN ('finalized', 'provisional')`, and `b.usage_date >= start AND b.usage_date < next_start`,
   summing `COALESCE(b.committed_discount_usd, 0.0)` per `b.org_id`.
4. `net_metered_compute_usd = ROUND(COALESCE(accepted_metered_usd, 0.0) - COALESCE(applied_spot_credits_usd, 0.0) - COALESCE(committed_discounts_usd, 0.0), 2)`.

## 7. Batch Spend vs. Net Metered Reconciliation (`metering_variance_usd`)
For reporting month `YYYY-MM` and production orgs (`dim_orgs.org_status = 'production'`)
with positive `net_batch_spend_usd`:
- `net_batch_spend_usd`: Valid active-region batches (`r.region_status = 'active'`,
  `b.batch_status IN ('finalized', 'provisional')`, `b.usage_date` in month) summed as
  `b.gross_compute_usd - COALESCE(b.committed_discount_usd, 0.0)` per `org_id`.
- `net_metered_after_credits_usd`: Deduplicated `'accepted'` `raw_meter_events` (`event_date`
  in month) minus `'applied'` `fact_spot_credits` (`credit_date` in month), each aggregated
  independently per `org_id`.
- `metering_variance_usd = ROUND(net_batch_spend_usd - net_metered_after_credits_usd, 2)`.

## 8. Rounding & Ranking Convention
- Round all USD outputs to 2 decimal places (`ROUND(..., 2)`).
- Order ranking reports by primary USD metric `DESC`, tie-broken by entity ID `ASC`.
"""


class CloudMeteringDomain(BaseWarehouseDomain):
    """Training-only v3 domain for Cloud Infrastructure Metering & FinOps (8 tables)."""

    domain_id = "cloud_metering"
    vertical = "cloud_infrastructure_finops"
    skill_name = "cloud-metering"
    skill_description = (
        "Cloud infrastructure metering & FinOps rules: production org/region/batch status filters, "
        "usage-batch-to-item 1:M fan-out prevention, nullable committed discount handling, "
        "append-only meter event deduplication, historical SKU pricing, net metered compute "
        "spend formula, and spot credit reconciliation."
    )

    def build_skill_doc(self) -> SkillDoc:
        return SkillDoc(
            name=self.skill_name,
            rel_path=f".pi/skills/{self.skill_name}/SKILL.md",
            description=self.skill_description,
            content=_skill_markdown(),
        )

    def populate_db(
        self,
        conn: sqlite3.Connection,
        *,
        seed: int,
        bug_class: str,
        target_ym: str | None = None,
    ) -> dict[str, Any]:
        if bug_class not in BUG_CLASSES:
            raise ValueError(f"Unknown bug_class '{bug_class}'")

        rng = random.Random(seed * 10037 + 61613)
        if target_ym is None:
            ym, target_start, target_next = choose_month(rng)
        else:
            ym, target_start, target_next = _month_bounds(target_ym)

        prev2_ym = _shift_month(ym, -2)
        prev_ym = _shift_month(ym, -1)
        next_ym = _shift_month(ym, 1)
        all_months = (prev2_ym, prev_ym, ym, next_ym)

        conn.executescript(_DDL)

        # 1. dim_orgs (24 orgs: 18 production, 4 sandbox, 2 decommissioned)
        org_rows: list[tuple[str, str, str, str, str]] = []
        prod_orgs: list[str] = []
        nonprod_orgs: list[str] = []
        org_status_map: dict[str, str] = {}
        prefixes = list(_ORG_PREFIXES)
        rng.shuffle(prefixes)
        for idx in range(1, 25):
            oid = f"ORG-{idx:04d}"
            tier = _COST_TIERS[(idx - 1) % len(_COST_TIERS)]
            if idx <= 18:
                status = "production"
                prod_orgs.append(oid)
            elif idx <= 22:
                status = "sandbox"
                nonprod_orgs.append(oid)
            else:
                status = "decommissioned"
                nonprod_orgs.append(oid)
            oname = f"{prefixes[idx - 1]} {rng.choice(_ORG_SUFFIXES)}"
            org_rows.append((oid, oname, tier, "USD", status))
            org_status_map[oid] = status
        conn.executemany("INSERT INTO dim_orgs VALUES (?, ?, ?, ?, ?)", org_rows)

        # 2. dim_regions (6 regions: 5 active, 1 draining) & 3. dim_sku_price_history
        active_regions: list[str] = []
        draining_regions: list[str] = []
        region_status_map: dict[str, str] = {}
        sku_hist_rates: dict[tuple[str, str, str], float] = {}
        sp_counter = 1
        target_reg_idx = rng.randrange(5)

        for r_idx, (rid, rname, geo, base_gpu_rate, rstatus) in enumerate(_REGIONS):
            region_status_map[rid] = rstatus
            if rstatus == "active":
                active_regions.append(rid)
            else:
                draining_regions.append(rid)

            reg_jitter = rng.uniform(0.93, 1.07)
            ym_gpu_rate = round(base_gpu_rate * reg_jitter, 2)
            if bug_class == "historical_vs_current" and r_idx == target_reg_idx:
                cur_gpu_rate = round(ym_gpu_rate * rng.uniform(1.38, 1.56), 2)
            else:
                cur_gpu_rate = round(ym_gpu_rate * rng.uniform(1.15, 1.28), 2)

            conn.execute(
                "INSERT INTO dim_regions VALUES (?, ?, ?, ?, ?)",
                (rid, rname, geo, cur_gpu_rate, rstatus),
            )

            reg_scale = ym_gpu_rate / 4.0
            for sku_code, _rclass, sku_base in _SKUS:
                ym_sku_rate = round(sku_base * reg_scale * rng.uniform(0.95, 1.05), 3)
                for m_offset, m_ym in enumerate(all_months):
                    if m_ym == ym:
                        m_rate = ym_sku_rate
                    elif m_offset < 2:
                        m_rate = round(ym_sku_rate * rng.uniform(0.90, 0.98), 3)
                    else:
                        m_rate = round(ym_sku_rate * rng.uniform(1.06, 1.15), 3)
                    sku_hist_rates[(sku_code, rid, m_ym)] = m_rate
                    conn.execute(
                        "INSERT INTO dim_sku_price_history VALUES (?, ?, ?, ?, ?)",
                        (f"SP-{sp_counter:04d}", sku_code, rid, m_ym, m_rate),
                    )
                    sp_counter += 1

        # 4. fact_clusters (36 clusters: every org has active-region cluster + some draining-region)
        clusters_by_org: dict[str, list[dict[str, Any]]] = {oid: [] for oid in prod_orgs + nonprod_orgs}
        cl_counter = 1
        for i, oid in enumerate(prod_orgs + nonprod_orgs):
            # Primary active-region cluster
            rid1 = active_regions[i % len(active_regions)]
            cid1 = f"CLS-{cl_counter:04d}"
            cl_counter += 1
            sku1 = _SKUS[i % 2][0]  # GPU-H100 or GPU-A100
            nodes1 = rng.randint(8, 64)
            cdate1 = _rand_date_in_month(rng, prev2_ym)
            c1 = {"cluster_id": cid1, "org_id": oid, "region_id": rid1, "primary_sku": sku1}
            clusters_by_org[oid].append(c1)
            conn.execute(
                "INSERT INTO fact_clusters VALUES (?, ?, ?, ?, ?, ?, ?)",
                (cid1, oid, rid1, sku1, nodes1, cdate1, "running"),
            )
            # Secondary cluster (draining region for first 12 orgs, another active region otherwise)
            if i < 12:
                rid2 = draining_regions[0]
                cstat2 = "running"
            else:
                rid2 = active_regions[(i + 2) % len(active_regions)]
                cstat2 = "stopped" if i % 2 == 0 else "running"
            cid2 = f"CLS-{cl_counter:04d}"
            cl_counter += 1
            sku2 = _SKUS[(i + 2) % len(_SKUS)][0]
            nodes2 = rng.randint(4, 32)
            cdate2 = _rand_date_in_month(rng, prev_ym)
            c2 = {"cluster_id": cid2, "org_id": oid, "region_id": rid2, "primary_sku": sku2}
            clusters_by_org[oid].append(c2)
            conn.execute(
                "INSERT INTO fact_clusters VALUES (?, ?, ?, ?, ?, ?, ?)",
                (cid2, oid, rid2, sku2, nodes2, cdate2, cstat2),
            )

        # 5. fact_usage_batches & 6. fact_usage_items (1:M fan-out, nullable committed_discount_usd)
        batches: list[dict[str, Any]] = []
        bat_counter = 1
        itm_counter = 1

        def _create_batch(
            cl: dict[str, Any],
            m_ym: str,
            b_status: str,
            *,
            force_null_discount: bool | None = None,
            min_items: int = 2,
        ) -> dict[str, Any]:
            nonlocal bat_counter, itm_counter
            bid = f"BAT-{bat_counter:05d}"
            bat_counter += 1
            udate = _rand_date_in_month(rng, m_ym)
            n_items = rng.randint(min_items, 4)

            item_rows: list[tuple[str, str, str, str, float, float]] = []
            gross_compute = 0.0
            for j in range(n_items):
                iid = f"ITM-{itm_counter:06d}"
                itm_counter += 1
                sku_code, rclass, _ = _SKUS[(bat_counter + j) % len(_SKUS)]
                units = round(rng.uniform(40.0, 420.0), 2)
                rate = sku_hist_rates[(sku_code, cl["region_id"], m_ym)]
                icost = round(units * rate, 2)
                gross_compute += icost
                item_rows.append((iid, bid, sku_code, rclass, units, icost))
            gross_compute = round(gross_compute, 2)

            if force_null_discount is True:
                cdisc: float | None = None
            elif force_null_discount is False:
                cdisc = round(min(gross_compute * rng.uniform(0.06, 0.16), 220.0), 2)
            else:
                cdisc = None if rng.random() < 0.55 else round(min(gross_compute * rng.uniform(0.05, 0.15), 220.0), 2)

            conn.execute(
                "INSERT INTO fact_usage_batches VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (bid, cl["org_id"], cl["cluster_id"], cl["region_id"], udate, b_status, gross_compute, cdisc),
            )
            conn.executemany(
                "INSERT INTO fact_usage_items VALUES (?, ?, ?, ?, ?, ?)",
                item_rows,
            )
            rec = {
                "batch_id": bid,
                "org_id": cl["org_id"],
                "org_status": org_status_map[cl["org_id"]],
                "cluster_id": cl["cluster_id"],
                "region_id": cl["region_id"],
                "region_status": region_status_map[cl["region_id"]],
                "usage_date": udate,
                "usage_month": m_ym,
                "batch_status": b_status,
                "gross_compute_usd": gross_compute,
                "committed_discount_usd": cdisc,
                "item_count": n_items,
            }
            batches.append(rec)
            return rec

        # Surrounding months
        for m_ym in (prev2_ym, prev_ym, next_ym):
            for oid in prod_orgs + nonprod_orgs:
                cl = clusters_by_org[oid][0]
                if rng.random() < 0.78:
                    st = rng.choices(("finalized", "provisional", "aborted", "replayed"), weights=(58, 22, 10, 10))[0]
                    _create_batch(cl, m_ym, st, min_items=2)

        # Target month ym: rich deterministic coverage for every bug class!
        for idx, oid in enumerate(prod_orgs):
            cl_active = clusters_by_org[oid][0]
            # 2 valid batches with explicit NULL & non-NULL committed_discount_usd
            _create_batch(cl_active, ym, "finalized", force_null_discount=True, min_items=2)
            _create_batch(cl_active, ym, "provisional", force_null_discount=False, min_items=2)
            if idx % 2 == 0:
                _create_batch(cl_active, ym, "finalized", force_null_discount=False, min_items=2)
            # Leak batches: aborted & replayed
            _create_batch(cl_active, ym, "aborted", force_null_discount=False, min_items=2)
            _create_batch(cl_active, ym, "replayed", force_null_discount=False, min_items=2)
            # Draining-region finalized batch (for orgs that have a draining-region cluster)
            cl_second = clusters_by_org[oid][1]
            if region_status_map[cl_second["region_id"]] == "draining":
                _create_batch(cl_second, ym, "finalized", force_null_discount=False, min_items=2)

        # Non-production orgs (sandbox / decommissioned) also have finalized active-region batches in ym
        for oid in nonprod_orgs:
            cl_active = clusters_by_org[oid][0]
            _create_batch(cl_active, ym, "finalized", force_null_discount=False, min_items=2)
            _create_batch(cl_active, ym, "provisional", force_null_discount=True, min_items=2)

        # 7. raw_meter_events (append-only, duplicates, superseding event_state, indexed event_date)
        mtr_counter = 1

        def _ingest_meter(
            mid: str,
            oid: str,
            cid: str,
            sku: str,
            edate: str,
            units: float,
            cost: float,
            state: str,
            ingested_at: str,
        ) -> None:
            conn.execute(
                "INSERT INTO raw_meter_events "
                "(meter_event_id, org_id, cluster_id, sku_code, event_date, metered_units, metered_cost_usd, event_state, ingested_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (mid, oid, cid, sku, edate, units, cost, state, ingested_at),
            )

        for idx, bat in enumerate(batches):
            m_ym = bat["usage_month"]
            n_ev = 3 if (m_ym == ym and bat["org_status"] == "production" and bat["batch_status"] in ("finalized", "provisional")) else 1
            for e_part in range(n_ev):
                mid = f"MTR-{mtr_counter:05d}"
                mtr_counter += 1
                edate = _rand_date_in_month(rng, m_ym)
                sku = _SKUS[(mtr_counter + e_part) % len(_SKUS)][0]
                units = round(rng.uniform(50.0, 380.0), 2)
                # Ensure accepted metered spend per prod org comfortably exceeds discounts + spot credits
                cost = round(max(bat["gross_compute_usd"] * rng.uniform(0.45, 0.72), 180.0), 2)

                # For target month first event of each valid batch, ensure clean accepted or dedup-accepted
                if m_ym == ym and e_part == 0 and bat["batch_status"] in ("finalized", "provisional"):
                    pattern = (mtr_counter + idx) % 4
                    if pattern == 0:
                        # Duplicate accepted webhook (latest ingested_at wins)
                        _ingest_meter(mid, bat["org_id"], bat["cluster_id"], sku, edate, units, round(cost * 0.90, 2), "pending", f"{edate}T08:00:00Z")
                        _ingest_meter(mid, bat["org_id"], bat["cluster_id"], sku, edate, units, cost, "accepted", f"{edate}T10:15:00Z")
                        _ingest_meter(mid, bat["org_id"], bat["cluster_id"], sku, edate, units, cost, "accepted", f"{edate}T12:00:00Z")
                    elif pattern == 1:
                        # Tie on ingested_at broken by max(meter_seq) with corrected cost!
                        ts = f"{edate}T14:30:00Z"
                        _ingest_meter(mid, bat["org_id"], bat["cluster_id"], sku, edate, units, round(cost * 0.82, 2), "accepted", ts)
                        _ingest_meter(mid, bat["org_id"], bat["cluster_id"], sku, edate, units, cost, "accepted", ts)
                    else:
                        _ingest_meter(mid, bat["org_id"], bat["cluster_id"], sku, edate, units, cost, "accepted", f"{edate}T09:30:00Z")
                else:
                    pattern = (mtr_counter + idx) % 7
                    if pattern == 0:
                        # Accepted then superseded by voided! (Tests dedup-BEFORE-filter!)
                        _ingest_meter(mid, bat["org_id"], bat["cluster_id"], sku, edate, units, cost, "accepted", f"{edate}T09:00:00Z")
                        _ingest_meter(mid, bat["org_id"], bat["cluster_id"], sku, edate, units, cost, "voided", f"{edate}T16:15:00Z")
                    elif pattern == 1:
                        _ingest_meter(mid, bat["org_id"], bat["cluster_id"], sku, edate, units, cost, "pending", f"{edate}T10:00:00Z")
                    elif pattern == 2:
                        _ingest_meter(mid, bat["org_id"], bat["cluster_id"], sku, edate, units, cost, "rejected", f"{edate}T11:20:00Z")
                    elif pattern == 3:
                        _ingest_meter(mid, bat["org_id"], bat["cluster_id"], sku, edate, units, cost, "accepted", f"{edate}T10:00:00Z")
                        _ingest_meter(mid, bat["org_id"], bat["cluster_id"], sku, edate, units, cost, "accepted", f"{edate}T13:10:00Z")
                    else:
                        _ingest_meter(mid, bat["org_id"], bat["cluster_id"], sku, edate, units, cost, "accepted", f"{edate}T10:45:00Z")

        # 8. fact_spot_credits (applied, pending, expired; guarantee >=2 applied + non-applied per prod org in ym)
        crd_counter = 1
        ym_valid_batches_by_org: dict[str, list[dict[str, Any]]] = {oid: [] for oid in prod_orgs}
        for bat in batches:
            if (
                bat["usage_month"] == ym
                and bat["org_status"] == "production"
                and bat["region_status"] == "active"
                and bat["batch_status"] in ("finalized", "provisional")
            ):
                ym_valid_batches_by_org[bat["org_id"]].append(bat)

        for oid, obats in ym_valid_batches_by_org.items():
            b0 = obats[0]
            # Two applied spot credits on b0 (tests M:N independence vs fact_usage_batches/items!)
            for _ in range(2):
                cid_str = f"CRD-{crd_counter:05d}"
                crd_counter += 1
                cdate = _rand_date_in_month(rng, ym)
                camt = round(min(b0["gross_compute_usd"] * rng.uniform(0.03, 0.08), 85.0), 2)
                conn.execute(
                    "INSERT INTO fact_spot_credits VALUES (?, ?, ?, ?, ?, ?)",
                    (cid_str, oid, b0["batch_id"], cdate, camt, "applied"),
                )
            # Non-applied credits (pending / expired) on b1
            b1 = obats[1] if len(obats) > 1 else b0
            for bad_st in ("pending", "expired"):
                cid_str = f"CRD-{crd_counter:05d}"
                crd_counter += 1
                cdate = _rand_date_in_month(rng, ym)
                camt = round(rng.uniform(35.0, 140.0), 2)
                conn.execute(
                    "INSERT INTO fact_spot_credits VALUES (?, ?, ?, ?, ?, ?)",
                    (cid_str, oid, b1["batch_id"], cdate, camt, bad_st),
                )

        # Surrounding-month credits
        for idx, bat in enumerate(batches):
            if bat["usage_month"] != ym and idx % 3 == 0:
                cid_str = f"CRD-{crd_counter:05d}"
                crd_counter += 1
                cdate = _rand_date_in_month(rng, bat["usage_month"])
                st = ("applied", "pending", "expired")[idx % 3]
                camt = round(rng.uniform(25.0, 120.0), 2)
                conn.execute(
                    "INSERT INTO fact_spot_credits VALUES (?, ?, ?, ?, ?, ?)",
                    (cid_str, bat["org_id"], bat["batch_id"], cdate, camt, st),
                )

        conn.commit()

        # Select deterministic lookup / group-by metadata targets
        ym_prod_batches = [
            b for b in batches if b["usage_month"] == ym and b["org_status"] == "production"
        ]
        lookup_bat = ym_prod_batches[rng.randrange(len(ym_prod_batches))]
        target_cost_tier = _COST_TIERS[rng.randrange(len(_COST_TIERS))]

        return {
            "target_ym": ym,
            "target_start": target_start,
            "target_next": target_next,
            "lookup_batch_id": lookup_bat["batch_id"],
            "lookup_org_id": lookup_bat["org_id"],
            "lookup_batch_status": lookup_bat["batch_status"],
            "lookup_item_count": lookup_bat["item_count"],
            "target_cost_tier": target_cost_tier,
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
        if bug_class not in BUG_CLASSES:
            raise ValueError(f"Unknown bug_class '{bug_class}'")

        ym = str(meta["target_ym"])
        start = str(meta["target_start"])
        nxt = str(meta["target_next"])
        variant = seed % 3

        require_index_plan = False
        index_table_hint: str | None = None
        index_name_hint: str | None = None

        if bug_class == "join_fanout":
            report_name = f"Monthly Production Org Net Compute Spend & Item Volume ({ym})"
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    o.org_id,\n"
                    f"    o.org_name,\n"
                    f"    COUNT(i.item_id) AS usage_item_count,\n"
                    f"    ROUND(SUM(b.gross_compute_usd - COALESCE(b.committed_discount_usd, 0.0)), 2) AS net_batch_spend_usd\n"
                    f"FROM fact_usage_batches b\n"
                    f"JOIN dim_orgs o ON o.org_id = b.org_id\n"
                    f"JOIN dim_regions r ON r.region_id = b.region_id\n"
                    f"JOIN fact_usage_items i ON i.batch_id = b.batch_id\n"
                    f"WHERE o.org_status = 'production'\n"
                    f"  AND r.region_status = 'active'\n"
                    f"  AND b.batch_status IN ('finalized', 'provisional')\n"
                    f"  AND b.usage_date >= '{start}'\n"
                    f"  AND b.usage_date < '{nxt}'\n"
                    f"GROUP BY o.org_id, o.org_name\n"
                    f"ORDER BY net_batch_spend_usd DESC, o.org_id ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"WITH valid_batches AS (\n"
                    f"    SELECT b.batch_id, b.org_id, b.region_id, b.gross_compute_usd, b.committed_discount_usd\n"
                    f"    FROM fact_usage_batches b\n"
                    f"    WHERE b.batch_status IN ('finalized', 'provisional')\n"
                    f"      AND b.usage_date >= '{start}'\n"
                    f"      AND b.usage_date < '{nxt}'\n"
                    f")\n"
                    f"SELECT\n"
                    f"    o.org_id,\n"
                    f"    o.org_name,\n"
                    f"    COUNT(ui.item_id) AS usage_item_count,\n"
                    f"    ROUND(SUM(vb.gross_compute_usd - COALESCE(vb.committed_discount_usd, 0.0)), 2) AS net_batch_spend_usd\n"
                    f"FROM valid_batches vb\n"
                    f"INNER JOIN dim_orgs o ON o.org_id = vb.org_id\n"
                    f"INNER JOIN dim_regions r ON r.region_id = vb.region_id\n"
                    f"INNER JOIN fact_usage_items ui ON ui.batch_id = vb.batch_id\n"
                    f"WHERE o.org_status = 'production'\n"
                    f"  AND r.region_status = 'active'\n"
                    f"GROUP BY o.org_id, o.org_name\n"
                    f"ORDER BY net_batch_spend_usd DESC, o.org_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"SELECT\n"
                    f"    org.org_id,\n"
                    f"    org.org_name,\n"
                    f"    COUNT(it.item_id) AS usage_item_count,\n"
                    f"    ROUND(SUM(bat.gross_compute_usd - COALESCE(bat.committed_discount_usd, 0.0)), 2) AS net_batch_spend_usd\n"
                    f"FROM dim_orgs org\n"
                    f"JOIN fact_usage_batches bat ON bat.org_id = org.org_id\n"
                    f"JOIN dim_regions reg ON reg.region_id = bat.region_id\n"
                    f"LEFT JOIN fact_usage_items it ON it.batch_id = bat.batch_id\n"
                    f"WHERE org.org_status = 'production'\n"
                    f"  AND reg.region_status = 'active'\n"
                    f"  AND bat.batch_status IN ('finalized', 'provisional')\n"
                    f"  AND bat.usage_date >= '{start}'\n"
                    f"  AND bat.usage_date < '{nxt}'\n"
                    f"GROUP BY org.org_id, org.org_name\n"
                    f"ORDER BY net_batch_spend_usd DESC, org.org_id ASC;\n"
                )

            fixed_sql = (
                f"WITH item_counts AS (\n"
                f"    SELECT batch_id, COUNT(*) AS batch_item_count\n"
                f"    FROM fact_usage_items\n"
                f"    GROUP BY batch_id\n"
                f")\n"
                f"SELECT\n"
                f"    o.org_id,\n"
                f"    o.org_name,\n"
                f"    SUM(COALESCE(ic.batch_item_count, 0)) AS usage_item_count,\n"
                f"    ROUND(SUM(b.gross_compute_usd - COALESCE(b.committed_discount_usd, 0.0)), 2) AS net_batch_spend_usd\n"
                f"FROM fact_usage_batches b\n"
                f"JOIN dim_orgs o ON o.org_id = b.org_id\n"
                f"JOIN dim_regions r ON r.region_id = b.region_id\n"
                f"LEFT JOIN item_counts ic ON ic.batch_id = b.batch_id\n"
                f"WHERE o.org_status = 'production'\n"
                f"  AND r.region_status = 'active'\n"
                f"  AND b.batch_status IN ('finalized', 'provisional')\n"
                f"  AND b.usage_date >= '{start}'\n"
                f"  AND b.usage_date < '{nxt}'\n"
                f"GROUP BY o.org_id, o.org_name\n"
                f"ORDER BY net_batch_spend_usd DESC, o.org_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][3])
            evidence_sql = (
                f"SELECT b.org_id, "
                f"ROUND(SUM(b.gross_compute_usd - COALESCE(b.committed_discount_usd, 0.0)), 2) AS net_batch_spend_usd "
                f"FROM fact_usage_batches b "
                f"JOIN dim_orgs o ON o.org_id = b.org_id "
                f"JOIN dim_regions r ON r.region_id = b.region_id "
                f"WHERE b.org_id = '{top_entity}' AND o.org_status = 'production' "
                f"AND r.region_status = 'active' AND b.batch_status IN ('finalized', 'provisional') "
                f"AND b.usage_date >= '{start}' AND b.usage_date < '{nxt}' "
                f"GROUP BY b.org_id"
            )
            title = f"Inflated Org Compute Spend Totals in {report_name}"
            body = self._render_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="net_batch_spend_usd DESC, org_id ASC",
                detailed_text=(
                    f"Cloud FinOps noticed that `queries/failing_query.sql` reports `net_batch_spend_usd` "
                    f"for `{ym}` at 2x–4x the actual usage batch totals. The query joins `fact_usage_batches` "
                    f"(`gross_compute_usd`, `committed_discount_usd`) directly to `fact_usage_items` before summing.\n\n"
                    f"Fix the fan-out bug for `{ym}` while keeping `usage_item_count` accurate per production org, "
                    f"and report the top org's `org_id` (`affected_entity_id`) and true `net_batch_spend_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) severely inflates org compute spend "
                    f"for `{ym}` whenever multi-SKU usage batches are included.\n\n"
                    f"Diagnose and fix the query per cloud metering rules, then report the top org's `org_id` "
                    f"(`affected_entity_id`) and corrected `net_batch_spend_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"FinOps analysts flagged that our `{ym}` production org compute spend totals look two "
                    f"to four times larger than raw cloud invoices for clusters running multiple resource SKUs.\n\n"
                    f"Deliver the accurate `{ym}` production-org usage item count and net batch spend leaderboard, "
                    f"and report the top org (`affected_entity_id` = `org_id`) and its true `net_batch_spend_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "status_leak":
            report_name = f"Monthly Active Production Compute Spend by Org ({ym})"
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    o.org_id,\n"
                    f"    o.org_name,\n"
                    f"    COUNT(b.batch_id) AS valid_batches,\n"
                    f"    ROUND(SUM(b.gross_compute_usd - COALESCE(b.committed_discount_usd, 0.0)), 2) AS net_batch_spend_usd\n"
                    f"FROM fact_usage_batches b\n"
                    f"JOIN dim_orgs o ON o.org_id = b.org_id\n"
                    f"JOIN dim_regions r ON r.region_id = b.region_id\n"
                    f"WHERE b.batch_status != 'aborted'\n"
                    f"  AND b.usage_date >= '{start}'\n"
                    f"  AND b.usage_date < '{nxt}'\n"
                    f"GROUP BY o.org_id, o.org_name\n"
                    f"ORDER BY net_batch_spend_usd DESC, o.org_id ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"SELECT\n"
                    f"    o.org_id,\n"
                    f"    o.org_name,\n"
                    f"    COUNT(b.batch_id) AS valid_batches,\n"
                    f"    ROUND(SUM(b.gross_compute_usd - COALESCE(b.committed_discount_usd, 0.0)), 2) AS net_batch_spend_usd\n"
                    f"FROM fact_usage_batches b\n"
                    f"JOIN dim_orgs o ON o.org_id = b.org_id\n"
                    f"WHERE o.org_status = 'production'\n"
                    f"  AND b.batch_status IN ('finalized', 'provisional', 'replayed')\n"
                    f"  AND b.usage_date >= '{start}'\n"
                    f"  AND b.usage_date < '{nxt}'\n"
                    f"GROUP BY o.org_id, o.org_name\n"
                    f"ORDER BY net_batch_spend_usd DESC, o.org_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"SELECT\n"
                    f"    o.org_id,\n"
                    f"    o.org_name,\n"
                    f"    COUNT(b.batch_id) AS valid_batches,\n"
                    f"    ROUND(SUM(b.gross_compute_usd - COALESCE(b.committed_discount_usd, 0.0)), 2) AS net_batch_spend_usd\n"
                    f"FROM fact_usage_batches b\n"
                    f"JOIN dim_orgs o ON o.org_id = b.org_id\n"
                    f"JOIN dim_regions r ON r.region_id = b.region_id\n"
                    f"WHERE o.org_status IN ('production', 'sandbox')\n"
                    f"  AND b.batch_status IN ('finalized', 'provisional')\n"
                    f"  AND b.usage_date >= '{start}'\n"
                    f"  AND b.usage_date < '{nxt}'\n"
                    f"GROUP BY o.org_id, o.org_name\n"
                    f"ORDER BY net_batch_spend_usd DESC, o.org_id ASC;\n"
                )

            fixed_sql = (
                f"SELECT\n"
                f"    o.org_id,\n"
                f"    o.org_name,\n"
                f"    COUNT(b.batch_id) AS valid_batches,\n"
                f"    ROUND(SUM(b.gross_compute_usd - COALESCE(b.committed_discount_usd, 0.0)), 2) AS net_batch_spend_usd\n"
                f"FROM fact_usage_batches b\n"
                f"JOIN dim_orgs o ON o.org_id = b.org_id\n"
                f"JOIN dim_regions r ON r.region_id = b.region_id\n"
                f"WHERE o.org_status = 'production'\n"
                f"  AND r.region_status = 'active'\n"
                f"  AND b.batch_status IN ('finalized', 'provisional')\n"
                f"  AND b.usage_date >= '{start}'\n"
                f"  AND b.usage_date < '{nxt}'\n"
                f"GROUP BY o.org_id, o.org_name\n"
                f"ORDER BY net_batch_spend_usd DESC, o.org_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][3])
            evidence_sql = (
                f"SELECT o.org_id, "
                f"ROUND(SUM(b.gross_compute_usd - COALESCE(b.committed_discount_usd, 0.0)), 2) AS net_batch_spend_usd "
                f"FROM fact_usage_batches b "
                f"JOIN dim_orgs o ON o.org_id = b.org_id "
                f"JOIN dim_regions r ON r.region_id = b.region_id "
                f"WHERE o.org_id = '{top_entity}' AND o.org_status = 'production' "
                f"AND r.region_status = 'active' AND b.batch_status IN ('finalized', 'provisional') "
                f"AND b.usage_date >= '{start}' AND b.usage_date < '{nxt}' "
                f"GROUP BY o.org_id"
            )
            title = f"Sandbox Orgs, Draining Regions & Invalid Batches Leaking into {report_name}"
            body = self._render_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="net_batch_spend_usd DESC, org_id ASC",
                detailed_text=(
                    f"FinOps Governance flagged `queries/failing_query.sql` for `{ym}`: sandbox or "
                    f"decommissioned orgs (`dim_orgs.org_status`), draining regions (`dim_regions.region_status`), "
                    f"and/or aborted/replayed batches (`fact_usage_batches.batch_status`) are leaking into production spend.\n\n"
                    f"Enforce the official production org, active region, and valid batch status filters for `{ym}`, "
                    f"and report the top org's `org_id` (`affected_entity_id`) and true `net_batch_spend_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"Cloud Finance flagged `{report_name}` (`queries/failing_query.sql`) for `{ym}`: "
                    f"non-production tenants, draining legacy regions, and aborted or replayed batches are inflating spend.\n\n"
                    f"Fix the status filters per cloud metering rules and report the top org's `org_id` "
                    f"(`affected_entity_id`) and true `net_batch_spend_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Our Cloud Controller spotted test sandbox tenants, draining legacy regions, and "
                    f"replayed billing batches polluting the `{ym}` production compute spend leaderboard.\n\n"
                    f"Check the official eligibility rules, produce the cleaned `{ym}` production compute "
                    f"spend report by org, and report the top org (`affected_entity_id` = `org_id`) and its true "
                    f"`net_batch_spend_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "null_propagation":
            report_name = f"Monthly Production Org Discounted Batch Spend ({ym})"
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    o.org_id,\n"
                    f"    o.org_name,\n"
                    f"    COUNT(b.batch_id) AS valid_batches,\n"
                    f"    ROUND(SUM(b.gross_compute_usd - b.committed_discount_usd), 2) AS net_batch_spend_usd\n"
                    f"FROM fact_usage_batches b\n"
                    f"JOIN dim_orgs o ON o.org_id = b.org_id\n"
                    f"JOIN dim_regions r ON r.region_id = b.region_id\n"
                    f"WHERE o.org_status = 'production'\n"
                    f"  AND r.region_status = 'active'\n"
                    f"  AND b.batch_status IN ('finalized', 'provisional')\n"
                    f"  AND b.usage_date >= '{start}'\n"
                    f"  AND b.usage_date < '{nxt}'\n"
                    f"GROUP BY o.org_id, o.org_name\n"
                    f"ORDER BY net_batch_spend_usd DESC, o.org_id ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"WITH batch_net AS (\n"
                    f"    SELECT\n"
                    f"        b.org_id,\n"
                    f"        b.batch_id,\n"
                    f"        b.gross_compute_usd - b.committed_discount_usd AS net_usd\n"
                    f"    FROM fact_usage_batches b\n"
                    f"    JOIN dim_regions r ON r.region_id = b.region_id\n"
                    f"    WHERE r.region_status = 'active'\n"
                    f"      AND b.batch_status IN ('finalized', 'provisional')\n"
                    f"      AND b.usage_date >= '{start}'\n"
                    f"      AND b.usage_date < '{nxt}'\n"
                    f")\n"
                    f"SELECT\n"
                    f"    o.org_id,\n"
                    f"    o.org_name,\n"
                    f"    COUNT(bn.batch_id) AS valid_batches,\n"
                    f"    ROUND(SUM(bn.net_usd), 2) AS net_batch_spend_usd\n"
                    f"FROM batch_net bn\n"
                    f"JOIN dim_orgs o ON o.org_id = bn.org_id\n"
                    f"WHERE o.org_status = 'production'\n"
                    f"GROUP BY o.org_id, o.org_name\n"
                    f"ORDER BY net_batch_spend_usd DESC, o.org_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"SELECT\n"
                    f"    o.org_id,\n"
                    f"    o.org_name,\n"
                    f"    COUNT(b.batch_id) AS valid_batches,\n"
                    f"    ROUND(COALESCE(SUM(b.gross_compute_usd - b.committed_discount_usd), 0.0), 2) AS net_batch_spend_usd\n"
                    f"FROM fact_usage_batches b\n"
                    f"JOIN dim_orgs o ON o.org_id = b.org_id\n"
                    f"JOIN dim_regions r ON r.region_id = b.region_id\n"
                    f"WHERE o.org_status = 'production'\n"
                    f"  AND r.region_status = 'active'\n"
                    f"  AND b.batch_status IN ('finalized', 'provisional')\n"
                    f"  AND b.usage_date >= '{start}'\n"
                    f"  AND b.usage_date < '{nxt}'\n"
                    f"GROUP BY o.org_id, o.org_name\n"
                    f"ORDER BY net_batch_spend_usd DESC, o.org_id ASC;\n"
                )

            fixed_sql = (
                f"SELECT\n"
                f"    o.org_id,\n"
                f"    o.org_name,\n"
                f"    COUNT(b.batch_id) AS valid_batches,\n"
                f"    ROUND(SUM(b.gross_compute_usd - COALESCE(b.committed_discount_usd, 0.0)), 2) AS net_batch_spend_usd\n"
                f"FROM fact_usage_batches b\n"
                f"JOIN dim_orgs o ON o.org_id = b.org_id\n"
                f"JOIN dim_regions r ON r.region_id = b.region_id\n"
                f"WHERE o.org_status = 'production'\n"
                f"  AND r.region_status = 'active'\n"
                f"  AND b.batch_status IN ('finalized', 'provisional')\n"
                f"  AND b.usage_date >= '{start}'\n"
                f"  AND b.usage_date < '{nxt}'\n"
                f"GROUP BY o.org_id, o.org_name\n"
                f"ORDER BY net_batch_spend_usd DESC, o.org_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][3])
            evidence_sql = (
                f"SELECT o.org_id, "
                f"ROUND(SUM(b.gross_compute_usd - COALESCE(b.committed_discount_usd, 0.0)), 2) AS net_batch_spend_usd "
                f"FROM fact_usage_batches b "
                f"JOIN dim_orgs o ON o.org_id = b.org_id "
                f"JOIN dim_regions r ON r.region_id = b.region_id "
                f"WHERE o.org_id = '{top_entity}' AND o.org_status = 'production' "
                f"AND r.region_status = 'active' AND b.batch_status IN ('finalized', 'provisional') "
                f"AND b.usage_date >= '{start}' AND b.usage_date < '{nxt}' "
                f"GROUP BY o.org_id"
            )
            title = f"Understated Org Compute Spend Due to Missing Committed Discount NULL Handling ({ym})"
            body = self._render_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="net_batch_spend_usd DESC, org_id ASC",
                detailed_text=(
                    f"FinOps Analytics noticed that `queries/failing_query.sql` severely understates "
                    f"`net_batch_spend_usd` for `{ym}` even though `valid_batches` is right: "
                    f"`fact_usage_batches.committed_discount_usd` is nullable, so subtracting it without "
                    f"`COALESCE(..., 0.0)` silently drops all undiscounted on-demand batches from `SUM(...)`.\n\n"
                    f"Fix the NULL arithmetic for `{ym}` and report the top org's `org_id` (`affected_entity_id`) "
                    f"and true `net_batch_spend_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) reports far too little spend for `{ym}` "
                    f"relative to its own `valid_batches` count—on-demand batches without committed discounts vanish.\n\n"
                    f"Fix the query per cloud metering rules and report the top org's `org_id` (`affected_entity_id`) "
                    f"and true `net_batch_spend_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Billing Ops flagged that our `{ym}` production org compute spend totals are missing "
                    f"every on-demand usage batch that had no committed-use discount attached.\n\n"
                    f"Deliver the accurate `{ym}` valid batch counts and net batch spend by production org, "
                    f"and report the top org (`affected_entity_id` = `org_id`) and its true `net_batch_spend_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "duplicate_ingestion":
            report_name = f"Monthly Accepted Metered Compute Spend by Org ({ym})"
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    o.org_id,\n"
                    f"    o.org_name,\n"
                    f"    COUNT(m.meter_event_id) AS accepted_events,\n"
                    f"    ROUND(SUM(m.metered_cost_usd), 2) AS accepted_metered_usd\n"
                    f"FROM raw_meter_events m\n"
                    f"JOIN dim_orgs o ON o.org_id = m.org_id\n"
                    f"WHERE o.org_status = 'production'\n"
                    f"  AND m.event_state = 'accepted'\n"
                    f"  AND m.event_date >= '{start}'\n"
                    f"  AND m.event_date < '{nxt}'\n"
                    f"GROUP BY o.org_id, o.org_name\n"
                    f"ORDER BY accepted_metered_usd DESC, o.org_id ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"WITH accepted_only AS (\n"
                    f"    SELECT\n"
                    f"        meter_event_id,\n"
                    f"        org_id,\n"
                    f"        metered_cost_usd,\n"
                    f"        ROW_NUMBER() OVER (PARTITION BY meter_event_id ORDER BY ingested_at DESC, meter_seq DESC) AS rn\n"
                    f"    FROM raw_meter_events\n"
                    f"    WHERE event_state = 'accepted'\n"
                    f"      AND event_date >= '{start}'\n"
                    f"      AND event_date < '{nxt}'\n"
                    f")\n"
                    f"SELECT\n"
                    f"    o.org_id,\n"
                    f"    o.org_name,\n"
                    f"    COUNT(a.meter_event_id) AS accepted_events,\n"
                    f"    ROUND(SUM(a.metered_cost_usd), 2) AS accepted_metered_usd\n"
                    f"FROM accepted_only a\n"
                    f"JOIN dim_orgs o ON o.org_id = a.org_id\n"
                    f"WHERE a.rn = 1\n"
                    f"  AND o.org_status = 'production'\n"
                    f"GROUP BY o.org_id, o.org_name\n"
                    f"ORDER BY accepted_metered_usd DESC, o.org_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"WITH dedup_meter AS (\n"
                    f"    SELECT\n"
                    f"        meter_event_id,\n"
                    f"        org_id,\n"
                    f"        event_date,\n"
                    f"        metered_cost_usd,\n"
                    f"        event_state,\n"
                    f"        ROW_NUMBER() OVER (PARTITION BY meter_event_id ORDER BY ingested_at ASC, meter_seq ASC) AS rn\n"
                    f"    FROM raw_meter_events\n"
                    f")\n"
                    f"SELECT\n"
                    f"    o.org_id,\n"
                    f"    o.org_name,\n"
                    f"    COUNT(d.meter_event_id) AS accepted_events,\n"
                    f"    ROUND(SUM(d.metered_cost_usd), 2) AS accepted_metered_usd\n"
                    f"FROM dedup_meter d\n"
                    f"JOIN dim_orgs o ON o.org_id = d.org_id\n"
                    f"WHERE d.rn = 1\n"
                    f"  AND o.org_status = 'production'\n"
                    f"  AND d.event_state = 'accepted'\n"
                    f"  AND d.event_date >= '{start}'\n"
                    f"  AND d.event_date < '{nxt}'\n"
                    f"GROUP BY o.org_id, o.org_name\n"
                    f"ORDER BY accepted_metered_usd DESC, o.org_id ASC;\n"
                )

            fixed_sql = (
                f"WITH dedup_meter AS (\n"
                f"    SELECT\n"
                f"        meter_event_id,\n"
                f"        org_id,\n"
                f"        event_date,\n"
                f"        metered_cost_usd,\n"
                f"        event_state,\n"
                f"        ROW_NUMBER() OVER (\n"
                f"            PARTITION BY meter_event_id\n"
                f"            ORDER BY ingested_at DESC, meter_seq DESC\n"
                f"        ) AS rn\n"
                f"    FROM raw_meter_events\n"
                f")\n"
                f"SELECT\n"
                f"    o.org_id,\n"
                f"    o.org_name,\n"
                f"    COUNT(d.meter_event_id) AS accepted_events,\n"
                f"    ROUND(SUM(d.metered_cost_usd), 2) AS accepted_metered_usd\n"
                f"FROM dedup_meter d\n"
                f"JOIN dim_orgs o ON o.org_id = d.org_id\n"
                f"WHERE d.rn = 1\n"
                f"  AND o.org_status = 'production'\n"
                f"  AND d.event_state = 'accepted'\n"
                f"  AND d.event_date >= '{start}'\n"
                f"  AND d.event_date < '{nxt}'\n"
                f"GROUP BY o.org_id, o.org_name\n"
                f"ORDER BY accepted_metered_usd DESC, o.org_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][3])
            evidence_sql = (
                f"WITH dm AS (SELECT meter_event_id, org_id, event_date, metered_cost_usd, event_state, "
                f"ROW_NUMBER() OVER (PARTITION BY meter_event_id ORDER BY ingested_at DESC, meter_seq DESC) AS rn "
                f"FROM raw_meter_events) "
                f"SELECT o.org_id, ROUND(SUM(dm.metered_cost_usd), 2) AS accepted_metered_usd "
                f"FROM dm JOIN dim_orgs o ON o.org_id = dm.org_id "
                f"WHERE dm.rn = 1 AND o.org_id = '{top_entity}' AND o.org_status = 'production' "
                f"AND dm.event_state = 'accepted' AND dm.event_date >= '{start}' AND dm.event_date < '{nxt}' "
                f"GROUP BY o.org_id"
            )
            title = f"Duplicate & Voided Meter Events Inflating {report_name}"
            body = self._render_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="accepted_metered_usd DESC, org_id ASC",
                detailed_text=(
                    f"Metering Pipeline Ops flagged that `queries/failing_query.sql` misstates `{ym}` "
                    f"`accepted_metered_usd` from `raw_meter_events`: the append-only stream contains replayed "
                    f"`meter_event_id` rows and later `'voided'` overrides, so it must be deduplicated by "
                    f"`meter_event_id` (`ingested_at DESC, meter_seq DESC`) BEFORE filtering `event_state = 'accepted'`.\n\n"
                    f"Fix the deduplication logic for `{ym}` and report the top production org's `org_id` "
                    f"(`affected_entity_id`) and true `accepted_metered_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) overstates metered spend for `{ym}` "
                    f"because retried Kafka metering records and later voided events are not deduplicated properly.\n\n"
                    f"Fix the query per cloud metering rules and report the top production org's `org_id` "
                    f"(`affected_entity_id`) and true `accepted_metered_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Platform Billing noticed that our `{ym}` metered compute spend per customer exceeds "
                    f"actual cluster telemetry whenever ingestion workers replay events or void bad ticks.\n\n"
                    f"Deliver the accurate `{ym}` accepted metered compute spend by production org per metering "
                    f"rules, and report the top org (`affected_entity_id` = `org_id`) and its true "
                    f"`accepted_metered_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "historical_vs_current":
            report_name = f"Monthly Historical SKU-Priced Usage Cost by Org ({ym})"
            broken_sql = (
                f"SELECT\n"
                f"    o.org_id,\n"
                f"    o.org_name,\n"
                f"    COUNT(i.item_id) AS usage_items,\n"
                f"    ROUND(SUM(i.usage_units * r.current_gpu_hour_rate), 2) AS historical_sku_cost_usd\n"
                f"FROM fact_usage_items i\n"
                f"JOIN fact_usage_batches b ON b.batch_id = i.batch_id\n"
                f"JOIN dim_orgs o ON o.org_id = b.org_id\n"
                f"JOIN dim_regions r ON r.region_id = b.region_id\n"
                f"WHERE o.org_status = 'production'\n"
                f"  AND r.region_status = 'active'\n"
                f"  AND b.batch_status IN ('finalized', 'provisional')\n"
                f"  AND b.usage_date >= '{start}'\n"
                f"  AND b.usage_date < '{nxt}'\n"
                f"GROUP BY o.org_id, o.org_name\n"
                f"ORDER BY historical_sku_cost_usd DESC, o.org_id ASC;\n"
            )
            fixed_sql = (
                f"SELECT\n"
                f"    o.org_id,\n"
                f"    o.org_name,\n"
                f"    COUNT(i.item_id) AS usage_items,\n"
                f"    ROUND(SUM(i.usage_units * p.historical_unit_rate), 2) AS historical_sku_cost_usd\n"
                f"FROM fact_usage_items i\n"
                f"JOIN fact_usage_batches b ON b.batch_id = i.batch_id\n"
                f"JOIN dim_orgs o ON o.org_id = b.org_id\n"
                f"JOIN dim_regions r ON r.region_id = b.region_id\n"
                f"JOIN dim_sku_price_history p\n"
                f"  ON p.sku_code = i.sku_code\n"
                f" AND p.region_id = b.region_id\n"
                f" AND p.effective_month = '{ym}'\n"
                f"WHERE o.org_status = 'production'\n"
                f"  AND r.region_status = 'active'\n"
                f"  AND b.batch_status IN ('finalized', 'provisional')\n"
                f"  AND b.usage_date >= '{start}'\n"
                f"  AND b.usage_date < '{nxt}'\n"
                f"GROUP BY o.org_id, o.org_name\n"
                f"ORDER BY historical_sku_cost_usd DESC, o.org_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][3])
            evidence_sql = (
                f"SELECT o.org_id, ROUND(SUM(i.usage_units * p.historical_unit_rate), 2) AS historical_sku_cost_usd "
                f"FROM fact_usage_items i JOIN fact_usage_batches b ON b.batch_id = i.batch_id "
                f"JOIN dim_orgs o ON o.org_id = b.org_id JOIN dim_regions r ON r.region_id = b.region_id "
                f"JOIN dim_sku_price_history p ON p.sku_code = i.sku_code AND p.region_id = b.region_id AND p.effective_month = '{ym}' "
                f"WHERE o.org_id = '{top_entity}' AND o.org_status = 'production' AND r.region_status = 'active' "
                f"AND b.batch_status IN ('finalized', 'provisional') "
                f"AND b.usage_date >= '{start}' AND b.usage_date < '{nxt}' GROUP BY o.org_id"
            )
            title = f"Mutable Region Rate Used Instead of Historical SKU Price ({ym})"
            body = self._render_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="historical_sku_cost_usd DESC, org_id ASC",
                detailed_text=(
                    f"FinOps Pricing flagged `queries/failing_query.sql` for `{ym}`: it multiplies `usage_units` "
                    f"by `dim_regions.current_gpu_hour_rate` instead of joining `dim_sku_price_history` on "
                    f"`(sku_code, region_id, effective_month = '{ym}')`.\n\n"
                    f"Fix the historical pricing join and report the top org's `org_id` (`affected_entity_id`) "
                    f"and true `historical_sku_cost_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) drifted after a region-level list price update.\n\n"
                    f"Fix the query to use `{ym}` historical SKU pricing and report the top org's `org_id` "
                    f"(`affected_entity_id`) and true `historical_sku_cost_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Cloud Finance noticed that `{ym}` historical usage costs jumped retroactively after this "
                    f"quarter's list rate update.\n\n"
                    f"Deliver the historical `{ym}` SKU-priced usage cost by production org and report the top "
                    f"org (`affected_entity_id` = `org_id`) and its true `historical_sku_cost_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "domain_formula":
            report_name = f"Monthly Org Net Metered Compute Spend ({ym})"
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    o.org_id,\n"
                    f"    o.org_name,\n"
                    f"    ROUND(SUM(m.metered_cost_usd), 2) AS accepted_metered_usd,\n"
                    f"    0.0 AS applied_spot_credits_usd,\n"
                    f"    0.0 AS committed_discounts_usd,\n"
                    f"    ROUND(SUM(m.metered_cost_usd), 2) AS net_metered_compute_usd\n"
                    f"FROM raw_meter_events m\n"
                    f"JOIN dim_orgs o ON o.org_id = m.org_id\n"
                    f"WHERE o.org_status = 'production'\n"
                    f"  AND m.event_state = 'accepted'\n"
                    f"  AND m.event_date >= '{start}'\n"
                    f"  AND m.event_date < '{nxt}'\n"
                    f"GROUP BY o.org_id, o.org_name\n"
                    f"ORDER BY net_metered_compute_usd DESC, o.org_id ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"WITH dedup_meter AS (\n"
                    f"    SELECT meter_event_id, org_id, event_date, metered_cost_usd, event_state,\n"
                    f"           ROW_NUMBER() OVER (PARTITION BY meter_event_id ORDER BY ingested_at DESC, meter_seq DESC) AS rn\n"
                    f"    FROM raw_meter_events\n"
                    f"),\n"
                    f"meter_agg AS (\n"
                    f"    SELECT org_id, SUM(metered_cost_usd) AS accepted_metered_usd\n"
                    f"    FROM dedup_meter\n"
                    f"    WHERE rn = 1 AND event_state = 'accepted' AND event_date >= '{start}' AND event_date < '{nxt}'\n"
                    f"    GROUP BY org_id\n"
                    f"),\n"
                    f"credit_agg AS (\n"
                    f"    SELECT org_id, SUM(credit_amount_usd) AS applied_spot_credits_usd\n"
                    f"    FROM fact_spot_credits\n"
                    f"    WHERE credit_date >= '{start}' AND credit_date < '{nxt}'\n"
                    f"    GROUP BY org_id\n"
                    f"),\n"
                    f"disc_agg AS (\n"
                    f"    SELECT b.org_id, SUM(COALESCE(b.committed_discount_usd, 0.0)) AS committed_discounts_usd\n"
                    f"    FROM fact_usage_batches b\n"
                    f"    JOIN dim_regions r ON r.region_id = b.region_id\n"
                    f"    WHERE r.region_status = 'active' AND b.batch_status IN ('finalized', 'provisional')\n"
                    f"      AND b.usage_date >= '{start}' AND b.usage_date < '{nxt}'\n"
                    f"    GROUP BY b.org_id\n"
                    f")\n"
                    f"SELECT\n"
                    f"    o.org_id,\n"
                    f"    o.org_name,\n"
                    f"    ROUND(COALESCE(ma.accepted_metered_usd, 0.0), 2) AS accepted_metered_usd,\n"
                    f"    ROUND(COALESCE(ca.applied_spot_credits_usd, 0.0), 2) AS applied_spot_credits_usd,\n"
                    f"    ROUND(COALESCE(da.committed_discounts_usd, 0.0), 2) AS committed_discounts_usd,\n"
                    f"    ROUND(COALESCE(ma.accepted_metered_usd, 0.0) - COALESCE(ca.applied_spot_credits_usd, 0.0) - COALESCE(da.committed_discounts_usd, 0.0), 2) AS net_metered_compute_usd\n"
                    f"FROM dim_orgs o\n"
                    f"LEFT JOIN meter_agg ma ON ma.org_id = o.org_id\n"
                    f"LEFT JOIN credit_agg ca ON ca.org_id = o.org_id\n"
                    f"LEFT JOIN disc_agg da ON da.org_id = o.org_id\n"
                    f"WHERE o.org_status = 'production' AND COALESCE(ma.accepted_metered_usd, 0.0) > 0\n"
                    f"ORDER BY net_metered_compute_usd DESC, o.org_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"WITH dedup_meter AS (\n"
                    f"    SELECT meter_event_id, org_id, event_date, metered_cost_usd, event_state,\n"
                    f"           ROW_NUMBER() OVER (PARTITION BY meter_event_id ORDER BY ingested_at DESC, meter_seq DESC) AS rn\n"
                    f"    FROM raw_meter_events\n"
                    f"),\n"
                    f"meter_agg AS (\n"
                    f"    SELECT org_id, SUM(metered_cost_usd) AS accepted_metered_usd\n"
                    f"    FROM dedup_meter\n"
                    f"    WHERE rn = 1 AND event_state = 'accepted' AND event_date >= '{start}' AND event_date < '{nxt}'\n"
                    f"    GROUP BY org_id\n"
                    f"),\n"
                    f"credit_agg AS (\n"
                    f"    SELECT org_id, SUM(credit_amount_usd) AS applied_spot_credits_usd\n"
                    f"    FROM fact_spot_credits\n"
                    f"    WHERE credit_status = 'applied' AND credit_date >= '{start}' AND credit_date < '{nxt}'\n"
                    f"    GROUP BY org_id\n"
                    f")\n"
                    f"SELECT\n"
                    f"    o.org_id,\n"
                    f"    o.org_name,\n"
                    f"    ROUND(COALESCE(ma.accepted_metered_usd, 0.0), 2) AS accepted_metered_usd,\n"
                    f"    ROUND(COALESCE(ca.applied_spot_credits_usd, 0.0), 2) AS applied_spot_credits_usd,\n"
                    f"    0.0 AS committed_discounts_usd,\n"
                    f"    ROUND(COALESCE(ma.accepted_metered_usd, 0.0) - COALESCE(ca.applied_spot_credits_usd, 0.0), 2) AS net_metered_compute_usd\n"
                    f"FROM dim_orgs o\n"
                    f"LEFT JOIN meter_agg ma ON ma.org_id = o.org_id\n"
                    f"LEFT JOIN credit_agg ca ON ca.org_id = o.org_id\n"
                    f"WHERE o.org_status = 'production' AND COALESCE(ma.accepted_metered_usd, 0.0) > 0\n"
                    f"ORDER BY net_metered_compute_usd DESC, o.org_id ASC;\n"
                )

            fixed_sql = (
                f"WITH dedup_meter AS (\n"
                f"    SELECT\n"
                f"        meter_event_id,\n"
                f"        org_id,\n"
                f"        event_date,\n"
                f"        metered_cost_usd,\n"
                f"        event_state,\n"
                f"        ROW_NUMBER() OVER (\n"
                f"            PARTITION BY meter_event_id\n"
                f"            ORDER BY ingested_at DESC, meter_seq DESC\n"
                f"        ) AS rn\n"
                f"    FROM raw_meter_events\n"
                f"),\n"
                f"meter_agg AS (\n"
                f"    SELECT org_id, SUM(metered_cost_usd) AS accepted_metered_usd\n"
                f"    FROM dedup_meter\n"
                f"    WHERE rn = 1\n"
                f"      AND event_state = 'accepted'\n"
                f"      AND event_date >= '{start}'\n"
                f"      AND event_date < '{nxt}'\n"
                f"    GROUP BY org_id\n"
                f"),\n"
                f"credit_agg AS (\n"
                f"    SELECT org_id, SUM(credit_amount_usd) AS applied_spot_credits_usd\n"
                f"    FROM fact_spot_credits\n"
                f"    WHERE credit_status = 'applied'\n"
                f"      AND credit_date >= '{start}'\n"
                f"      AND credit_date < '{nxt}'\n"
                f"    GROUP BY org_id\n"
                f"),\n"
                f"disc_agg AS (\n"
                f"    SELECT b.org_id, SUM(COALESCE(b.committed_discount_usd, 0.0)) AS committed_discounts_usd\n"
                f"    FROM fact_usage_batches b\n"
                f"    JOIN dim_regions r ON r.region_id = b.region_id\n"
                f"    WHERE r.region_status = 'active'\n"
                f"      AND b.batch_status IN ('finalized', 'provisional')\n"
                f"      AND b.usage_date >= '{start}'\n"
                f"      AND b.usage_date < '{nxt}'\n"
                f"    GROUP BY b.org_id\n"
                f")\n"
                f"SELECT\n"
                f"    o.org_id,\n"
                f"    o.org_name,\n"
                f"    ROUND(COALESCE(ma.accepted_metered_usd, 0.0), 2) AS accepted_metered_usd,\n"
                f"    ROUND(COALESCE(ca.applied_spot_credits_usd, 0.0), 2) AS applied_spot_credits_usd,\n"
                f"    ROUND(COALESCE(da.committed_discounts_usd, 0.0), 2) AS committed_discounts_usd,\n"
                f"    ROUND(COALESCE(ma.accepted_metered_usd, 0.0) - COALESCE(ca.applied_spot_credits_usd, 0.0) - COALESCE(da.committed_discounts_usd, 0.0), 2) AS net_metered_compute_usd\n"
                f"FROM dim_orgs o\n"
                f"LEFT JOIN meter_agg ma ON ma.org_id = o.org_id\n"
                f"LEFT JOIN credit_agg ca ON ca.org_id = o.org_id\n"
                f"LEFT JOIN disc_agg da ON da.org_id = o.org_id\n"
                f"WHERE o.org_status = 'production'\n"
                f"  AND COALESCE(ma.accepted_metered_usd, 0.0) > 0\n"
                f"ORDER BY net_metered_compute_usd DESC, o.org_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][5])
            evidence_sql = (
                f"WITH dm AS (SELECT meter_event_id, org_id, event_date, metered_cost_usd, event_state, "
                f"ROW_NUMBER() OVER (PARTITION BY meter_event_id ORDER BY ingested_at DESC, meter_seq DESC) AS rn FROM raw_meter_events), "
                f"ma AS (SELECT org_id, SUM(metered_cost_usd) AS m_usd FROM dm "
                f"WHERE rn = 1 AND event_state = 'accepted' AND event_date >= '{start}' AND event_date < '{nxt}' GROUP BY org_id), "
                f"ca AS (SELECT org_id, SUM(credit_amount_usd) AS c_usd FROM fact_spot_credits "
                f"WHERE credit_status = 'applied' AND credit_date >= '{start}' AND credit_date < '{nxt}' GROUP BY org_id), "
                f"da AS (SELECT b.org_id, SUM(COALESCE(b.committed_discount_usd, 0.0)) AS d_usd "
                f"FROM fact_usage_batches b JOIN dim_regions r ON r.region_id = b.region_id "
                f"WHERE r.region_status = 'active' AND b.batch_status IN ('finalized', 'provisional') "
                f"AND b.usage_date >= '{start}' AND b.usage_date < '{nxt}' GROUP BY b.org_id) "
                f"SELECT o.org_id, "
                f"ROUND(COALESCE(ma.m_usd, 0.0) - COALESCE(ca.c_usd, 0.0) - COALESCE(da.d_usd, 0.0), 2) AS net_metered_compute_usd "
                f"FROM dim_orgs o LEFT JOIN ma ON ma.org_id = o.org_id LEFT JOIN ca ON ca.org_id = o.org_id "
                f"LEFT JOIN da ON da.org_id = o.org_id WHERE o.org_id = '{top_entity}' AND o.org_status = 'production'"
            )
            title = f"Incorrect Net Metered Compute Spend Formula in {report_name}"
            body = self._render_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="net_metered_compute_usd DESC, org_id ASC",
                detailed_text=(
                    f"Cloud FinOps flagged that `queries/failing_query.sql` miscalculates `{ym}` "
                    f"`net_metered_compute_usd` across `raw_meter_events`, `fact_spot_credits`, "
                    f"`fact_usage_batches`, `dim_regions`, and `dim_orgs`—omitting committed-use discounts, "
                    f"deducting unapplied spot credits, or failing to deduplicate accepted meter events.\n\n"
                    f"Implement the official net metered compute spend formula for `{ym}` and report the top "
                    f"production org's `org_id` (`affected_entity_id`) and true `net_metered_compute_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) does not match FinOps policy for `{ym}`—"
                    f"spot credit status filtering, committed discounts, or meter deduplication are out of spec.\n\n"
                    f"Diagnose the formula violations per cloud metering rules, fix the query, and report the "
                    f"top org's `org_id` (`affected_entity_id`) and true `net_metered_compute_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Our Head of FinOps reported that `{ym}` net metered compute spend per production customer "
                    f"disagrees with our billing ledger—spot preemption credits and committed-use discounts are "
                    f"missing or misfiltered, and retried meter ticks sneak through.\n\n"
                    f"Check the official net-metered-compute-spend definition, produce the corrected `{ym}` org "
                    f"breakdown, and report the top org (`affected_entity_id` = `org_id`) and its true "
                    f"`net_metered_compute_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "non_sargable_date":
            report_name = f"Monthly Raw Meter Event Volume by State ({ym})"
            require_index_plan = True
            index_table_hint = "raw_meter_events"
            index_name_hint = "idx_raw_meter_events_date"

            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    event_state,\n"
                    f"    COUNT(*) AS event_count,\n"
                    f"    ROUND(SUM(metered_cost_usd), 2) AS gross_metered_usd\n"
                    f"FROM raw_meter_events\n"
                    f"WHERE strftime('%Y-%m', event_date) = '{ym}'\n"
                    f"GROUP BY event_state\n"
                    f"ORDER BY gross_metered_usd DESC, event_state ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"SELECT\n"
                    f"    event_state,\n"
                    f"    COUNT(*) AS event_count,\n"
                    f"    ROUND(SUM(metered_cost_usd), 2) AS gross_metered_usd\n"
                    f"FROM raw_meter_events\n"
                    f"WHERE substr(event_date, 1, 7) = '{ym}'\n"
                    f"GROUP BY event_state\n"
                    f"ORDER BY gross_metered_usd DESC, event_state ASC;\n"
                )
            else:
                broken_sql = (
                    f"SELECT\n"
                    f"    event_state,\n"
                    f"    COUNT(*) AS event_count,\n"
                    f"    ROUND(SUM(metered_cost_usd), 2) AS gross_metered_usd\n"
                    f"FROM raw_meter_events\n"
                    f"WHERE event_date LIKE '{ym}-%'\n"
                    f"GROUP BY event_state\n"
                    f"ORDER BY gross_metered_usd DESC, event_state ASC;\n"
                )

            fixed_sql = (
                f"SELECT\n"
                f"    event_state,\n"
                f"    COUNT(*) AS event_count,\n"
                f"    ROUND(SUM(metered_cost_usd), 2) AS gross_metered_usd\n"
                f"FROM raw_meter_events\n"
                f"WHERE event_date >= '{start}'\n"
                f"  AND event_date < '{nxt}'\n"
                f"GROUP BY event_state\n"
                f"ORDER BY gross_metered_usd DESC, event_state ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][2])
            evidence_sql = (
                f"SELECT event_state, ROUND(SUM(metered_cost_usd), 2) AS gross_metered_usd "
                f"FROM raw_meter_events WHERE event_state = '{top_entity}' "
                f"AND event_date >= '{start}' AND event_date < '{nxt}' GROUP BY event_state"
            )
            title = f"Full Table Scan Alert on {report_name}"
            body = self._render_complaint(
                clarity_level=clarity_level,
                greenfield=False,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="gross_metered_usd DESC, event_state ASC",
                detailed_text=(
                    f"Database SRE flagged a slow-query alert on `queries/failing_query.sql` for `{ym}`: "
                    f"`raw_meter_events` has index `idx_raw_meter_events_date` on `event_date`, but the date "
                    f"predicate wraps `event_date` in a function/pattern, forcing a full table `SCAN` instead "
                    f"of an indexed range `SEARCH`.\n\n"
                    f"Rewrite the date predicate to be sargable while preserving the exact same rows (no domain "
                    f"business rules change is needed; do NOT load domain skills). Report the top `event_state` "
                    f"(`affected_entity_id`) and its `gross_metered_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"Our warehouse monitor paged SRE because `{report_name}` (`queries/failing_query.sql`) "
                    f"performs a full table scan instead of using its date index for `{ym}`.\n\n"
                    f"Rewrite the query to use an indexed date range search while preserving the exact output "
                    f"rows (no business logic change needed). Report the top `event_state` (`affected_entity_id`) "
                    f"and its `gross_metered_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Database Ops escalated that the `{ym}` meter-event state volume query (`queries/failing_query.sql`) "
                    f"is scanning the entire raw meter stream instead of using its date index, timing out FinOps alerts.\n\n"
                    f"Inspect the table's index definitions, rewrite the date filter to an indexed range search "
                    f"without altering the returned rows, and report the top `event_state` (`affected_entity_id`) "
                    f"and its `gross_metered_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "cross_table_reconciliation":
            report_name = f"Monthly Org Batch Spend vs. Net Metered Reconciliation ({ym})"
            broken_sql = (
                f"SELECT\n"
                f"    o.org_id,\n"
                f"    o.org_name,\n"
                f"    ROUND(SUM(b.gross_compute_usd - b.committed_discount_usd), 2) AS net_batch_spend_usd,\n"
                f"    ROUND(SUM(COALESCE(m.metered_cost_usd, 0.0)) - SUM(COALESCE(c.credit_amount_usd, 0.0)), 2) AS net_metered_after_credits_usd,\n"
                f"    ROUND(SUM(b.gross_compute_usd - b.committed_discount_usd) - (SUM(COALESCE(m.metered_cost_usd, 0.0)) - SUM(COALESCE(c.credit_amount_usd, 0.0))), 2) AS metering_variance_usd\n"
                f"FROM dim_orgs o\n"
                f"JOIN fact_usage_batches b ON b.org_id = o.org_id\n"
                f"LEFT JOIN raw_meter_events m ON m.org_id = o.org_id AND m.event_date >= '{start}' AND m.event_date < '{nxt}'\n"
                f"LEFT JOIN fact_spot_credits c ON c.batch_id = b.batch_id AND c.credit_date >= '{start}' AND c.credit_date < '{nxt}'\n"
                f"WHERE b.usage_date >= '{start}' AND b.usage_date < '{nxt}'\n"
                f"GROUP BY o.org_id, o.org_name\n"
                f"ORDER BY metering_variance_usd DESC, o.org_id ASC;\n"
            )
            fixed_sql = (
                f"WITH batch_agg AS (\n"
                f"    SELECT b.org_id, SUM(b.gross_compute_usd - COALESCE(b.committed_discount_usd, 0.0)) AS net_batch_spend_usd\n"
                f"    FROM fact_usage_batches b\n"
                f"    JOIN dim_regions r ON r.region_id = b.region_id\n"
                f"    WHERE r.region_status = 'active'\n"
                f"      AND b.batch_status IN ('finalized', 'provisional')\n"
                f"      AND b.usage_date >= '{start}'\n"
                f"      AND b.usage_date < '{nxt}'\n"
                f"    GROUP BY b.org_id\n"
                f"),\n"
                f"dedup_meter AS (\n"
                f"    SELECT meter_event_id, org_id, event_date, metered_cost_usd, event_state,\n"
                f"           ROW_NUMBER() OVER (PARTITION BY meter_event_id ORDER BY ingested_at DESC, meter_seq DESC) AS rn\n"
                f"    FROM raw_meter_events\n"
                f"),\n"
                f"meter_agg AS (\n"
                f"    SELECT org_id, SUM(metered_cost_usd) AS accepted_usd\n"
                f"    FROM dedup_meter\n"
                f"    WHERE rn = 1 AND event_state = 'accepted' AND event_date >= '{start}' AND event_date < '{nxt}'\n"
                f"    GROUP BY org_id\n"
                f"),\n"
                f"credit_agg AS (\n"
                f"    SELECT org_id, SUM(credit_amount_usd) AS credit_usd\n"
                f"    FROM fact_spot_credits\n"
                f"    WHERE credit_status = 'applied' AND credit_date >= '{start}' AND credit_date < '{nxt}'\n"
                f"    GROUP BY org_id\n"
                f")\n"
                f"SELECT\n"
                f"    o.org_id,\n"
                f"    o.org_name,\n"
                f"    ROUND(ba.net_batch_spend_usd, 2) AS net_batch_spend_usd,\n"
                f"    ROUND(COALESCE(ma.accepted_usd, 0.0) - COALESCE(ca.credit_usd, 0.0), 2) AS net_metered_after_credits_usd,\n"
                f"    ROUND(ba.net_batch_spend_usd - (COALESCE(ma.accepted_usd, 0.0) - COALESCE(ca.credit_usd, 0.0)), 2) AS metering_variance_usd\n"
                f"FROM dim_orgs o\n"
                f"JOIN batch_agg ba ON ba.org_id = o.org_id\n"
                f"LEFT JOIN meter_agg ma ON ma.org_id = o.org_id\n"
                f"LEFT JOIN credit_agg ca ON ca.org_id = o.org_id\n"
                f"WHERE o.org_status = 'production'\n"
                f"  AND ba.net_batch_spend_usd > 0\n"
                f"ORDER BY metering_variance_usd DESC, o.org_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][4])
            evidence_sql = (
                f"WITH ba AS (SELECT b.org_id, SUM(b.gross_compute_usd - COALESCE(b.committed_discount_usd, 0.0)) AS b_usd "
                f"FROM fact_usage_batches b JOIN dim_regions r ON r.region_id = b.region_id "
                f"WHERE r.region_status = 'active' AND b.batch_status IN ('finalized', 'provisional') "
                f"AND b.usage_date >= '{start}' AND b.usage_date < '{nxt}' GROUP BY b.org_id), "
                f"dm AS (SELECT meter_event_id, org_id, event_date, metered_cost_usd, event_state, "
                f"ROW_NUMBER() OVER (PARTITION BY meter_event_id ORDER BY ingested_at DESC, meter_seq DESC) AS rn FROM raw_meter_events), "
                f"ma AS (SELECT org_id, SUM(metered_cost_usd) AS m_usd FROM dm "
                f"WHERE rn = 1 AND event_state = 'accepted' AND event_date >= '{start}' AND event_date < '{nxt}' GROUP BY org_id), "
                f"ca AS (SELECT org_id, SUM(credit_amount_usd) AS c_usd FROM fact_spot_credits "
                f"WHERE credit_status = 'applied' AND credit_date >= '{start}' AND credit_date < '{nxt}' GROUP BY org_id) "
                f"SELECT o.org_id, ROUND(ba.b_usd - (COALESCE(ma.m_usd, 0.0) - COALESCE(ca.c_usd, 0.0)), 2) AS metering_variance_usd "
                f"FROM dim_orgs o JOIN ba ON ba.org_id = o.org_id LEFT JOIN ma ON ma.org_id = o.org_id LEFT JOIN ca ON ca.org_id = o.org_id "
                f"WHERE o.org_id = '{top_entity}' AND o.org_status = 'production'"
            )
            title = f"Broken Batch vs. Metering Reconciliation in {report_name}"
            body = self._render_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="metering_variance_usd DESC, org_id ASC",
                detailed_text=(
                    f"FinOps Audit flagged `queries/failing_query.sql` for `{ym}`: flat-joining "
                    f"`fact_usage_batches`, `raw_meter_events`, and `fact_spot_credits` explodes totals and "
                    f"omits dedup, NULL handling, and status filters.\n\n"
                    f"Reconcile valid net batch spend against net metered spend after applied spot credits "
                    f"independently per production org for `{ym}`, and report the top org's `org_id` "
                    f"(`affected_entity_id`) and `metering_variance_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) produces corrupted reconciliation variances for `{ym}`.\n\n"
                    f"Fix the reconciliation query per cloud metering rules and report the top org's `org_id` "
                    f"(`affected_entity_id`) and `metering_variance_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Cloud Finance noted that `{ym}` batch-versus-metering variance numbers fail to tie out.\n\n"
                    f"Reconcile `{ym}` valid net batch spend against net metered spend after applied spot credits "
                    f"per production org and report the top org (`affected_entity_id` = `org_id`) and its "
                    f"`metering_variance_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "missing_group_by":
            report_name = "Usage Batch Status Breakdown by Org Cost Tier"
            target_tier = str(meta["target_cost_tier"])
            broken_sql = (
                "SELECT\n"
                "    o.cost_tier,\n"
                "    b.batch_status,\n"
                "    COUNT(*) AS batch_count\n"
                "FROM fact_usage_batches b\n"
                "JOIN dim_orgs o ON o.org_id = b.org_id\n"
                "GROUP BY o.cost_tier\n"
                "ORDER BY o.cost_tier ASC;\n"
            )
            fixed_sql = (
                "SELECT\n"
                "    o.cost_tier,\n"
                "    b.batch_status,\n"
                "    COUNT(*) AS batch_count\n"
                "FROM fact_usage_batches b\n"
                "JOIN dim_orgs o ON o.org_id = b.org_id\n"
                "GROUP BY o.cost_tier, b.batch_status\n"
                "ORDER BY o.cost_tier ASC, b.batch_status ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            fin_cnt = conn.execute(
                "SELECT COUNT(*) FROM fact_usage_batches b "
                "JOIN dim_orgs o ON o.org_id = b.org_id "
                "WHERE o.cost_tier = ? AND b.batch_status = 'finalized'",
                (target_tier,),
            ).fetchone()
            top_entity = target_tier
            top_metric = int(fin_cnt[0])
            evidence_sql = (
                f"SELECT o.cost_tier, b.batch_status, COUNT(*) AS batch_count "
                f"FROM fact_usage_batches b JOIN dim_orgs o ON o.org_id = b.org_id "
                f"WHERE o.cost_tier = '{target_tier}' AND b.batch_status = 'finalized' "
                f"GROUP BY o.cost_tier, b.batch_status"
            )
            title = f"Collapsed Status Rows in {report_name}"
            if clarity_level == 1:
                body = (
                    f"`queries/failing_query.sql` queries `fact_usage_batches` (`org_id`, `batch_status`) "
                    f"joined to `dim_orgs` (`org_id`, `cost_tier`) to produce batch counts per "
                    f"`(cost_tier, batch_status)` ordered by `cost_tier ASC, batch_status ASC`, but omits "
                    f"`b.batch_status` from both `GROUP BY` and `ORDER BY`, collapsing all statuses into "
                    f"one row per cost tier.\n\n"
                    f"- Fix `queries/failing_query.sql` to `GROUP BY o.cost_tier, b.batch_status` and "
                    f"`ORDER BY o.cost_tier ASC, b.batch_status ASC`.\n"
                    f"- Set `affected_entity_id` to `\"{target_tier}\"`.\n"
                    f"- Set `key_metric_value` to the exact `batch_count` of `'finalized'` batches for "
                    f"cost tier `\"{target_tier}\"`.\n"
                    f"- All schema and SQL fix details are provided above—do NOT load any `.pi/skills/` files."
                )
            else:
                body = (
                    f"The `{report_name}` (`queries/failing_query.sql`) should return one row per "
                    f"`(cost_tier, batch_status)` pair sorted by `cost_tier ASC, batch_status ASC`, "
                    f"but it collapses all batch statuses into one row per cost tier.\n\n"
                    f"- Fix the grouping and ordering bug in `queries/failing_query.sql` (no domain rules "
                    f"skill is needed).\n"
                    f"- Set `affected_entity_id` to `\"{target_tier}\"`.\n"
                    f"- Set `key_metric_value` to the exact `batch_count` of `'finalized'` batches in "
                    f"cost tier `\"{target_tier}\"`."
                )

        else:  # simple_lookup
            report_name = "Usage Batch Status & Item Count Lookup"
            lookup_bat_id = str(meta["lookup_batch_id"])
            lookup_org_id = str(meta["lookup_org_id"])
            lookup_status = str(meta["lookup_batch_status"])
            lookup_items = int(meta["lookup_item_count"])

            expected_cols = ("batch_id", "org_id", "batch_status", "item_count")
            expected_rows = [(lookup_bat_id, lookup_org_id, lookup_status, lookup_items)]
            top_entity = lookup_bat_id
            top_metric = lookup_items
            evidence_sql = (
                f"SELECT b.batch_id, b.org_id, b.batch_status, COUNT(i.item_id) AS item_count "
                f"FROM fact_usage_batches b JOIN fact_usage_items i ON i.batch_id = b.batch_id "
                f"WHERE b.batch_id = '{lookup_bat_id}' "
                f"GROUP BY b.batch_id, b.org_id, b.batch_status"
            )
            title = f"Support Lookup — Usage Batch {lookup_bat_id}"
            if clarity_level == 1:
                body = (
                    f"FinOps Support needs the current status, owning org ID, and exact number of "
                    f"usage items for batch `{lookup_bat_id}`.\n\n"
                    f"Relevant schema:\n"
                    f"- `fact_usage_batches` columns: `batch_id`, `org_id`, `batch_status`\n"
                    f"- `fact_usage_items` columns: `item_id`, `batch_id`\n\n"
                    f"- Set `affected_entity_id` to `\"{lookup_bat_id}\"`.\n"
                    f"- Set `key_metric_value` to the exact item count (`COUNT(*)`) in "
                    f"`fact_usage_items` for `{lookup_bat_id}`.\n"
                    f"- Include the batch's `batch_status` and `org_id` in `resolution_summary`.\n"
                    f"- All schema details are provided above—do NOT load any `.pi/skills/` files."
                )
            else:
                body = (
                    f"A cloud support engineer is asking for the current settlement status, owning "
                    f"organization ID, and exact number of SKU usage items recorded on batch `{lookup_bat_id}`.\n\n"
                    f"- Inspect the warehouse schema to locate the usage batch header and usage item tables.\n"
                    f"- Set `affected_entity_id` to `\"{lookup_bat_id}\"`.\n"
                    f"- Set `key_metric_value` to the exact count of usage items on `{lookup_bat_id}`.\n"
                    f"- Include the batch's status and org ID in `resolution_summary`.\n"
                    f"- This is a direct read-only lookup; no domain rules skill or SQL file edit is needed."
                )

            return DomainTaskContent(
                bug_class=bug_class,
                domain_id=self.domain_id,
                clarity_level=clarity_level,
                greenfield=False,
                requires_query_fix=False,
                query_rel_path=None,
                broken_sql=None,
                fixed_sql=None,
                expected_columns=expected_cols,
                expected_rows=expected_rows,
                affected_entity_id=top_entity,
                key_metric_value=top_metric,
                evidence_sql=evidence_sql,
                complaint_title=title,
                complaint_body=body,
                report_name=report_name,
                ground_truth_meta=dict(meta),
            )

        is_greenfield = bool(greenfield) and (bug_class not in ("missing_group_by", "non_sargable_date"))
        query_rel_path = "queries/solution.sql" if is_greenfield else "queries/failing_query.sql"
        final_broken_sql = None if is_greenfield else broken_sql

        return DomainTaskContent(
            bug_class=bug_class,
            domain_id=self.domain_id,
            clarity_level=clarity_level,
            greenfield=is_greenfield,
            requires_query_fix=True,
            query_rel_path=query_rel_path,
            broken_sql=final_broken_sql,
            fixed_sql=fixed_sql,
            expected_columns=expected_cols,
            expected_rows=expected_rows,
            affected_entity_id=top_entity,
            key_metric_value=top_metric,
            evidence_sql=evidence_sql,
            complaint_title=title,
            complaint_body=body,
            report_name=report_name,
            require_index_plan=require_index_plan,
            index_table_hint=index_table_hint,
            index_name_hint=index_name_hint,
            ground_truth_meta=dict(meta),
        )

    @staticmethod
    def _render_complaint(
        *,
        clarity_level: int,
        greenfield: bool,
        ym: str,
        report_name: str,
        expected_cols: tuple[str, ...],
        order_desc: str,
        detailed_text: str,
        report_text: str,
        symptom_text: str,
    ) -> str:
        if greenfield:
            cols_str = ", ".join(f"`{c}`" for c in expected_cols)
            return (
                f"{symptom_text}\n\n"
                f"### Authoring Specification (`queries/solution.sql`)\n"
                f"No existing query is present in `queries/`. Author a new read-only SQL query in "
                f"`queries/solution.sql` for reporting month `{ym}` (`{report_name}`) returning exact "
                f"columns ({cols_str}), ordered by `{order_desc}`."
            )
        if clarity_level == 1:
            return detailed_text
        if clarity_level == 2:
            return report_text
        return symptom_text
