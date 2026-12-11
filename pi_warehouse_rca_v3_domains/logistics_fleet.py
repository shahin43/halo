"""Training-only v3 domain: Freight & Fleet Logistics (8-table schema).

100% disjoint in schema and vocabulary from all v2 domains (`retail`, `pharmacy`,
`industrial`, `marketing_attribution`, `employee_benefits`, `subscription_billing`)
and from `cloud_metering`.

8 tables:
- `dim_hubs`: distribution hubs with corridor, tier, and hub_status
- `dim_carriers`: freight carriers with mutable current_rate_per_mile and carrier_status
- `dim_lane_rate_history`: historical monthly rate_per_mile by (carrier_id, corridor, effective_month)
- `fact_vehicles`: fleet vehicles assigned to carriers and hubs
- `fact_shipments`: shipment headers with nullable fuel_surcharge_usd & detention_fee_usd
- `fact_shipment_legs`: 1:M shipment legs (2-4 legs per shipment) with leg_miles & toll_usd
- `raw_gps_pings`: append-only GPS telemetry log with duplicates, superseding quality, and indexed ping_date
- `fact_claims`: cargo damage/delay claims with claim_payout_usd & claim_status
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
CREATE TABLE dim_hubs (
    hub_id TEXT PRIMARY KEY,
    hub_name TEXT NOT NULL,
    corridor TEXT NOT NULL,
    hub_tier TEXT NOT NULL,
    hub_status TEXT NOT NULL
);

CREATE TABLE dim_carriers (
    carrier_id TEXT PRIMARY KEY,
    carrier_name TEXT NOT NULL,
    service_mode TEXT NOT NULL,
    current_rate_per_mile REAL NOT NULL,
    on_time_sla_hours INTEGER NOT NULL,
    carrier_status TEXT NOT NULL
);

CREATE TABLE dim_lane_rate_history (
    lane_rate_id TEXT PRIMARY KEY,
    carrier_id TEXT NOT NULL REFERENCES dim_carriers(carrier_id),
    corridor TEXT NOT NULL,
    effective_month TEXT NOT NULL,
    historical_rate_per_mile REAL NOT NULL
);

CREATE TABLE fact_vehicles (
    vehicle_id TEXT PRIMARY KEY,
    carrier_id TEXT NOT NULL REFERENCES dim_carriers(carrier_id),
    home_hub_id TEXT NOT NULL REFERENCES dim_hubs(hub_id),
    fleet_class TEXT NOT NULL,
    vehicle_status TEXT NOT NULL
);

CREATE TABLE fact_shipments (
    shipment_id TEXT PRIMARY KEY,
    origin_hub_id TEXT NOT NULL REFERENCES dim_hubs(hub_id),
    carrier_id TEXT NOT NULL REFERENCES dim_carriers(carrier_id),
    vehicle_id TEXT NOT NULL REFERENCES fact_vehicles(vehicle_id),
    dispatch_date TEXT NOT NULL,
    shipment_status TEXT NOT NULL,
    planned_miles REAL NOT NULL,
    base_freight_usd REAL NOT NULL,
    fuel_surcharge_usd REAL,
    detention_fee_usd REAL
);

CREATE TABLE fact_shipment_legs (
    leg_id TEXT PRIMARY KEY,
    shipment_id TEXT NOT NULL REFERENCES fact_shipments(shipment_id),
    leg_seq INTEGER NOT NULL,
    leg_type TEXT NOT NULL,
    leg_miles REAL NOT NULL,
    toll_usd REAL NOT NULL
);

CREATE TABLE raw_gps_pings (
    ping_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    ping_id TEXT NOT NULL,
    shipment_id TEXT NOT NULL REFERENCES fact_shipments(shipment_id),
    vehicle_id TEXT NOT NULL REFERENCES fact_vehicles(vehicle_id),
    ping_date TEXT NOT NULL,
    odometer_delta_miles REAL NOT NULL,
    ping_quality TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);

CREATE INDEX idx_raw_gps_pings_date ON raw_gps_pings(ping_date);

CREATE TABLE fact_claims (
    claim_id TEXT PRIMARY KEY,
    shipment_id TEXT NOT NULL REFERENCES fact_shipments(shipment_id),
    carrier_id TEXT NOT NULL REFERENCES dim_carriers(carrier_id),
    claim_date TEXT NOT NULL,
    claim_payout_usd REAL NOT NULL,
    claim_status TEXT NOT NULL
);
"""

_CORRIDORS: tuple[str, ...] = ("midwest", "northeast", "sunbelt", "pacific")
_HUB_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("Chicago Intermodal Terminal", "midwest", "mega", "active"),
    ("Columbus Relay Yard", "midwest", "regional", "active"),
    ("Newark Port Crossdock", "northeast", "mega", "active"),
    ("Allentown Freight Center", "northeast", "regional", "active"),
    ("Memphis Air-Road Hub", "sunbelt", "mega", "active"),
    ("Laredo Border Gateway", "sunbelt", "regional", "active"),
    ("Inland Empire Mega Hub", "pacific", "mega", "active"),
    ("Tacoma Drayage Terminal", "pacific", "regional", "active"),
    ("Kansas City Rail Yard", "midwest", "crossdock", "active"),
    ("Harrisburg Annex Dock", "northeast", "crossdock", "maintenance"),
    ("El Paso Staging Yard", "sunbelt", "crossdock", "maintenance"),
    ("Oakland Legacy Depot", "pacific", "crossdock", "decommissioned"),
)
_CARRIERS: tuple[tuple[str, str, str, float, int, str], ...] = (
    ("CAR-01", "Heartland Express Lines", "ftl", 2.45, 48, "active"),
    ("CAR-02", "Atlantic Intermodal Freight", "intermodal", 1.95, 72, "active"),
    ("CAR-03", "Cascade ColdChain Transport", "reefer", 3.15, 36, "active"),
    ("CAR-04", "Sunbelt Regional Haulers", "ltl", 2.20, 60, "active"),
    ("CAR-05", "Redwood Dedicated Fleet", "ftl", 2.65, 48, "active"),
    ("CAR-06", "Ironhorse Legacy Carriers", "ltl", 2.35, 72, "suspended"),
)
_FLEET_CLASSES: tuple[str, ...] = ("class8_dry", "class8_reefer", "flatbed", "box_26ft")
_LEG_TYPES: tuple[str, ...] = ("pickup", "linehaul", "relay", "final_mile")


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
name: logistics-fleet
description: "Freight & fleet logistics warehouse rules: active hub/carrier/shipment status filters, shipment-leg 1:M fan-out prevention, nullable fuel surcharge & detention fee handling, append-only GPS ping deduplication, historical lane rate costing, net freight margin formula, and claims reconciliation."
---

# Freight & Fleet Logistics Domain Rules (`logistics-fleet`)

Use these authoritative Freight & Fleet Operations warehouse definitions whenever
building, auditing, or fixing logistics and transportation queries.

## 1. Hub, Carrier & Shipment Eligibility Filters
- **Active hubs only**: Hub revenue, leg volume, and freight margin reports include only
  `dim_hubs.hub_status = 'active'`. Exclude `'maintenance'` and `'decommissioned'` hubs.
- **Active carriers only**: Qualifying revenue, verified GPS mileage, lane costing, and
  margin reports include only `dim_carriers.carrier_status = 'active'`. Exclude `'suspended'`
  carriers.
- **Qualifying shipments**: Include only `fact_shipments.shipment_status IN ('delivered', 'in_transit')`
  within the reporting month (`dispatch_date >= '<month_start>' AND dispatch_date < '<next_month_start>'`).
  Exclude `'cancelled'` and `'returned'` shipments.

## 2. Shipment Header vs. Leg 1:M Fan-Out Rule
- `fact_shipments` is at shipment-header grain (`base_freight_usd`, `fuel_surcharge_usd`,
  `detention_fee_usd`, `planned_miles`), while `fact_shipment_legs` has 2–4 rows per shipment
  (`pickup`, `linehaul`, `relay`, `final_mile`).
- **NEVER** sum `fact_shipments` monetary or planned-mile columns directly after joining
  `fact_shipment_legs`. Pre-aggregate leg counts or leg tolls (`SUM(toll_usd)`) by
  `shipment_id` in a CTE or subquery first.

## 3. Nullable Accessorial Columns (`fuel_surcharge_usd`, `detention_fee_usd`)
- `fact_shipments.fuel_surcharge_usd` is `NULL` when fuel surcharges are contractually waived.
- `fact_shipments.detention_fee_usd` is `NULL` when no dock detention occurred.
- **Total Freight Revenue USD** per qualifying shipment is strictly:
  `base_freight_usd + COALESCE(fuel_surcharge_usd, 0.0) + COALESCE(detention_fee_usd, 0.0)`
  Never add nullable accessorial columns without `COALESCE(..., 0.0)`, as SQL `NULL`
  propagation silently drops shipments from `SUM(...)`.

## 4. Append-Only GPS Telemetry Deduplication (`raw_gps_pings`)
- `raw_gps_pings` is an append-only telematics ingestion stream containing duplicate and
  superseding rows for the same `ping_id` (including quality downgrades such as `'valid'`
  superseded by `'spoofed'` or `'stale'`, and identical timestamps with corrected odometer readings).
- **Canonical dedup rule**: Deduplicate by `ping_id` **before** filtering `ping_quality`
  or aggregating:
  ```sql
  ROW_NUMBER() OVER (PARTITION BY ping_id ORDER BY ingested_at DESC, ping_seq DESC) = 1
  ```
- **Verified GPS pings**: Keep only deduplicated rows (`rn = 1`) with `ping_quality = 'valid'`
  and `ping_date >= '<month_start>' AND ping_date < '<next_month_start>'`. Exclude `'stale'`,
  `'spoofed'`, and `'dropped'`.

## 5. Historical Lane Rate Pricing (`dim_lane_rate_history`)
- `dim_carriers.current_rate_per_mile` is a mutable current tariff and MUST NOT be used for
  historical monthly cost calculations.
- Historical lane cost for reporting month `YYYY-MM` MUST join `dim_lane_rate_history` on
  `carrier_id`, `dim_hubs.corridor`, AND `effective_month = 'YYYY-MM'`, using
  `historical_rate_per_mile`:
  `planned_miles * historical_rate_per_mile`.

## 6. Net Freight Margin Formula (`net_freight_margin_usd`)
For reporting month `YYYY-MM` (`[month_start, next_month_start)`) and active hubs
(`dim_hubs.hub_status = 'active'`) with positive `gross_freight_usd`, aggregate each
component safely in separate CTEs before combining by `hub_id`:
1. `leg_tolls`: Pre-aggregate `SUM(toll_usd)` per `shipment_id` from `fact_shipment_legs`.
2. Qualifying shipments (`s.shipment_status IN ('delivered', 'in_transit')`,
   `c.carrier_status = 'active'`, `h.hub_status = 'active'`, `s.dispatch_date` in month)
   joined to `dim_lane_rate_history` on `(s.carrier_id, h.corridor, effective_month = 'YYYY-MM')`
   and `LEFT JOIN leg_tolls`:
   - `gross_freight_usd = ROUND(SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + COALESCE(s.detention_fee_usd, 0.0)), 2)`
   - `linehaul_cost_usd = ROUND(SUM(s.planned_miles * r.historical_rate_per_mile + COALESCE(lt.shipment_tolls_usd, 0.0)), 2)`
3. `settled_claims_usd`: Independently aggregate `fact_claims` (`claim_status = 'settled'`,
   `claim_date >= start AND claim_date < next_start`) joined to `fact_shipments` to map to
   `origin_hub_id`: `ROUND(SUM(cl.claim_payout_usd), 2)` grouped by `origin_hub_id`.
   Exclude `'denied'` and `'under_review'` claims.
4. `net_freight_margin_usd = ROUND(gross_freight_usd - linehaul_cost_usd - COALESCE(settled_claims_usd, 0.0), 2)`.

## 7. Carrier Planned vs. Verified GPS Mileage Reconciliation
For reporting month `YYYY-MM` and active carriers (`dim_carriers.carrier_status = 'active'`)
with positive `planned_miles`:
- `planned_miles`: `ROUND(SUM(s.planned_miles), 2)` over qualifying shipments (`s.shipment_status IN ('delivered', 'in_transit')`, `h.hub_status = 'active'`, `s.dispatch_date` in month) grouped by `s.carrier_id`.
- `verified_gps_miles`: Deduplicate `raw_gps_pings` by `ping_id` (`ingested_at DESC, ping_seq DESC`), keep `rn = 1 AND ping_quality = 'valid'` with `ping_date` in month, join `fact_shipments s`, and sum `odometer_delta_miles` per `s.carrier_id`.
- `mileage_variance_miles = ROUND(COALESCE(verified_gps_miles, 0.0) - planned_miles, 2)`.

## 8. Rounding & Ranking Convention
- Round all USD and mileage outputs to 2 decimal places (`ROUND(..., 2)`).
- Order ranking reports by primary numeric metric `DESC`, tie-broken by entity ID `ASC`.
"""


class LogisticsFleetDomain(BaseWarehouseDomain):
    """Training-only v3 domain for Freight & Fleet Logistics (8 tables)."""

    domain_id = "logistics_fleet"
    vertical = "freight_fleet_logistics"
    skill_name = "logistics-fleet"
    skill_description = (
        "Freight & fleet logistics warehouse rules: active hub/carrier/shipment status filters, "
        "shipment-leg 1:M fan-out prevention, nullable fuel surcharge & detention fee handling, "
        "append-only GPS ping deduplication, historical lane rate costing, net freight margin "
        "formula, and claims reconciliation."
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

        rng = random.Random(seed * 10009 + 51517)
        if target_ym is None:
            ym, target_start, target_next = choose_month(rng)
        else:
            ym, target_start, target_next = _month_bounds(target_ym)

        prev2_ym = _shift_month(ym, -2)
        prev_ym = _shift_month(ym, -1)
        next_ym = _shift_month(ym, 1)
        all_months = (prev2_ym, prev_ym, ym, next_ym)

        conn.executescript(_DDL)

        # 1. dim_hubs (12 hubs: 9 active, 2 maintenance, 1 decommissioned)
        hub_rows: list[tuple[str, str, str, str, str]] = []
        active_hubs: list[dict[str, Any]] = []
        inactive_hubs: list[dict[str, Any]] = []
        hub_map: dict[str, dict[str, Any]] = {}
        for idx, (hname, corridor, tier, status) in enumerate(_HUB_SPECS, start=1):
            hid = f"HUB-{idx:04d}"
            rec = {
                "hub_id": hid,
                "hub_name": hname,
                "corridor": corridor,
                "hub_tier": tier,
                "hub_status": status,
            }
            hub_rows.append((hid, hname, corridor, tier, status))
            hub_map[hid] = rec
            if status == "active":
                active_hubs.append(rec)
            else:
                inactive_hubs.append(rec)
        conn.executemany("INSERT INTO dim_hubs VALUES (?, ?, ?, ?, ?)", hub_rows)

        # 2. dim_carriers (6 carriers: 5 active, 1 suspended) & 3. dim_lane_rate_history
        target_carrier_idx = rng.randrange(5)  # among active carriers
        active_carriers: list[str] = []
        suspended_carriers: list[str] = []
        carrier_status_map: dict[str, str] = {}
        hist_rates: dict[tuple[str, str, str], float] = {}
        lr_counter = 1
        corridor_mult = {"midwest": 0.96, "northeast": 1.14, "sunbelt": 0.92, "pacific": 1.10}

        for c_idx, (cid, cname, mode, base_rate, sla_hrs, cstatus) in enumerate(_CARRIERS):
            carrier_status_map[cid] = cstatus
            if cstatus == "active":
                active_carriers.append(cid)
            else:
                suspended_carriers.append(cid)

            carrier_jitter = rng.uniform(0.92, 1.08)
            ym_base = round(base_rate * carrier_jitter, 2)
            if bug_class == "historical_vs_current" and c_idx == target_carrier_idx:
                cur_rate = round(ym_base * rng.uniform(1.38, 1.56), 2)
            else:
                cur_rate = round(ym_base * rng.uniform(1.14, 1.28), 2)

            conn.execute(
                "INSERT INTO dim_carriers VALUES (?, ?, ?, ?, ?, ?)",
                (cid, cname, mode, cur_rate, sla_hrs, cstatus),
            )

            for corr in _CORRIDORS:
                ym_lane_rate = round(ym_base * corridor_mult[corr] * rng.uniform(0.96, 1.04), 2)
                for m_offset, m_ym in enumerate(all_months):
                    if m_ym == ym:
                        m_rate = ym_lane_rate
                    elif m_offset < 2:
                        m_rate = round(ym_lane_rate * rng.uniform(0.91, 0.98), 2)
                    else:
                        m_rate = round(ym_lane_rate * rng.uniform(1.06, 1.15), 2)
                    hist_rates[(cid, corr, m_ym)] = m_rate
                    conn.execute(
                        "INSERT INTO dim_lane_rate_history VALUES (?, ?, ?, ?, ?)",
                        (f"LR-{lr_counter:04d}", cid, corr, m_ym, m_rate),
                    )
                    lr_counter += 1

        # 4. fact_vehicles (36 vehicles: 6 per carrier)
        vehicles_by_carrier: dict[str, list[str]] = {c[0]: [] for c in _CARRIERS}
        veh_rows: list[tuple[str, str, str, str, str]] = []
        v_counter = 1
        all_hub_ids = [h["hub_id"] for h in active_hubs + inactive_hubs]
        for cid, *_ in _CARRIERS:
            for j in range(6):
                vid = f"TRK-{v_counter:04d}"
                v_counter += 1
                home_hub = all_hub_ids[(v_counter + j) % len(all_hub_ids)]
                fclass = _FLEET_CLASSES[(v_counter + j) % len(_FLEET_CLASSES)]
                vstat = "in_service" if j < 4 else ("maintenance" if j == 4 else "retired")
                veh_rows.append((vid, cid, home_hub, fclass, vstat))
                vehicles_by_carrier[cid].append(vid)
        conn.executemany("INSERT INTO fact_vehicles VALUES (?, ?, ?, ?, ?)", veh_rows)

        # 5. fact_shipments & 6. fact_shipment_legs
        shipments: list[dict[str, Any]] = []
        shp_counter = 1
        leg_counter = 1

        def _create_shipment(
            hub: dict[str, Any],
            cid: str,
            m_ym: str,
            s_status: str,
            *,
            force_null_fuel: bool | None = None,
            force_null_detention: bool | None = None,
            min_legs: int = 2,
        ) -> dict[str, Any]:
            nonlocal shp_counter, leg_counter
            sid = f"SHP-{shp_counter:05d}"
            shp_counter += 1
            vid = rng.choice(vehicles_by_carrier[cid])
            disp_date = _rand_date_in_month(rng, m_ym)
            n_legs = rng.randint(min_legs, 4)

            leg_rows: list[tuple[str, str, int, str, float, float]] = []
            planned_miles = 0.0
            total_tolls = 0.0
            for l_seq in range(1, n_legs + 1):
                lid = f"LEG-{leg_counter:06d}"
                leg_counter += 1
                ltype = _LEG_TYPES[min(l_seq - 1, len(_LEG_TYPES) - 1)]
                lmiles = round(rng.uniform(45.0, 290.0), 2)
                ltoll = round(rng.uniform(12.0, 68.0), 2)
                planned_miles += lmiles
                total_tolls += ltoll
                leg_rows.append((lid, sid, l_seq, ltype, lmiles, ltoll))
            planned_miles = round(planned_miles, 2)
            total_tolls = round(total_tolls, 2)

            lane_rate = hist_rates[(cid, hub["corridor"], m_ym)]
            base_cost = planned_miles * lane_rate + total_tolls
            base_freight = round(base_cost * rng.uniform(1.48, 1.92), 2)

            if force_null_fuel is True:
                fuel_sur: float | None = None
            elif force_null_fuel is False:
                fuel_sur = round(base_freight * rng.uniform(0.06, 0.14), 2)
            else:
                fuel_sur = None if rng.random() < 0.45 else round(base_freight * rng.uniform(0.06, 0.14), 2)

            if force_null_detention is True:
                det_fee: float | None = None
            elif force_null_detention is False:
                det_fee = round(rng.uniform(75.0, 260.0), 2)
            else:
                det_fee = None if rng.random() < 0.55 else round(rng.uniform(75.0, 260.0), 2)

            conn.execute(
                "INSERT INTO fact_shipments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    sid,
                    hub["hub_id"],
                    cid,
                    vid,
                    disp_date,
                    s_status,
                    planned_miles,
                    base_freight,
                    fuel_sur,
                    det_fee,
                ),
            )
            conn.executemany(
                "INSERT INTO fact_shipment_legs VALUES (?, ?, ?, ?, ?, ?)",
                leg_rows,
            )
            rec = {
                "shipment_id": sid,
                "origin_hub_id": hub["hub_id"],
                "hub_status": hub["hub_status"],
                "corridor": hub["corridor"],
                "carrier_id": cid,
                "carrier_status": carrier_status_map[cid],
                "vehicle_id": vid,
                "dispatch_date": disp_date,
                "dispatch_month": m_ym,
                "shipment_status": s_status,
                "planned_miles": planned_miles,
                "base_freight_usd": base_freight,
                "fuel_surcharge_usd": fuel_sur,
                "detention_fee_usd": det_fee,
                "leg_count": n_legs,
                "total_tolls": total_tolls,
            }
            shipments.append(rec)
            return rec

        # Surrounding months across all hubs & carriers
        for m_ym in (prev2_ym, prev_ym, next_ym):
            for h_idx, hub in enumerate(active_hubs + inactive_hubs):
                n_s = rng.randint(2, 4)
                for j in range(n_s):
                    cid = active_carriers[(h_idx + j) % len(active_carriers)] if rng.random() < 0.85 else suspended_carriers[0]
                    st = rng.choices(("delivered", "in_transit", "cancelled", "returned"), weights=(55, 25, 10, 10))[0]
                    _create_shipment(hub, cid, m_ym, st, min_legs=2)

        # Target month ym: rich deterministic coverage for every bug class!
        for h_idx, hub in enumerate(active_hubs):
            # 5 qualifying active-carrier shipments per active hub with explicit NULL / non-NULL matrix
            null_combos = (
                (True, True),
                (True, False),
                (False, True),
                (False, False),
                (False, False),
            )
            for j, (nf, nd) in enumerate(null_combos):
                cid = active_carriers[(h_idx + j) % len(active_carriers)]
                st = "delivered" if j < 3 else "in_transit"
                _create_shipment(
                    hub,
                    cid,
                    ym,
                    st,
                    force_null_fuel=nf,
                    force_null_detention=nd,
                    min_legs=2,
                )
            # Inject cancelled and returned leak shipments on active hubs
            _create_shipment(hub, active_carriers[h_idx % len(active_carriers)], ym, "cancelled", force_null_fuel=False, force_null_detention=False, min_legs=2)
            _create_shipment(hub, active_carriers[(h_idx + 1) % len(active_carriers)], ym, "returned", force_null_fuel=False, force_null_detention=False, min_legs=2)
            # Inject suspended-carrier delivered shipment on active hub (catches missing carrier_status filter)
            _create_shipment(hub, suspended_carriers[0], ym, "delivered", force_null_fuel=False, force_null_detention=False, min_legs=2)

        # Inactive hubs (maintenance / decommissioned) also have delivered shipments in ym
        for h_idx, hub in enumerate(inactive_hubs):
            for j in range(3):
                cid = active_carriers[(h_idx + j) % len(active_carriers)]
                _create_shipment(hub, cid, ym, "delivered", force_null_fuel=False, force_null_detention=False, min_legs=2)

        # 7. raw_gps_pings (append-only, duplicates, superseding ping_quality, indexed ping_date)
        ping_counter = 1

        def _ingest_ping(
            ping_id: str,
            shp: dict[str, Any],
            pdate: str,
            miles: float,
            quality: str,
            ingested_at: str,
        ) -> None:
            conn.execute(
                "INSERT INTO raw_gps_pings "
                "(ping_id, shipment_id, vehicle_id, ping_date, odometer_delta_miles, ping_quality, ingested_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (ping_id, shp["shipment_id"], shp["vehicle_id"], pdate, miles, quality, ingested_at),
            )

        for idx, shp in enumerate(shipments):
            m_ym = shp["dispatch_month"]
            n_pings = 2 if (m_ym == ym and idx % 2 == 0) else 1
            for p_part in range(n_pings):
                pid = f"PNG-{ping_counter:05d}"
                ping_counter += 1
                pdate = _rand_date_in_month(rng, m_ym)
                seg_miles = round(shp["planned_miles"] * rng.uniform(0.32, 0.58) / n_pings, 2)

                pattern = (ping_counter + idx) % 8
                if pattern == 0:
                    # Valid then superseded by spoofed! (Tests dedup BEFORE status filter!)
                    _ingest_ping(pid, shp, pdate, seg_miles, "valid", f"{pdate}T09:00:00Z")
                    _ingest_ping(pid, shp, pdate, seg_miles, "spoofed", f"{pdate}T14:20:00Z")
                elif pattern in (1, 2):
                    # Duplicate ingestion of valid ping (latest ingested_at wins)
                    stale_m = round(seg_miles * 0.88, 2)
                    _ingest_ping(pid, shp, pdate, stale_m, "stale", f"{pdate}T07:30:00Z")
                    _ingest_ping(pid, shp, pdate, seg_miles, "valid", f"{pdate}T10:15:00Z")
                    _ingest_ping(pid, shp, pdate, seg_miles, "valid", f"{pdate}T12:45:00Z")
                elif pattern == 3:
                    # Tie on ingested_at broken by max(ping_seq) with corrected mileage!
                    ts = f"{pdate}T15:00:00Z"
                    _ingest_ping(pid, shp, pdate, round(seg_miles * 0.80, 2), "valid", ts)
                    _ingest_ping(pid, shp, pdate, seg_miles, "valid", ts)
                elif pattern == 4:
                    _ingest_ping(pid, shp, pdate, seg_miles, "stale", f"{pdate}T11:00:00Z")
                elif pattern == 5:
                    _ingest_ping(pid, shp, pdate, seg_miles, "dropped", f"{pdate}T11:30:00Z")
                else:
                    _ingest_ping(pid, shp, pdate, seg_miles, "valid", f"{pdate}T10:00:00Z")

        # 8. fact_claims (cargo claims across months; guarantee settled + non-settled per active hub in ym)
        clm_counter = 1
        ym_qual_by_hub: dict[str, list[dict[str, Any]]] = {h["hub_id"]: [] for h in active_hubs}
        for shp in shipments:
            if (
                shp["dispatch_month"] == ym
                and shp["hub_status"] == "active"
                and shp["carrier_status"] == "active"
                and shp["shipment_status"] in ("delivered", "in_transit")
            ):
                ym_qual_by_hub[shp["origin_hub_id"]].append(shp)

        for hid, h_shps in ym_qual_by_hub.items():
            # First shipment gets 2 settled claims (tests M:N independence vs fact_shipment_legs!)
            s0 = h_shps[0]
            for _ in range(2):
                cid_str = f"CLM-{clm_counter:05d}"
                clm_counter += 1
                cdate = _rand_date_in_month(rng, ym)
                payout = round(min(s0["base_freight_usd"] * rng.uniform(0.04, 0.09), 240.0), 2)
                conn.execute(
                    "INSERT INTO fact_claims VALUES (?, ?, ?, ?, ?, ?)",
                    (cid_str, s0["shipment_id"], s0["carrier_id"], cdate, payout, "settled"),
                )
            # Second shipment gets denied + under_review claims (tests claim_status filter!)
            s1 = h_shps[1]
            for bad_st in ("denied", "under_review"):
                cid_str = f"CLM-{clm_counter:05d}"
                clm_counter += 1
                cdate = _rand_date_in_month(rng, ym)
                payout = round(rng.uniform(95.0, 310.0), 2)
                conn.execute(
                    "INSERT INTO fact_claims VALUES (?, ?, ?, ?, ?, ?)",
                    (cid_str, s1["shipment_id"], s1["carrier_id"], cdate, payout, bad_st),
                )

        # Additional claims across surrounding months
        for idx, shp in enumerate(shipments):
            if shp["dispatch_month"] != ym and idx % 4 == 0:
                cid_str = f"CLM-{clm_counter:05d}"
                clm_counter += 1
                cdate = _rand_date_in_month(rng, shp["dispatch_month"])
                st = ("settled", "denied", "under_review")[idx % 3]
                payout = round(rng.uniform(60.0, 280.0), 2)
                conn.execute(
                    "INSERT INTO fact_claims VALUES (?, ?, ?, ?, ?, ?)",
                    (cid_str, shp["shipment_id"], shp["carrier_id"], cdate, payout, st),
                )

        conn.commit()

        # Select deterministic lookup / group-by metadata targets
        ym_active_shps = [
            s for s in shipments if s["dispatch_month"] == ym and s["hub_status"] == "active"
        ]
        lookup_shp = ym_active_shps[rng.randrange(len(ym_active_shps))]
        target_corridor = _CORRIDORS[rng.randrange(len(_CORRIDORS))]

        return {
            "target_ym": ym,
            "target_start": target_start,
            "target_next": target_next,
            "lookup_shipment_id": lookup_shp["shipment_id"],
            "lookup_hub_id": lookup_shp["origin_hub_id"],
            "lookup_shipment_status": lookup_shp["shipment_status"],
            "lookup_leg_count": lookup_shp["leg_count"],
            "target_corridor": target_corridor,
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
            report_name = f"Monthly Hub Freight Revenue & Leg Volume ({ym})"
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    h.hub_id,\n"
                    f"    h.hub_name,\n"
                    f"    COUNT(l.leg_id) AS leg_count,\n"
                    f"    ROUND(SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + COALESCE(s.detention_fee_usd, 0.0)), 2) AS total_freight_revenue_usd\n"
                    f"FROM fact_shipments s\n"
                    f"JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                    f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                    f"JOIN fact_shipment_legs l ON l.shipment_id = s.shipment_id\n"
                    f"WHERE h.hub_status = 'active'\n"
                    f"  AND c.carrier_status = 'active'\n"
                    f"  AND s.shipment_status IN ('delivered', 'in_transit')\n"
                    f"  AND s.dispatch_date >= '{start}'\n"
                    f"  AND s.dispatch_date < '{nxt}'\n"
                    f"GROUP BY h.hub_id, h.hub_name\n"
                    f"ORDER BY total_freight_revenue_usd DESC, h.hub_id ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"WITH qual_shps AS (\n"
                    f"    SELECT s.shipment_id, s.origin_hub_id, s.carrier_id, s.base_freight_usd, s.fuel_surcharge_usd, s.detention_fee_usd\n"
                    f"    FROM fact_shipments s\n"
                    f"    WHERE s.shipment_status IN ('delivered', 'in_transit')\n"
                    f"      AND s.dispatch_date >= '{start}'\n"
                    f"      AND s.dispatch_date < '{nxt}'\n"
                    f")\n"
                    f"SELECT\n"
                    f"    h.hub_id,\n"
                    f"    h.hub_name,\n"
                    f"    COUNT(fl.leg_id) AS leg_count,\n"
                    f"    ROUND(SUM(qs.base_freight_usd + COALESCE(qs.fuel_surcharge_usd, 0.0) + COALESCE(qs.detention_fee_usd, 0.0)), 2) AS total_freight_revenue_usd\n"
                    f"FROM qual_shps qs\n"
                    f"INNER JOIN dim_hubs h ON h.hub_id = qs.origin_hub_id\n"
                    f"INNER JOIN dim_carriers c ON c.carrier_id = qs.carrier_id\n"
                    f"INNER JOIN fact_shipment_legs fl ON fl.shipment_id = qs.shipment_id\n"
                    f"WHERE h.hub_status = 'active'\n"
                    f"  AND c.carrier_status = 'active'\n"
                    f"GROUP BY h.hub_id, h.hub_name\n"
                    f"ORDER BY total_freight_revenue_usd DESC, h.hub_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"SELECT\n"
                    f"    hub.hub_id,\n"
                    f"    hub.hub_name,\n"
                    f"    COUNT(legs.leg_id) AS leg_count,\n"
                    f"    ROUND(SUM(shp.base_freight_usd + COALESCE(shp.fuel_surcharge_usd, 0.0) + COALESCE(shp.detention_fee_usd, 0.0)), 2) AS total_freight_revenue_usd\n"
                    f"FROM dim_hubs hub\n"
                    f"JOIN fact_shipments shp ON shp.origin_hub_id = hub.hub_id\n"
                    f"JOIN dim_carriers car ON car.carrier_id = shp.carrier_id\n"
                    f"LEFT JOIN fact_shipment_legs legs ON legs.shipment_id = shp.shipment_id\n"
                    f"WHERE hub.hub_status = 'active'\n"
                    f"  AND car.carrier_status = 'active'\n"
                    f"  AND shp.shipment_status IN ('delivered', 'in_transit')\n"
                    f"  AND shp.dispatch_date >= '{start}'\n"
                    f"  AND shp.dispatch_date < '{nxt}'\n"
                    f"GROUP BY hub.hub_id, hub.hub_name\n"
                    f"ORDER BY total_freight_revenue_usd DESC, hub.hub_id ASC;\n"
                )

            fixed_sql = (
                f"WITH leg_counts AS (\n"
                f"    SELECT shipment_id, COUNT(*) AS shp_leg_count\n"
                f"    FROM fact_shipment_legs\n"
                f"    GROUP BY shipment_id\n"
                f")\n"
                f"SELECT\n"
                f"    h.hub_id,\n"
                f"    h.hub_name,\n"
                f"    SUM(COALESCE(lc.shp_leg_count, 0)) AS leg_count,\n"
                f"    ROUND(SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + COALESCE(s.detention_fee_usd, 0.0)), 2) AS total_freight_revenue_usd\n"
                f"FROM fact_shipments s\n"
                f"JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                f"LEFT JOIN leg_counts lc ON lc.shipment_id = s.shipment_id\n"
                f"WHERE h.hub_status = 'active'\n"
                f"  AND c.carrier_status = 'active'\n"
                f"  AND s.shipment_status IN ('delivered', 'in_transit')\n"
                f"  AND s.dispatch_date >= '{start}'\n"
                f"  AND s.dispatch_date < '{nxt}'\n"
                f"GROUP BY h.hub_id, h.hub_name\n"
                f"ORDER BY total_freight_revenue_usd DESC, h.hub_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][3])
            evidence_sql = (
                f"SELECT s.origin_hub_id AS hub_id, "
                f"ROUND(SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + COALESCE(s.detention_fee_usd, 0.0)), 2) AS total_freight_revenue_usd "
                f"FROM fact_shipments s "
                f"JOIN dim_hubs h ON h.hub_id = s.origin_hub_id "
                f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id "
                f"WHERE s.origin_hub_id = '{top_entity}' AND h.hub_status = 'active' "
                f"AND c.carrier_status = 'active' AND s.shipment_status IN ('delivered', 'in_transit') "
                f"AND s.dispatch_date >= '{start}' AND s.dispatch_date < '{nxt}' "
                f"GROUP BY s.origin_hub_id"
            )
            title = f"Inflated Hub Freight Totals in {report_name}"
            body = self._render_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="total_freight_revenue_usd DESC, hub_id ASC",
                detailed_text=(
                    f"Freight Finance noticed that `queries/failing_query.sql` reports `total_freight_revenue_usd` "
                    f"for `{ym}` at 2x–4x the true shipment totals. The query joins `fact_shipments` "
                    f"(`base_freight_usd`, `fuel_surcharge_usd`, `detention_fee_usd`) directly to "
                    f"`fact_shipment_legs` before summing header-level freight revenue.\n\n"
                    f"Fix the fan-out bug for `{ym}` while keeping `leg_count` accurate per active hub, and "
                    f"report the top hub's `hub_id` (`affected_entity_id`) and true `total_freight_revenue_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) overstates hub freight revenue "
                    f"for `{ym}` by multiples whenever multi-leg linehaul shipments are included.\n\n"
                    f"Diagnose and fix the query per freight logistics rules, then report the top hub's "
                    f"`hub_id` (`affected_entity_id`) and corrected `total_freight_revenue_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Regional Dispatch flagged that our `{ym}` hub freight revenue totals look two to "
                    f"four times higher than billed freight settlements, especially on multi-stop corridors.\n\n"
                    f"Deliver the accurate `{ym}` active-hub freight revenue and leg volume leaderboard, "
                    f"and report the top hub (`affected_entity_id` = `hub_id`) and its true "
                    f"`total_freight_revenue_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "status_leak":
            report_name = f"Monthly Active Hub Qualifying Shipment Revenue ({ym})"
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    h.hub_id,\n"
                    f"    h.hub_name,\n"
                    f"    COUNT(s.shipment_id) AS qualifying_shipments,\n"
                    f"    ROUND(SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + COALESCE(s.detention_fee_usd, 0.0)), 2) AS qualifying_freight_usd\n"
                    f"FROM fact_shipments s\n"
                    f"JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                    f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                    f"WHERE s.shipment_status != 'cancelled'\n"
                    f"  AND s.dispatch_date >= '{start}'\n"
                    f"  AND s.dispatch_date < '{nxt}'\n"
                    f"GROUP BY h.hub_id, h.hub_name\n"
                    f"ORDER BY qualifying_freight_usd DESC, h.hub_id ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"SELECT\n"
                    f"    h.hub_id,\n"
                    f"    h.hub_name,\n"
                    f"    COUNT(s.shipment_id) AS qualifying_shipments,\n"
                    f"    ROUND(SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + COALESCE(s.detention_fee_usd, 0.0)), 2) AS qualifying_freight_usd\n"
                    f"FROM fact_shipments s\n"
                    f"JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                    f"WHERE h.hub_status = 'active'\n"
                    f"  AND s.shipment_status IN ('delivered', 'in_transit', 'returned')\n"
                    f"  AND s.dispatch_date >= '{start}'\n"
                    f"  AND s.dispatch_date < '{nxt}'\n"
                    f"GROUP BY h.hub_id, h.hub_name\n"
                    f"ORDER BY qualifying_freight_usd DESC, h.hub_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"SELECT\n"
                    f"    h.hub_id,\n"
                    f"    h.hub_name,\n"
                    f"    COUNT(s.shipment_id) AS qualifying_shipments,\n"
                    f"    ROUND(SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + COALESCE(s.detention_fee_usd, 0.0)), 2) AS qualifying_freight_usd\n"
                    f"FROM fact_shipments s\n"
                    f"JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                    f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                    f"WHERE h.hub_status IN ('active', 'maintenance')\n"
                    f"  AND s.shipment_status IN ('delivered', 'in_transit')\n"
                    f"  AND s.dispatch_date >= '{start}'\n"
                    f"  AND s.dispatch_date < '{nxt}'\n"
                    f"GROUP BY h.hub_id, h.hub_name\n"
                    f"ORDER BY qualifying_freight_usd DESC, h.hub_id ASC;\n"
                )

            fixed_sql = (
                f"SELECT\n"
                f"    h.hub_id,\n"
                f"    h.hub_name,\n"
                f"    COUNT(s.shipment_id) AS qualifying_shipments,\n"
                f"    ROUND(SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + COALESCE(s.detention_fee_usd, 0.0)), 2) AS qualifying_freight_usd\n"
                f"FROM fact_shipments s\n"
                f"JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                f"WHERE h.hub_status = 'active'\n"
                f"  AND c.carrier_status = 'active'\n"
                f"  AND s.shipment_status IN ('delivered', 'in_transit')\n"
                f"  AND s.dispatch_date >= '{start}'\n"
                f"  AND s.dispatch_date < '{nxt}'\n"
                f"GROUP BY h.hub_id, h.hub_name\n"
                f"ORDER BY qualifying_freight_usd DESC, h.hub_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][3])
            evidence_sql = (
                f"SELECT h.hub_id, "
                f"ROUND(SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + COALESCE(s.detention_fee_usd, 0.0)), 2) AS qualifying_freight_usd "
                f"FROM fact_shipments s "
                f"JOIN dim_hubs h ON h.hub_id = s.origin_hub_id "
                f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id "
                f"WHERE h.hub_id = '{top_entity}' AND h.hub_status = 'active' "
                f"AND c.carrier_status = 'active' AND s.shipment_status IN ('delivered', 'in_transit') "
                f"AND s.dispatch_date >= '{start}' AND s.dispatch_date < '{nxt}' "
                f"GROUP BY h.hub_id"
            )
            title = f"Non-Qualifying Shipments & Inactive Hubs Leaking into {report_name}"
            body = self._render_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="qualifying_freight_usd DESC, hub_id ASC",
                detailed_text=(
                    f"Network Operations flagged `queries/failing_query.sql` for `{ym}`: cancelled or returned "
                    f"shipments, inactive hubs (`dim_hubs.hub_status`), and/or suspended carriers "
                    f"(`dim_carriers.carrier_status`) are leaking into qualifying hub freight totals.\n\n"
                    f"Apply the authoritative active hub, active carrier, and qualifying shipment status filters "
                    f"for `{ym}`, and report the top hub's `hub_id` (`affected_entity_id`) and true "
                    f"`qualifying_freight_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"Operations Finance flagged `{report_name}` (`queries/failing_query.sql`) for `{ym}`: "
                    f"inactive terminals, suspended carriers, and non-qualifying loads are still appearing in the totals.\n\n"
                    f"Fix the eligibility filters per logistics rules and report the top hub's `hub_id` "
                    f"(`affected_entity_id`) and true `qualifying_freight_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Auditors noticed that our `{ym}` active-hub freight revenue report includes closed or "
                    f"maintenance yards, suspended haulers, and returned or cancelled loads.\n\n"
                    f"Check the official fleet eligibility rules, produce the cleaned `{ym}` qualifying freight "
                    f"leaderboard by hub, and report the top hub (`affected_entity_id` = `hub_id`) and its true "
                    f"`qualifying_freight_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "null_propagation":
            report_name = f"Monthly Hub Accessorial-Adjusted Freight Revenue ({ym})"
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    h.hub_id,\n"
                    f"    h.hub_name,\n"
                    f"    COUNT(s.shipment_id) AS shipment_count,\n"
                    f"    ROUND(SUM(s.base_freight_usd + s.fuel_surcharge_usd + s.detention_fee_usd), 2) AS total_freight_revenue_usd\n"
                    f"FROM fact_shipments s\n"
                    f"JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                    f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                    f"WHERE h.hub_status = 'active'\n"
                    f"  AND c.carrier_status = 'active'\n"
                    f"  AND s.shipment_status IN ('delivered', 'in_transit')\n"
                    f"  AND s.dispatch_date >= '{start}'\n"
                    f"  AND s.dispatch_date < '{nxt}'\n"
                    f"GROUP BY h.hub_id, h.hub_name\n"
                    f"ORDER BY total_freight_revenue_usd DESC, h.hub_id ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"SELECT\n"
                    f"    h.hub_id,\n"
                    f"    h.hub_name,\n"
                    f"    COUNT(s.shipment_id) AS shipment_count,\n"
                    f"    ROUND(SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + s.detention_fee_usd), 2) AS total_freight_revenue_usd\n"
                    f"FROM fact_shipments s\n"
                    f"JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                    f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                    f"WHERE h.hub_status = 'active'\n"
                    f"  AND c.carrier_status = 'active'\n"
                    f"  AND s.shipment_status IN ('delivered', 'in_transit')\n"
                    f"  AND s.dispatch_date >= '{start}'\n"
                    f"  AND s.dispatch_date < '{nxt}'\n"
                    f"GROUP BY h.hub_id, h.hub_name\n"
                    f"ORDER BY total_freight_revenue_usd DESC, h.hub_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"SELECT\n"
                    f"    h.hub_id,\n"
                    f"    h.hub_name,\n"
                    f"    COUNT(s.shipment_id) AS shipment_count,\n"
                    f"    ROUND(SUM(s.base_freight_usd + s.fuel_surcharge_usd + COALESCE(s.detention_fee_usd, 0.0)), 2) AS total_freight_revenue_usd\n"
                    f"FROM fact_shipments s\n"
                    f"JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                    f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                    f"WHERE h.hub_status = 'active'\n"
                    f"  AND c.carrier_status = 'active'\n"
                    f"  AND s.shipment_status IN ('delivered', 'in_transit')\n"
                    f"  AND s.dispatch_date >= '{start}'\n"
                    f"  AND s.dispatch_date < '{nxt}'\n"
                    f"GROUP BY h.hub_id, h.hub_name\n"
                    f"ORDER BY total_freight_revenue_usd DESC, h.hub_id ASC;\n"
                )

            fixed_sql = (
                f"SELECT\n"
                f"    h.hub_id,\n"
                f"    h.hub_name,\n"
                f"    COUNT(s.shipment_id) AS shipment_count,\n"
                f"    ROUND(SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + COALESCE(s.detention_fee_usd, 0.0)), 2) AS total_freight_revenue_usd\n"
                f"FROM fact_shipments s\n"
                f"JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                f"WHERE h.hub_status = 'active'\n"
                f"  AND c.carrier_status = 'active'\n"
                f"  AND s.shipment_status IN ('delivered', 'in_transit')\n"
                f"  AND s.dispatch_date >= '{start}'\n"
                f"  AND s.dispatch_date < '{nxt}'\n"
                f"GROUP BY h.hub_id, h.hub_name\n"
                f"ORDER BY total_freight_revenue_usd DESC, h.hub_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][3])
            evidence_sql = (
                f"SELECT h.hub_id, "
                f"ROUND(SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + COALESCE(s.detention_fee_usd, 0.0)), 2) AS total_freight_revenue_usd "
                f"FROM fact_shipments s "
                f"JOIN dim_hubs h ON h.hub_id = s.origin_hub_id "
                f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id "
                f"WHERE h.hub_id = '{top_entity}' AND h.hub_status = 'active' "
                f"AND c.carrier_status = 'active' AND s.shipment_status IN ('delivered', 'in_transit') "
                f"AND s.dispatch_date >= '{start}' AND s.dispatch_date < '{nxt}' "
                f"GROUP BY h.hub_id"
            )
            title = f"Understated Hub Freight Revenue Due to Missing Accessorial NULL Handling ({ym})"
            body = self._render_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="total_freight_revenue_usd DESC, hub_id ASC",
                detailed_text=(
                    f"Settlement Analytics noticed that `queries/failing_query.sql` severely understates "
                    f"`total_freight_revenue_usd` for `{ym}` even though `shipment_count` is right: "
                    f"`fact_shipments.fuel_surcharge_usd` and `fact_shipments.detention_fee_usd` are nullable, "
                    f"so bare addition silently drops loads with waived fuel surcharges or zero detention from `SUM(...)`.\n\n"
                    f"Fix the NULL arithmetic for `{ym}` and report the top hub's `hub_id` (`affected_entity_id`) "
                    f"and true `total_freight_revenue_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) reports way too little revenue for `{ym}` "
                    f"relative to its own `shipment_count`—loads without fuel surcharges or detention fees vanish from the sum.\n\n"
                    f"Fix the query per logistics rules and report the top hub's `hub_id` (`affected_entity_id`) "
                    f"and true `total_freight_revenue_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Freight Billing flagged that our `{ym}` hub revenue totals are missing more than half of "
                    f"clean, on-time shipments that had no detention charges or had fuel surcharges waived.\n\n"
                    f"Produce the accurate `{ym}` active-hub shipment counts and accessorial-adjusted freight "
                    f"revenue totals, and report the top hub (`affected_entity_id` = `hub_id`) and its true "
                    f"`total_freight_revenue_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "duplicate_ingestion":
            report_name = f"Monthly Verified GPS Mileage by Carrier ({ym})"
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    c.carrier_id,\n"
                    f"    c.carrier_name,\n"
                    f"    COUNT(p.ping_id) AS valid_ping_count,\n"
                    f"    ROUND(SUM(p.odometer_delta_miles), 2) AS verified_miles\n"
                    f"FROM raw_gps_pings p\n"
                    f"JOIN fact_shipments s ON s.shipment_id = p.shipment_id\n"
                    f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                    f"WHERE c.carrier_status = 'active'\n"
                    f"  AND p.ping_quality = 'valid'\n"
                    f"  AND p.ping_date >= '{start}'\n"
                    f"  AND p.ping_date < '{nxt}'\n"
                    f"GROUP BY c.carrier_id, c.carrier_name\n"
                    f"ORDER BY verified_miles DESC, c.carrier_id ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"WITH valid_only AS (\n"
                    f"    SELECT\n"
                    f"        ping_id,\n"
                    f"        shipment_id,\n"
                    f"        odometer_delta_miles,\n"
                    f"        ROW_NUMBER() OVER (PARTITION BY ping_id ORDER BY ingested_at DESC, ping_seq DESC) AS rn\n"
                    f"    FROM raw_gps_pings\n"
                    f"    WHERE ping_quality = 'valid'\n"
                    f"      AND ping_date >= '{start}'\n"
                    f"      AND ping_date < '{nxt}'\n"
                    f")\n"
                    f"SELECT\n"
                    f"    c.carrier_id,\n"
                    f"    c.carrier_name,\n"
                    f"    COUNT(v.ping_id) AS valid_ping_count,\n"
                    f"    ROUND(SUM(v.odometer_delta_miles), 2) AS verified_miles\n"
                    f"FROM valid_only v\n"
                    f"JOIN fact_shipments s ON s.shipment_id = v.shipment_id\n"
                    f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                    f"WHERE v.rn = 1\n"
                    f"  AND c.carrier_status = 'active'\n"
                    f"GROUP BY c.carrier_id, c.carrier_name\n"
                    f"ORDER BY verified_miles DESC, c.carrier_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"WITH dedup_pings AS (\n"
                    f"    SELECT\n"
                    f"        ping_id,\n"
                    f"        shipment_id,\n"
                    f"        ping_date,\n"
                    f"        odometer_delta_miles,\n"
                    f"        ping_quality,\n"
                    f"        ROW_NUMBER() OVER (PARTITION BY ping_id ORDER BY ingested_at ASC, ping_seq ASC) AS rn\n"
                    f"    FROM raw_gps_pings\n"
                    f")\n"
                    f"SELECT\n"
                    f"    c.carrier_id,\n"
                    f"    c.carrier_name,\n"
                    f"    COUNT(d.ping_id) AS valid_ping_count,\n"
                    f"    ROUND(SUM(d.odometer_delta_miles), 2) AS verified_miles\n"
                    f"FROM dedup_pings d\n"
                    f"JOIN fact_shipments s ON s.shipment_id = d.shipment_id\n"
                    f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                    f"WHERE d.rn = 1\n"
                    f"  AND c.carrier_status = 'active'\n"
                    f"  AND d.ping_quality = 'valid'\n"
                    f"  AND d.ping_date >= '{start}'\n"
                    f"  AND d.ping_date < '{nxt}'\n"
                    f"GROUP BY c.carrier_id, c.carrier_name\n"
                    f"ORDER BY verified_miles DESC, c.carrier_id ASC;\n"
                )

            fixed_sql = (
                f"WITH dedup_pings AS (\n"
                f"    SELECT\n"
                f"        ping_id,\n"
                f"        shipment_id,\n"
                f"        ping_date,\n"
                f"        odometer_delta_miles,\n"
                f"        ping_quality,\n"
                f"        ROW_NUMBER() OVER (\n"
                f"            PARTITION BY ping_id\n"
                f"            ORDER BY ingested_at DESC, ping_seq DESC\n"
                f"        ) AS rn\n"
                f"    FROM raw_gps_pings\n"
                f")\n"
                f"SELECT\n"
                f"    c.carrier_id,\n"
                f"    c.carrier_name,\n"
                f"    COUNT(d.ping_id) AS valid_ping_count,\n"
                f"    ROUND(SUM(d.odometer_delta_miles), 2) AS verified_miles\n"
                f"FROM dedup_pings d\n"
                f"JOIN fact_shipments s ON s.shipment_id = d.shipment_id\n"
                f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                f"WHERE d.rn = 1\n"
                f"  AND c.carrier_status = 'active'\n"
                f"  AND d.ping_quality = 'valid'\n"
                f"  AND d.ping_date >= '{start}'\n"
                f"  AND d.ping_date < '{nxt}'\n"
                f"GROUP BY c.carrier_id, c.carrier_name\n"
                f"ORDER BY verified_miles DESC, c.carrier_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][3])
            evidence_sql = (
                f"WITH dp AS (SELECT ping_id, shipment_id, ping_date, odometer_delta_miles, ping_quality, "
                f"ROW_NUMBER() OVER (PARTITION BY ping_id ORDER BY ingested_at DESC, ping_seq DESC) AS rn "
                f"FROM raw_gps_pings) "
                f"SELECT c.carrier_id, ROUND(SUM(dp.odometer_delta_miles), 2) AS verified_miles "
                f"FROM dp JOIN fact_shipments s ON s.shipment_id = dp.shipment_id "
                f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id "
                f"WHERE dp.rn = 1 AND c.carrier_id = '{top_entity}' AND c.carrier_status = 'active' "
                f"AND dp.ping_quality = 'valid' AND dp.ping_date >= '{start}' AND dp.ping_date < '{nxt}' "
                f"GROUP BY c.carrier_id"
            )
            title = f"Duplicate & Superseded Telemetry Inflating {report_name}"
            body = self._render_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="verified_miles DESC, carrier_id ASC",
                detailed_text=(
                    f"Telematics Ops flagged that `queries/failing_query.sql` misstates `{ym}` `verified_miles` "
                    f"from `raw_gps_pings`: the append-only table receives replayed `ping_id` rows and later "
                    f"quality downgrades (e.g., `'valid'` superseded by `'spoofed'`), so it must be deduplicated "
                    f"by `ping_id` (`ingested_at DESC, ping_seq DESC`) BEFORE filtering `ping_quality = 'valid'`.\n\n"
                    f"Fix the deduplication logic for `{ym}` and report the top active carrier's `carrier_id` "
                    f"(`affected_entity_id`) and true `verified_miles` (`key_metric_value`)."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) overstates carrier mileage for `{ym}` "
                    f"because retried GPS packets and later spoofed-signal overrides are not deduplicated properly.\n\n"
                    f"Fix the query per logistics telematics rules and report the top active carrier's `carrier_id` "
                    f"(`affected_entity_id`) and true `verified_miles` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Fleet Compliance noticed our `{ym}` GPS mileage leaderboard exceeds physical ELD logs "
                    f"whenever ELD gateways retransmit packets or flag spoofed coordinates later in the day.\n\n"
                    f"Deliver the accurate `{ym}` verified GPS mileage by active carrier per telematics rules, "
                    f"and report the top carrier (`affected_entity_id` = `carrier_id`) and its true "
                    f"`verified_miles` (`key_metric_value`)."
                ),
            )

        elif bug_class == "historical_vs_current":
            report_name = f"Monthly Historical Lane-Rate Freight Cost by Carrier ({ym})"
            broken_sql = (
                f"SELECT\n"
                f"    c.carrier_id,\n"
                f"    c.carrier_name,\n"
                f"    COUNT(s.shipment_id) AS qualifying_shipments,\n"
                f"    ROUND(SUM(s.planned_miles * c.current_rate_per_mile), 2) AS historical_lane_cost_usd\n"
                f"FROM fact_shipments s\n"
                f"JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                f"WHERE h.hub_status = 'active'\n"
                f"  AND c.carrier_status = 'active'\n"
                f"  AND s.shipment_status IN ('delivered', 'in_transit')\n"
                f"  AND s.dispatch_date >= '{start}'\n"
                f"  AND s.dispatch_date < '{nxt}'\n"
                f"GROUP BY c.carrier_id, c.carrier_name\n"
                f"ORDER BY historical_lane_cost_usd DESC, c.carrier_id ASC;\n"
            )
            fixed_sql = (
                f"SELECT\n"
                f"    c.carrier_id,\n"
                f"    c.carrier_name,\n"
                f"    COUNT(s.shipment_id) AS qualifying_shipments,\n"
                f"    ROUND(SUM(s.planned_miles * r.historical_rate_per_mile), 2) AS historical_lane_cost_usd\n"
                f"FROM fact_shipments s\n"
                f"JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                f"JOIN dim_lane_rate_history r\n"
                f"  ON r.carrier_id = s.carrier_id\n"
                f" AND r.corridor = h.corridor\n"
                f" AND r.effective_month = '{ym}'\n"
                f"WHERE h.hub_status = 'active'\n"
                f"  AND c.carrier_status = 'active'\n"
                f"  AND s.shipment_status IN ('delivered', 'in_transit')\n"
                f"  AND s.dispatch_date >= '{start}'\n"
                f"  AND s.dispatch_date < '{nxt}'\n"
                f"GROUP BY c.carrier_id, c.carrier_name\n"
                f"ORDER BY historical_lane_cost_usd DESC, c.carrier_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][3])
            evidence_sql = (
                f"SELECT c.carrier_id, ROUND(SUM(s.planned_miles * r.historical_rate_per_mile), 2) AS historical_lane_cost_usd "
                f"FROM fact_shipments s JOIN dim_hubs h ON h.hub_id = s.origin_hub_id "
                f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id "
                f"JOIN dim_lane_rate_history r ON r.carrier_id = s.carrier_id AND r.corridor = h.corridor AND r.effective_month = '{ym}' "
                f"WHERE c.carrier_id = '{top_entity}' AND h.hub_status = 'active' AND c.carrier_status = 'active' "
                f"AND s.shipment_status IN ('delivered', 'in_transit') "
                f"AND s.dispatch_date >= '{start}' AND s.dispatch_date < '{nxt}' GROUP BY c.carrier_id"
            )
            title = f"Mutable Current Tariff Used Instead of Historical Lane Rate ({ym})"
            body = self._render_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="historical_lane_cost_usd DESC, carrier_id ASC",
                detailed_text=(
                    f"Carrier Accounting flagged `queries/failing_query.sql` for `{ym}`: it multiplies "
                    f"`planned_miles` by `dim_carriers.current_rate_per_mile` instead of joining "
                    f"`dim_lane_rate_history` for `effective_month = '{ym}'`.\n\n"
                    f"Fix the historical rate join and report the top carrier's `carrier_id` (`affected_entity_id`) "
                    f"and true `historical_lane_cost_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) shifted retroactively after a recent "
                    f"carrier rate-card increase.\n\n"
                    f"Fix the query to use `{ym}` historical corridor rates and report the top carrier's "
                    f"`carrier_id` (`affected_entity_id`) and true `historical_lane_cost_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Finance reported that our `{ym}` carrier lane costs suddenly jumped after today's rate "
                    f"renegotiation, even though `{ym}` is already closed.\n\n"
                    f"Deliver the historical `{ym}` lane-rate cost by active carrier and report the top carrier "
                    f"(`affected_entity_id` = `carrier_id`) and its true `historical_lane_cost_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "domain_formula":
            report_name = f"Monthly Hub Net Freight Margin ({ym})"
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    h.hub_id,\n"
                    f"    h.hub_name,\n"
                    f"    ROUND(SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + COALESCE(s.detention_fee_usd, 0.0)), 2) AS gross_freight_usd,\n"
                    f"    ROUND(SUM(s.planned_miles * c.current_rate_per_mile), 2) AS linehaul_cost_usd,\n"
                    f"    0.0 AS settled_claims_usd,\n"
                    f"    ROUND(SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + COALESCE(s.detention_fee_usd, 0.0)) - SUM(s.planned_miles * c.current_rate_per_mile), 2) AS net_freight_margin_usd\n"
                    f"FROM fact_shipments s\n"
                    f"JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                    f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                    f"WHERE h.hub_status = 'active'\n"
                    f"  AND c.carrier_status = 'active'\n"
                    f"  AND s.shipment_status IN ('delivered', 'in_transit')\n"
                    f"  AND s.dispatch_date >= '{start}'\n"
                    f"  AND s.dispatch_date < '{nxt}'\n"
                    f"GROUP BY h.hub_id, h.hub_name\n"
                    f"ORDER BY net_freight_margin_usd DESC, h.hub_id ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"WITH leg_tolls AS (\n"
                    f"    SELECT shipment_id, SUM(toll_usd) AS shipment_tolls_usd\n"
                    f"    FROM fact_shipment_legs\n"
                    f"    GROUP BY shipment_id\n"
                    f"),\n"
                    f"claims_agg AS (\n"
                    f"    SELECT s.origin_hub_id AS hub_id, SUM(cl.claim_payout_usd) AS settled_claims_usd\n"
                    f"    FROM fact_claims cl\n"
                    f"    JOIN fact_shipments s ON s.shipment_id = cl.shipment_id\n"
                    f"    WHERE cl.claim_date >= '{start}' AND cl.claim_date < '{nxt}'\n"
                    f"    GROUP BY s.origin_hub_id\n"
                    f"),\n"
                    f"hub_freight AS (\n"
                    f"    SELECT\n"
                    f"        h.hub_id,\n"
                    f"        h.hub_name,\n"
                    f"        SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + COALESCE(s.detention_fee_usd, 0.0)) AS gross_freight_usd,\n"
                    f"        SUM(s.planned_miles * r.historical_rate_per_mile + COALESCE(lt.shipment_tolls_usd, 0.0)) AS linehaul_cost_usd\n"
                    f"    FROM fact_shipments s\n"
                    f"    JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                    f"    JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                    f"    JOIN dim_lane_rate_history r ON r.carrier_id = s.carrier_id AND r.corridor = h.corridor AND r.effective_month = '{ym}'\n"
                    f"    LEFT JOIN leg_tolls lt ON lt.shipment_id = s.shipment_id\n"
                    f"    WHERE h.hub_status = 'active'\n"
                    f"      AND c.carrier_status = 'active'\n"
                    f"      AND s.shipment_status IN ('delivered', 'in_transit')\n"
                    f"      AND s.dispatch_date >= '{start}'\n"
                    f"      AND s.dispatch_date < '{nxt}'\n"
                    f"    GROUP BY h.hub_id, h.hub_name\n"
                    f")\n"
                    f"SELECT\n"
                    f"    hf.hub_id,\n"
                    f"    hf.hub_name,\n"
                    f"    ROUND(hf.gross_freight_usd, 2) AS gross_freight_usd,\n"
                    f"    ROUND(hf.linehaul_cost_usd, 2) AS linehaul_cost_usd,\n"
                    f"    ROUND(COALESCE(ca.settled_claims_usd, 0.0), 2) AS settled_claims_usd,\n"
                    f"    ROUND(hf.gross_freight_usd - hf.linehaul_cost_usd - COALESCE(ca.settled_claims_usd, 0.0), 2) AS net_freight_margin_usd\n"
                    f"FROM hub_freight hf\n"
                    f"LEFT JOIN claims_agg ca ON ca.hub_id = hf.hub_id\n"
                    f"ORDER BY net_freight_margin_usd DESC, hf.hub_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"WITH claims_agg AS (\n"
                    f"    SELECT s.origin_hub_id AS hub_id, SUM(cl.claim_payout_usd) AS settled_claims_usd\n"
                    f"    FROM fact_claims cl\n"
                    f"    JOIN fact_shipments s ON s.shipment_id = cl.shipment_id\n"
                    f"    WHERE cl.claim_status = 'settled'\n"
                    f"      AND cl.claim_date >= '{start}' AND cl.claim_date < '{nxt}'\n"
                    f"    GROUP BY s.origin_hub_id\n"
                    f"),\n"
                    f"hub_freight AS (\n"
                    f"    SELECT\n"
                    f"        h.hub_id,\n"
                    f"        h.hub_name,\n"
                    f"        SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + COALESCE(s.detention_fee_usd, 0.0)) AS gross_freight_usd,\n"
                    f"        SUM(s.planned_miles * r.historical_rate_per_mile) AS linehaul_cost_usd\n"
                    f"    FROM fact_shipments s\n"
                    f"    JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                    f"    JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                    f"    JOIN dim_lane_rate_history r ON r.carrier_id = s.carrier_id AND r.corridor = h.corridor AND r.effective_month = '{ym}'\n"
                    f"    WHERE h.hub_status = 'active'\n"
                    f"      AND c.carrier_status = 'active'\n"
                    f"      AND s.shipment_status IN ('delivered', 'in_transit')\n"
                    f"      AND s.dispatch_date >= '{start}'\n"
                    f"      AND s.dispatch_date < '{nxt}'\n"
                    f"    GROUP BY h.hub_id, h.hub_name\n"
                    f")\n"
                    f"SELECT\n"
                    f"    hf.hub_id,\n"
                    f"    hf.hub_name,\n"
                    f"    ROUND(hf.gross_freight_usd, 2) AS gross_freight_usd,\n"
                    f"    ROUND(hf.linehaul_cost_usd, 2) AS linehaul_cost_usd,\n"
                    f"    ROUND(COALESCE(ca.settled_claims_usd, 0.0), 2) AS settled_claims_usd,\n"
                    f"    ROUND(hf.gross_freight_usd - hf.linehaul_cost_usd - COALESCE(ca.settled_claims_usd, 0.0), 2) AS net_freight_margin_usd\n"
                    f"FROM hub_freight hf\n"
                    f"LEFT JOIN claims_agg ca ON ca.hub_id = hf.hub_id\n"
                    f"ORDER BY net_freight_margin_usd DESC, hf.hub_id ASC;\n"
                )

            fixed_sql = (
                f"WITH leg_tolls AS (\n"
                f"    SELECT shipment_id, SUM(toll_usd) AS shipment_tolls_usd\n"
                f"    FROM fact_shipment_legs\n"
                f"    GROUP BY shipment_id\n"
                f"),\n"
                f"hub_freight AS (\n"
                f"    SELECT\n"
                f"        h.hub_id,\n"
                f"        h.hub_name,\n"
                f"        SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + COALESCE(s.detention_fee_usd, 0.0)) AS gross_freight_usd,\n"
                f"        SUM(s.planned_miles * r.historical_rate_per_mile + COALESCE(lt.shipment_tolls_usd, 0.0)) AS linehaul_cost_usd\n"
                f"    FROM fact_shipments s\n"
                f"    JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                f"    JOIN dim_carriers c ON c.carrier_id = s.carrier_id\n"
                f"    JOIN dim_lane_rate_history r\n"
                f"      ON r.carrier_id = s.carrier_id\n"
                f"     AND r.corridor = h.corridor\n"
                f"     AND r.effective_month = '{ym}'\n"
                f"    LEFT JOIN leg_tolls lt ON lt.shipment_id = s.shipment_id\n"
                f"    WHERE h.hub_status = 'active'\n"
                f"      AND c.carrier_status = 'active'\n"
                f"      AND s.shipment_status IN ('delivered', 'in_transit')\n"
                f"      AND s.dispatch_date >= '{start}'\n"
                f"      AND s.dispatch_date < '{nxt}'\n"
                f"    GROUP BY h.hub_id, h.hub_name\n"
                f"),\n"
                f"claims_agg AS (\n"
                f"    SELECT\n"
                f"        s.origin_hub_id AS hub_id,\n"
                f"        SUM(cl.claim_payout_usd) AS settled_claims_usd\n"
                f"    FROM fact_claims cl\n"
                f"    JOIN fact_shipments s ON s.shipment_id = cl.shipment_id\n"
                f"    WHERE cl.claim_status = 'settled'\n"
                f"      AND cl.claim_date >= '{start}'\n"
                f"      AND cl.claim_date < '{nxt}'\n"
                f"    GROUP BY s.origin_hub_id\n"
                f")\n"
                f"SELECT\n"
                f"    hf.hub_id,\n"
                f"    hf.hub_name,\n"
                f"    ROUND(hf.gross_freight_usd, 2) AS gross_freight_usd,\n"
                f"    ROUND(hf.linehaul_cost_usd, 2) AS linehaul_cost_usd,\n"
                f"    ROUND(COALESCE(ca.settled_claims_usd, 0.0), 2) AS settled_claims_usd,\n"
                f"    ROUND(hf.gross_freight_usd - hf.linehaul_cost_usd - COALESCE(ca.settled_claims_usd, 0.0), 2) AS net_freight_margin_usd\n"
                f"FROM hub_freight hf\n"
                f"LEFT JOIN claims_agg ca ON ca.hub_id = hf.hub_id\n"
                f"WHERE hf.gross_freight_usd > 0\n"
                f"ORDER BY net_freight_margin_usd DESC, hf.hub_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][5])
            evidence_sql = (
                f"WITH lt AS (SELECT shipment_id, SUM(toll_usd) AS t_usd FROM fact_shipment_legs GROUP BY shipment_id), "
                f"hf AS (SELECT h.hub_id, "
                f"SUM(s.base_freight_usd + COALESCE(s.fuel_surcharge_usd, 0.0) + COALESCE(s.detention_fee_usd, 0.0)) AS g_usd, "
                f"SUM(s.planned_miles * r.historical_rate_per_mile + COALESCE(lt.t_usd, 0.0)) AS c_usd "
                f"FROM fact_shipments s JOIN dim_hubs h ON h.hub_id = s.origin_hub_id "
                f"JOIN dim_carriers c ON c.carrier_id = s.carrier_id "
                f"JOIN dim_lane_rate_history r ON r.carrier_id = s.carrier_id AND r.corridor = h.corridor AND r.effective_month = '{ym}' "
                f"LEFT JOIN lt ON lt.shipment_id = s.shipment_id "
                f"WHERE h.hub_id = '{top_entity}' AND h.hub_status = 'active' AND c.carrier_status = 'active' "
                f"AND s.shipment_status IN ('delivered', 'in_transit') AND s.dispatch_date >= '{start}' AND s.dispatch_date < '{nxt}' "
                f"GROUP BY h.hub_id), "
                f"ca AS (SELECT s.origin_hub_id AS hub_id, SUM(cl.claim_payout_usd) AS cl_usd "
                f"FROM fact_claims cl JOIN fact_shipments s ON s.shipment_id = cl.shipment_id "
                f"WHERE cl.claim_status = 'settled' AND cl.claim_date >= '{start}' AND cl.claim_date < '{nxt}' GROUP BY s.origin_hub_id) "
                f"SELECT hf.hub_id, ROUND(hf.g_usd - hf.c_usd - COALESCE(ca.cl_usd, 0.0), 2) AS net_freight_margin_usd "
                f"FROM hf LEFT JOIN ca ON ca.hub_id = hf.hub_id"
            )
            title = f"Incorrect Hub Net Freight Margin Formula in {report_name}"
            body = self._render_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="net_freight_margin_usd DESC, hub_id ASC",
                detailed_text=(
                    f"Logistics FP&A flagged that `queries/failing_query.sql` miscalculates `{ym}` "
                    f"`net_freight_margin_usd` across `fact_shipments`, `fact_shipment_legs`, `dim_hubs`, "
                    f"`dim_carriers`, `dim_lane_rate_history`, and `fact_claims`—omitting leg tolls, using "
                    f"mutable carrier rates, or failing to deduct only `'settled'` cargo claims.\n\n"
                    f"Implement the official hub net freight margin formula for `{ym}` and report the top "
                    f"active hub's `hub_id` (`affected_entity_id`) and true `net_freight_margin_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) does not tie out to Logistics FP&A's "
                    f"official hub net freight margin policy for `{ym}`.\n\n"
                    f"Diagnose the formula violations per freight logistics rules, fix the query, and report "
                    f"the top hub's `hub_id` (`affected_entity_id`) and true `net_freight_margin_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Our VP of Freight Ops reported that `{ym}` hub net margin numbers disagree with the "
                    f"operating P&L—toll expenses, period corridor rates, and settled cargo claims are not "
                    f"all accounted for consistently across active hubs.\n\n"
                    f"Check the official net-freight-margin definition, produce the corrected `{ym}` hub "
                    f"margin breakdown, and report the top hub (`affected_entity_id` = `hub_id`) and its true "
                    f"`net_freight_margin_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "non_sargable_date":
            report_name = f"Monthly Raw GPS Ping Volume by Quality ({ym})"
            require_index_plan = True
            index_table_hint = "raw_gps_pings"
            index_name_hint = "idx_raw_gps_pings_date"

            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    ping_quality,\n"
                    f"    COUNT(*) AS ping_count,\n"
                    f"    ROUND(SUM(odometer_delta_miles), 2) AS total_odometer_miles\n"
                    f"FROM raw_gps_pings\n"
                    f"WHERE strftime('%Y-%m', ping_date) = '{ym}'\n"
                    f"GROUP BY ping_quality\n"
                    f"ORDER BY total_odometer_miles DESC, ping_quality ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"SELECT\n"
                    f"    ping_quality,\n"
                    f"    COUNT(*) AS ping_count,\n"
                    f"    ROUND(SUM(odometer_delta_miles), 2) AS total_odometer_miles\n"
                    f"FROM raw_gps_pings\n"
                    f"WHERE substr(ping_date, 1, 7) = '{ym}'\n"
                    f"GROUP BY ping_quality\n"
                    f"ORDER BY total_odometer_miles DESC, ping_quality ASC;\n"
                )
            else:
                broken_sql = (
                    f"SELECT\n"
                    f"    ping_quality,\n"
                    f"    COUNT(*) AS ping_count,\n"
                    f"    ROUND(SUM(odometer_delta_miles), 2) AS total_odometer_miles\n"
                    f"FROM raw_gps_pings\n"
                    f"WHERE ping_date LIKE '{ym}-%'\n"
                    f"GROUP BY ping_quality\n"
                    f"ORDER BY total_odometer_miles DESC, ping_quality ASC;\n"
                )

            fixed_sql = (
                f"SELECT\n"
                f"    ping_quality,\n"
                f"    COUNT(*) AS ping_count,\n"
                f"    ROUND(SUM(odometer_delta_miles), 2) AS total_odometer_miles\n"
                f"FROM raw_gps_pings\n"
                f"WHERE ping_date >= '{start}'\n"
                f"  AND ping_date < '{nxt}'\n"
                f"GROUP BY ping_quality\n"
                f"ORDER BY total_odometer_miles DESC, ping_quality ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][2])
            evidence_sql = (
                f"SELECT ping_quality, ROUND(SUM(odometer_delta_miles), 2) AS total_odometer_miles "
                f"FROM raw_gps_pings WHERE ping_quality = '{top_entity}' "
                f"AND ping_date >= '{start}' AND ping_date < '{nxt}' GROUP BY ping_quality"
            )
            title = f"Full Table Scan Alert on {report_name}"
            body = self._render_complaint(
                clarity_level=clarity_level,
                greenfield=False,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="total_odometer_miles DESC, ping_quality ASC",
                detailed_text=(
                    f"Database SRE flagged a slow-query alert on `queries/failing_query.sql` for `{ym}`: "
                    f"`raw_gps_pings` has index `idx_raw_gps_pings_date` on `ping_date`, but the date filter "
                    f"wraps `ping_date` in a function/pattern, forcing a full table `SCAN` instead of an indexed range `SEARCH`.\n\n"
                    f"Rewrite the date filter to be sargable while returning the exact same rows (no domain "
                    f"business rules change is needed; do NOT load domain skills). Report the top `ping_quality` "
                    f"(`affected_entity_id`) and its `total_odometer_miles` (`key_metric_value`)."
                ),
                report_text=(
                    f"Our telemetry monitor paged SRE because `{report_name}` (`queries/failing_query.sql`) "
                    f"scans the full GPS table instead of using its date index for `{ym}`.\n\n"
                    f"Rewrite the query to use an indexed date range search while preserving the exact output "
                    f"rows (no business logic change needed). Report the top `ping_quality` (`affected_entity_id`) "
                    f"and its `total_odometer_miles` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Database Ops escalated that the `{ym}` GPS ping quality volume query (`queries/failing_query.sql`) "
                    f"is doing a full table scan instead of using its date index, timing out the ops dashboard.\n\n"
                    f"Inspect the table's index definitions, rewrite the date filter to an indexed range search "
                    f"without altering the returned rows, and report the top `ping_quality` (`affected_entity_id`) "
                    f"and its `total_odometer_miles` (`key_metric_value`)."
                ),
            )

        elif bug_class == "cross_table_reconciliation":
            report_name = f"Monthly Carrier Planned vs. Verified GPS Mileage Reconciliation ({ym})"
            broken_sql = (
                f"SELECT\n"
                f"    c.carrier_id,\n"
                f"    c.carrier_name,\n"
                f"    ROUND(SUM(s.planned_miles), 2) AS planned_miles,\n"
                f"    ROUND(SUM(COALESCE(p.odometer_delta_miles, 0.0)), 2) AS verified_gps_miles,\n"
                f"    ROUND(SUM(COALESCE(p.odometer_delta_miles, 0.0)) - SUM(s.planned_miles), 2) AS mileage_variance_miles\n"
                f"FROM dim_carriers c\n"
                f"JOIN fact_shipments s ON s.carrier_id = c.carrier_id\n"
                f"LEFT JOIN raw_gps_pings p ON p.shipment_id = s.shipment_id\n"
                f"  AND p.ping_date >= '{start}' AND p.ping_date < '{nxt}'\n"
                f"WHERE s.dispatch_date >= '{start}' AND s.dispatch_date < '{nxt}'\n"
                f"GROUP BY c.carrier_id, c.carrier_name\n"
                f"ORDER BY mileage_variance_miles DESC, c.carrier_id ASC;\n"
            )
            fixed_sql = (
                f"WITH planned_agg AS (\n"
                f"    SELECT s.carrier_id, SUM(s.planned_miles) AS planned_miles\n"
                f"    FROM fact_shipments s\n"
                f"    JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                f"    WHERE h.hub_status = 'active'\n"
                f"      AND s.shipment_status IN ('delivered', 'in_transit')\n"
                f"      AND s.dispatch_date >= '{start}'\n"
                f"      AND s.dispatch_date < '{nxt}'\n"
                f"    GROUP BY s.carrier_id\n"
                f"),\n"
                f"dedup_pings AS (\n"
                f"    SELECT ping_id, shipment_id, ping_date, odometer_delta_miles, ping_quality,\n"
                f"           ROW_NUMBER() OVER (PARTITION BY ping_id ORDER BY ingested_at DESC, ping_seq DESC) AS rn\n"
                f"    FROM raw_gps_pings\n"
                f"),\n"
                f"gps_agg AS (\n"
                f"    SELECT s.carrier_id, SUM(dp.odometer_delta_miles) AS verified_gps_miles\n"
                f"    FROM dedup_pings dp\n"
                f"    JOIN fact_shipments s ON s.shipment_id = dp.shipment_id\n"
                f"    WHERE dp.rn = 1\n"
                f"      AND dp.ping_quality = 'valid'\n"
                f"      AND dp.ping_date >= '{start}'\n"
                f"      AND dp.ping_date < '{nxt}'\n"
                f"    GROUP BY s.carrier_id\n"
                f")\n"
                f"SELECT\n"
                f"    c.carrier_id,\n"
                f"    c.carrier_name,\n"
                f"    ROUND(pa.planned_miles, 2) AS planned_miles,\n"
                f"    ROUND(COALESCE(ga.verified_gps_miles, 0.0), 2) AS verified_gps_miles,\n"
                f"    ROUND(COALESCE(ga.verified_gps_miles, 0.0) - pa.planned_miles, 2) AS mileage_variance_miles\n"
                f"FROM dim_carriers c\n"
                f"JOIN planned_agg pa ON pa.carrier_id = c.carrier_id\n"
                f"LEFT JOIN gps_agg ga ON ga.carrier_id = c.carrier_id\n"
                f"WHERE c.carrier_status = 'active'\n"
                f"  AND pa.planned_miles > 0\n"
                f"ORDER BY mileage_variance_miles DESC, c.carrier_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][4])
            evidence_sql = (
                f"WITH pa AS (SELECT s.carrier_id, SUM(s.planned_miles) AS pm FROM fact_shipments s "
                f"JOIN dim_hubs h ON h.hub_id = s.origin_hub_id "
                f"WHERE h.hub_status = 'active' AND s.shipment_status IN ('delivered', 'in_transit') "
                f"AND s.dispatch_date >= '{start}' AND s.dispatch_date < '{nxt}' GROUP BY s.carrier_id), "
                f"dp AS (SELECT ping_id, shipment_id, ping_date, odometer_delta_miles, ping_quality, "
                f"ROW_NUMBER() OVER (PARTITION BY ping_id ORDER BY ingested_at DESC, ping_seq DESC) AS rn FROM raw_gps_pings), "
                f"ga AS (SELECT s.carrier_id, SUM(dp.odometer_delta_miles) AS gm FROM dp "
                f"JOIN fact_shipments s ON s.shipment_id = dp.shipment_id "
                f"WHERE dp.rn = 1 AND dp.ping_quality = 'valid' AND dp.ping_date >= '{start}' AND dp.ping_date < '{nxt}' "
                f"GROUP BY s.carrier_id) "
                f"SELECT c.carrier_id, ROUND(COALESCE(ga.gm, 0.0) - pa.pm, 2) AS mileage_variance_miles "
                f"FROM dim_carriers c JOIN pa ON pa.carrier_id = c.carrier_id LEFT JOIN ga ON ga.carrier_id = c.carrier_id "
                f"WHERE c.carrier_id = '{top_entity}' AND c.carrier_status = 'active'"
            )
            title = f"Broken Planned vs. GPS Mileage Reconciliation in {report_name}"
            body = self._render_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="mileage_variance_miles DESC, carrier_id ASC",
                detailed_text=(
                    f"Fleet Audit flagged `queries/failing_query.sql` for `{ym}`: joining `fact_shipments` "
                    f"directly to `raw_gps_pings` fans out `planned_miles` and includes duplicate/invalid pings.\n\n"
                    f"Reconcile planned miles and deduplicated verified GPS miles independently per active "
                    f"carrier for `{ym}` and report the top carrier's `carrier_id` (`affected_entity_id`) "
                    f"and `mileage_variance_miles` (`key_metric_value`)."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) produces corrupted variance numbers for `{ym}`.\n\n"
                    f"Fix the reconciliation query per logistics rules and report the top carrier's `carrier_id` "
                    f"(`affected_entity_id`) and `mileage_variance_miles` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Operations Audit noted that `{ym}` carrier planned-versus-GPS mileage variance does not tie out.\n\n"
                    f"Reconcile `{ym}` planned miles against verified GPS miles per active carrier per logistics "
                    f"rules and report the top carrier (`affected_entity_id` = `carrier_id`) and its "
                    f"`mileage_variance_miles` (`key_metric_value`)."
                ),
            )

        elif bug_class == "missing_group_by":
            report_name = "Shipment Status Distribution by Hub Corridor"
            target_corridor = str(meta["target_corridor"])
            broken_sql = (
                "SELECT\n"
                "    h.corridor,\n"
                "    s.shipment_status,\n"
                "    COUNT(*) AS shipment_count\n"
                "FROM fact_shipments s\n"
                "JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                "GROUP BY h.corridor\n"
                "ORDER BY h.corridor ASC;\n"
            )
            fixed_sql = (
                "SELECT\n"
                "    h.corridor,\n"
                "    s.shipment_status,\n"
                "    COUNT(*) AS shipment_count\n"
                "FROM fact_shipments s\n"
                "JOIN dim_hubs h ON h.hub_id = s.origin_hub_id\n"
                "GROUP BY h.corridor, s.shipment_status\n"
                "ORDER BY h.corridor ASC, s.shipment_status ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            deliv_cnt = conn.execute(
                "SELECT COUNT(*) FROM fact_shipments s "
                "JOIN dim_hubs h ON h.hub_id = s.origin_hub_id "
                "WHERE h.corridor = ? AND s.shipment_status = 'delivered'",
                (target_corridor,),
            ).fetchone()
            top_entity = target_corridor
            top_metric = int(deliv_cnt[0])
            evidence_sql = (
                f"SELECT h.corridor, s.shipment_status, COUNT(*) AS shipment_count "
                f"FROM fact_shipments s JOIN dim_hubs h ON h.hub_id = s.origin_hub_id "
                f"WHERE h.corridor = '{target_corridor}' AND s.shipment_status = 'delivered' "
                f"GROUP BY h.corridor, s.shipment_status"
            )
            title = f"Collapsed Status Rows in {report_name}"
            if clarity_level == 1:
                body = (
                    f"`queries/failing_query.sql` queries `fact_shipments` (`origin_hub_id`, `shipment_status`) "
                    f"joined to `dim_hubs` (`hub_id`, `corridor`) to produce shipment counts per "
                    f"`(corridor, shipment_status)` ordered by `corridor ASC, shipment_status ASC`, but omits "
                    f"`s.shipment_status` from both `GROUP BY` and `ORDER BY`, collapsing all statuses into "
                    f"one row per corridor.\n\n"
                    f"- Fix `queries/failing_query.sql` to `GROUP BY h.corridor, s.shipment_status` and "
                    f"`ORDER BY h.corridor ASC, s.shipment_status ASC`.\n"
                    f"- Set `affected_entity_id` to `\"{target_corridor}\"`.\n"
                    f"- Set `key_metric_value` to the exact `shipment_count` of `'delivered'` shipments for "
                    f"corridor `\"{target_corridor}\"`.\n"
                    f"- All schema and SQL fix details are provided above—do NOT load any `.pi/skills/` files."
                )
            else:
                body = (
                    f"The `{report_name}` (`queries/failing_query.sql`) should return one row per "
                    f"`(corridor, shipment_status)` pair sorted by `corridor ASC, shipment_status ASC`, "
                    f"but it collapses all shipment statuses into one row per corridor.\n\n"
                    f"- Fix the grouping and ordering bug in `queries/failing_query.sql` (no domain rules "
                    f"skill is needed).\n"
                    f"- Set `affected_entity_id` to `\"{target_corridor}\"`.\n"
                    f"- Set `key_metric_value` to the exact `shipment_count` of `'delivered'` shipments in "
                    f"corridor `\"{target_corridor}\"`."
                )

        else:  # simple_lookup
            report_name = "Shipment Status & Leg Count Lookup"
            lookup_shp_id = str(meta["lookup_shipment_id"])
            lookup_hub_id = str(meta["lookup_hub_id"])
            lookup_status = str(meta["lookup_shipment_status"])
            lookup_legs = int(meta["lookup_leg_count"])

            expected_cols = ("shipment_id", "origin_hub_id", "shipment_status", "leg_count")
            expected_rows = [(lookup_shp_id, lookup_hub_id, lookup_status, lookup_legs)]
            top_entity = lookup_shp_id
            top_metric = lookup_legs
            evidence_sql = (
                f"SELECT s.shipment_id, s.origin_hub_id, s.shipment_status, COUNT(l.leg_id) AS leg_count "
                f"FROM fact_shipments s JOIN fact_shipment_legs l ON l.shipment_id = s.shipment_id "
                f"WHERE s.shipment_id = '{lookup_shp_id}' "
                f"GROUP BY s.shipment_id, s.origin_hub_id, s.shipment_status"
            )
            title = f"Dispatch Lookup — Shipment {lookup_shp_id}"
            if clarity_level == 1:
                body = (
                    f"Dispatch Support needs the current status, origin hub ID, and exact number of "
                    f"transit legs for shipment `{lookup_shp_id}`.\n\n"
                    f"Relevant schema:\n"
                    f"- `fact_shipments` columns: `shipment_id`, `origin_hub_id`, `shipment_status`\n"
                    f"- `fact_shipment_legs` columns: `leg_id`, `shipment_id`\n\n"
                    f"- Set `affected_entity_id` to `\"{lookup_shp_id}\"`.\n"
                    f"- Set `key_metric_value` to the exact leg count (`COUNT(*)`) in "
                    f"`fact_shipment_legs` for `{lookup_shp_id}`.\n"
                    f"- Include the shipment's `shipment_status` and `origin_hub_id` in `resolution_summary`.\n"
                    f"- All schema details are provided above—do NOT load any `.pi/skills/` files."
                )
            else:
                body = (
                    f"A dispatch coordinator is asking for the current delivery status, originating hub ID, "
                    f"and exact number of transit legs recorded for shipment `{lookup_shp_id}`.\n\n"
                    f"- Inspect the warehouse schema to locate the shipment header and shipment leg tables.\n"
                    f"- Set `affected_entity_id` to `\"{lookup_shp_id}\"`.\n"
                    f"- Set `key_metric_value` to the exact count of transit legs on `{lookup_shp_id}`.\n"
                    f"- Include the shipment's status and origin hub ID in `resolution_summary`.\n"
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
