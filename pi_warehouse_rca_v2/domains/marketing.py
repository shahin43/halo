"""Marketing Attribution & Paid Media database domain for Pi-Warehouse-RCA v2."""

from __future__ import annotations

import datetime as dt
import random
import sqlite3
from typing import Any

from pi_warehouse_rca_v2.domains.base import (
    BaseWarehouseDomain,
    DomainTaskContent,
    SkillDoc,
    choose_month,
)

_MARKETING_DDL = """
CREATE TABLE dim_channels (
    channel_id TEXT PRIMARY KEY,
    channel_name TEXT NOT NULL,
    channel_group TEXT NOT NULL,
    default_cpm_usd REAL NOT NULL
);

CREATE TABLE dim_campaigns (
    campaign_id TEXT PRIMARY KEY,
    campaign_name TEXT NOT NULL,
    channel_id TEXT NOT NULL REFERENCES dim_channels(channel_id),
    campaign_status TEXT NOT NULL,
    current_commission_rate REAL NOT NULL,
    budget_usd REAL NOT NULL
);

CREATE TABLE dim_ad_groups (
    ad_group_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL REFERENCES dim_campaigns(campaign_id),
    ad_group_name TEXT NOT NULL,
    bid_strategy TEXT NOT NULL
);

CREATE TABLE fact_daily_spend (
    spend_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL REFERENCES dim_campaigns(campaign_id),
    ad_group_id TEXT NOT NULL REFERENCES dim_ad_groups(ad_group_id),
    spend_date TEXT NOT NULL,
    spend_usd REAL NOT NULL,
    rate_on_day REAL NOT NULL,
    impressions INTEGER NOT NULL
);

CREATE TABLE raw_click_events (
    event_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    click_id TEXT NOT NULL,
    ad_group_id TEXT NOT NULL REFERENCES dim_ad_groups(ad_group_id),
    campaign_id TEXT NOT NULL REFERENCES dim_campaigns(campaign_id),
    session_id TEXT NOT NULL,
    click_date TEXT NOT NULL,
    traffic_type TEXT NOT NULL,
    click_cost_usd REAL NOT NULL,
    ingested_at TEXT NOT NULL
);

CREATE TABLE fact_conversions (
    conversion_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    conversion_date TEXT NOT NULL,
    conversion_revenue_usd REAL NOT NULL,
    conversion_status TEXT NOT NULL,
    bonus_credit_usd REAL
);

CREATE TABLE bridge_conversion_touchpoints (
    touchpoint_id TEXT PRIMARY KEY,
    conversion_id TEXT NOT NULL REFERENCES fact_conversions(conversion_id),
    campaign_id TEXT NOT NULL REFERENCES dim_campaigns(campaign_id),
    ad_group_id TEXT NOT NULL REFERENCES dim_ad_groups(ad_group_id),
    click_date TEXT NOT NULL,
    days_before_conversion INTEGER NOT NULL,
    touch_position TEXT NOT NULL,
    credit_weight REAL NOT NULL
);

CREATE INDEX idx_raw_click_events_date ON raw_click_events(click_date);
CREATE INDEX idx_fact_daily_spend_date ON fact_daily_spend(spend_date);
"""

_CHANNELS: tuple[tuple[str, str, str, float], ...] = (
    ("CH-SEARCH", "Paid Search", "Search", 14.50),
    ("CH-SOCIAL", "Paid Social", "Social", 11.20),
    ("CH-DISPLAY", "Programmatic Display", "Display", 6.80),
    ("CH-AFFIL", "Partner Affiliates", "Affiliate", 9.40),
)

_CAMPAIGN_THEMES: tuple[str, ...] = (
    "Brand Defense",
    "Spring Launch",
    "Enterprise Demand",
    "Retargeting Core",
    "High Intent Search",
    "Lookalike Prospecting",
    "Product Showcase",
    "Mid Funnel Video",
    "Partner Promo",
    "Geo Expansion",
    "Competitor Conquest",
    "Lifecycle Winback",
    "Holiday Preview",
    "Trial Nurture",
)

_AD_GROUP_LABELS: tuple[str, ...] = (
    "Exact Match",
    "Broad Audience",
    "Dynamic Retarget",
)

_BID_STRATEGIES: tuple[str, ...] = (
    "target_cpa",
    "target_roas",
    "max_clicks",
    "manual_cpc",
)

_WEIGHT_TEMPLATES: dict[int, tuple[float, ...]] = {
    2: (0.40, 0.60),
    3: (0.25, 0.25, 0.50),
    4: (0.20, 0.20, 0.20, 0.40),
}


def _shift_ym(ym: str, delta_months: int) -> str:
    year, month = (int(part) for part in ym.split("-"))
    total = year * 12 + (month - 1) + delta_months
    new_year, new_month0 = divmod(total, 12)
    return f"{new_year:04d}-{new_month0 + 1:02d}"


def _month_window(ym: str) -> tuple[str, str, str]:
    start_date = f"{ym}-01"
    next_date = f"{_shift_ym(ym, 1)}-01"
    return ym, start_date, next_date


def _parse_date(iso_date: str) -> dt.date:
    y, m, d = (int(p) for p in iso_date.split("-"))
    return dt.date(y, m, d)


def _format_complaint(
    *,
    clarity_level: int,
    greenfield: bool,
    query_rel_path: str | None,
    detailed_intro: str,
    report_symptom_intro: str,
    symptom_only_intro: str,
    output_spec_detailed: str,
    output_spec_business: str,
    diagnosis_spec_detailed: str,
    diagnosis_spec_business: str,
    extra_constraint: str | None = None,
) -> str:
    if clarity_level == 1:
        intro = detailed_intro
        output_spec = output_spec_detailed
        diag_spec = diagnosis_spec_detailed
    elif clarity_level == 2:
        intro = report_symptom_intro
        output_spec = output_spec_business
        diag_spec = diagnosis_spec_business
    else:
        intro = symptom_only_intro
        output_spec = output_spec_business
        diag_spec = diagnosis_spec_business

    parts = [intro, ""]
    if greenfield and query_rel_path:
        parts.append(
            f"Deliverable: Author a read-only SQL query and save it to `{query_rel_path}`."
        )
    elif query_rel_path:
        parts.append(
            f"Deliverable: Diagnose the defect and fix the SQL query in `{query_rel_path}`."
        )
    else:
        parts.append(
            "Deliverable: This is a read-only investigation request; no SQL file needs to be edited."
        )

    parts.append(f"Expected output: {output_spec}")
    if extra_constraint:
        parts.append(f"Constraint: {extra_constraint}")
    parts.append(f"Diagnosis mapping (`diagnosis.json`): {diag_spec}")
    return "\n".join(parts)


class MarketingAttributionDomain(BaseWarehouseDomain):
    """Multi-touch marketing attribution and paid media analytics domain."""

    domain_id = "marketing_attribution"
    vertical = "Marketing Attribution & Paid Media"
    skill_name = "marketing-attribution"
    skill_description = (
        "Marketing attribution grain, 7-day multi-touch credit window, valid traffic "
        "and conversion statuses, raw click deduplication, historical commission rates, "
        "and campaign net margin reconciliation rules."
    )

    def build_skill_doc(self) -> SkillDoc:
        content = """# Marketing Attribution & Paid Media Analytics Skill (`marketing-attribution`)

## 1. Domain Scope & Table Grain
This skill governs marketing analytics queries across channels, campaigns, ad groups, daily media spend, raw click ingestion logs, conversions, and multi-touch attribution bridges.

| Table | Grain | Key Notes |
|---|---|---|
| `dim_channels` | 1 row per `channel_id` | Marketing channel taxonomy (`channel_group`, `default_cpm_usd`) |
| `dim_campaigns` | 1 row per `campaign_id` | `current_commission_rate` is the **mutable current** agency fee rate, not historical |
| `dim_ad_groups` | 1 row per `ad_group_id` | Child of `dim_campaigns` (`bid_strategy`) |
| `fact_daily_spend` | 1 row per `spend_id` (ad group × day) | `rate_on_day` stores the **historical** agency commission rate effective on `spend_date` |
| `raw_click_events` | Append-only ingestion log (`event_seq`) | May contain duplicate rows for the same `click_id` across ingestion batches |
| `fact_conversions` | 1 row per `conversion_id` | Conversion-level revenue (`conversion_revenue_usd`) and nullable `bonus_credit_usd` |
| `bridge_conversion_touchpoints` | M:N bridge (`touchpoint_id`) | Links one `conversion_id` to multiple campaign/ad-group touchpoints (`days_before_conversion`, `touch_position`, `credit_weight`) |

## 2. Canonical Business Rules

### A. Valid Conversions & Valid Traffic Filtering
- **Valid Conversions**: Revenue and attribution metrics MUST include ONLY rows with `fact_conversions.conversion_status = 'confirmed'`. Exclude `'bot'`, `'test'`, `'internal'`, and `'cancelled'` conversions.
- **Valid Click Traffic**: Billable/attributable click spend MUST include ONLY rows with `raw_click_events.traffic_type IN ('paid', 'organic')`. Exclude `'bot'`, `'test'`, and `'internal'` traffic.

### B. Multi-Touch Attribution Window & Weighted Credit Formula
- Only touchpoints within the **7-day attribution window** qualify for credit:
  `bridge_conversion_touchpoints.days_before_conversion <= 7`
- **Attributed Revenue** per campaign for a reporting month (`conversion_date` within the month) is computed strictly over `'confirmed'` conversions and eligible touchpoints (`days_before_conversion <= 7`):
  `ROUND(SUM(fact_conversions.conversion_revenue_usd * bridge_conversion_touchpoints.credit_weight), 2)`

### C. Campaign-Influenced Conversion Revenue (Fan-Out Prevention)
- A single campaign can record multiple ad-group touchpoints in `bridge_conversion_touchpoints` for the same `conversion_id`.
- **Campaign-Influenced Conversion Revenue** counts each `'confirmed'` `conversion_id` **at most once per `campaign_id`**.
- ALWAYS deduplicate `(campaign_id, conversion_id)` from `bridge_conversion_touchpoints` (e.g., `SELECT DISTINCT campaign_id, conversion_id FROM bridge_conversion_touchpoints`) BEFORE joining `fact_conversions` and summing `conversion_revenue_usd`. Never sum `conversion_revenue_usd` directly over a raw join to `bridge_conversion_touchpoints`.

### D. Net Conversion Payout & NULL Bonus Credit Handling
- `fact_conversions.bonus_credit_usd` is `NULL` when no promotional bonus credit applies (`NULL` means `0.0`).
- **Last-Touch Net Conversion Payout** is attributed to each `'confirmed'` conversion's converting touchpoint (`bridge_conversion_touchpoints.touch_position = 'last_touch'`, which is unique per `conversion_id`):
  `ROUND(SUM(fact_conversions.conversion_revenue_usd + COALESCE(fact_conversions.bonus_credit_usd, 0.0)), 2)`
- Never add `bonus_credit_usd` without `COALESCE(..., 0.0)`; SQL `NULL` propagation silently drops rows from `SUM(...)`.

### E. Raw Click Event Deduplication
- `raw_click_events` is append-only and can contain re-ingested rows sharing the same `click_id`.
- ALWAYS deduplicate `raw_click_events` by `click_id`, keeping the single latest row ordered by `ingested_at DESC, event_seq DESC` (`ROW_NUMBER() OVER (PARTITION BY click_id ORDER BY ingested_at DESC, event_seq DESC) = 1`).
- Filter to valid traffic `traffic_type IN ('paid', 'organic')` and the target reporting month's `click_date` after deduplication, then sum `click_cost_usd`.

### F. Historical Agency Commission Fee
- `dim_campaigns.current_commission_rate` reflects later contract amendments and MUST NOT be used for historical reporting months.
- Monthly agency commission fee per campaign MUST use `fact_daily_spend.rate_on_day`:
  `ROUND(SUM(fact_daily_spend.spend_usd * fact_daily_spend.rate_on_day), 2)`

### G. Campaign Net Margin Reconciliation
For a given reporting month (`[month_start, next_month_start)`), reconcile spend and attributed revenue per `campaign_id` in separate pre-aggregated CTEs/subqueries before combining:
1. `daily_spend_usd`: `SUM(spend_usd)` from `fact_daily_spend` for `spend_date` in the month, per `campaign_id`.
2. `valid_click_spend_usd`: `SUM(click_cost_usd)` from deduplicated `raw_click_events` (latest `ingested_at`, tie-break max `event_seq`, `traffic_type IN ('paid', 'organic')`) for `click_date` in the month, per `campaign_id`.
3. `total_spend_usd = ROUND(COALESCE(daily_spend_usd, 0.0) + COALESCE(valid_click_spend_usd, 0.0), 2)`.
4. `attributed_revenue_usd = ROUND(COALESCE(SUM(c.conversion_revenue_usd * b.credit_weight), 0.0), 2)` over `'confirmed'` conversions (`conversion_date` in the month) joined to `bridge_conversion_touchpoints` with `days_before_conversion <= 7`, per `campaign_id`.
5. `net_margin_usd = ROUND(attributed_revenue_usd - total_spend_usd, 2)`.
6. Include every campaign from `dim_campaigns` with positive activity in the month (`total_spend_usd > 0 OR attributed_revenue_usd > 0`).
"""
        return SkillDoc(
            name=self.skill_name,
            rel_path=f".pi/skills/{self.skill_name}/SKILL.md",
            description=self.skill_description,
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
        rng = random.Random(seed)
        if target_ym is None:
            ym, start_date, next_date = choose_month(rng)
        else:
            ym, start_date, next_date = _month_window(target_ym)

        prev_ym = _shift_ym(ym, -1)
        after_ym = _shift_ym(ym, 1)
        other_months = (prev_ym, after_ym)

        conn.executescript(_MARKETING_DDL)

        # 1. dim_channels (4 rows)
        for ch_id, ch_name, ch_group, base_cpm in _CHANNELS:
            cpm = round(base_cpm * rng.uniform(0.90, 1.15), 2)
            conn.execute(
                "INSERT INTO dim_channels VALUES (?, ?, ?, ?)",
                (ch_id, ch_name, ch_group, cpm),
            )

        # 2. dim_campaigns (10..14 rows)
        n_campaigns = rng.randint(10, 14)
        campaign_ids: list[str] = []
        hist_rates: dict[str, float] = {}
        campaign_ad_groups: dict[str, list[str]] = {}
        shuffled_themes = list(_CAMPAIGN_THEMES)
        rng.shuffle(shuffled_themes)
        used_budgets: set[float] = set()

        for idx in range(1, n_campaigns + 1):
            cid = f"CMP-{idx:03d}"
            campaign_ids.append(cid)
            ch_id = _CHANNELS[(idx - 1) % len(_CHANNELS)][0]
            cname = f"{shuffled_themes[(idx - 1) % len(shuffled_themes)]} {idx:02d}"
            c_status = "active" if idx <= n_campaigns - 2 else rng.choice(("active", "paused"))
            h_rate = round(rng.uniform(0.06, 0.14), 4)
            hist_rates[cid] = h_rate
            if bug_class == "historical_vs_current":
                cur_rate = round(h_rate * rng.uniform(1.38, 1.68), 4)
            else:
                cur_rate = round(h_rate * rng.uniform(1.08, 1.25), 4)
            budget = round(rng.uniform(12000.0, 96000.0), 2)
            while budget in used_budgets:
                budget = round(budget + 137.25, 2)
            used_budgets.add(budget)
            conn.execute(
                "INSERT INTO dim_campaigns VALUES (?, ?, ?, ?, ?, ?)",
                (cid, cname, ch_id, c_status, cur_rate, budget),
            )

            # 3. dim_ad_groups (3 per campaign)
            ag_list: list[str] = []
            for ag_i, ag_label in enumerate(_AD_GROUP_LABELS, start=1):
                ag_id = f"ADG-{idx:03d}-{ag_i}"
                ag_list.append(ag_id)
                bid_strat = rng.choice(_BID_STRATEGIES)
                conn.execute(
                    "INSERT INTO dim_ad_groups VALUES (?, ?, ?, ?)",
                    (ag_id, cid, f"{cname} - {ag_label}", bid_strat),
                )
            campaign_ad_groups[cid] = ag_list

        focus_campaign = rng.choice(campaign_ids)

        # 4. fact_daily_spend (~150..240 rows across prev_ym, ym, after_ym)
        spend_seq = 0
        for cid in campaign_ids:
            ag_list = campaign_ad_groups[cid]
            h_rate = hist_rates[cid]
            # Target month spend rows (8..13 per campaign)
            n_target_days = rng.randint(8, 13)
            days = rng.sample(range(1, 29), k=n_target_days)
            for day in sorted(days):
                spend_seq += 1
                ag_id = rng.choice(ag_list)
                base_spend = rng.uniform(180.0, 1250.0)
                if cid == focus_campaign:
                    base_spend *= rng.uniform(1.15, 1.35)
                spend_usd = round(base_spend, 2)
                impressions = rng.randint(6000, 75000)
                conn.execute(
                    "INSERT INTO fact_daily_spend VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (f"SPD-{spend_seq:05d}", cid, ag_id, f"{ym}-{day:02d}", spend_usd, h_rate, impressions),
                )
            # Adjacent months spend rows (3..5 per campaign)
            for _ in range(rng.randint(3, 5)):
                spend_seq += 1
                m_str = rng.choice(other_months)
                day = rng.randint(1, 28)
                ag_id = rng.choice(ag_list)
                spend_usd = round(rng.uniform(140.0, 950.0), 2)
                impressions = rng.randint(4000, 60000)
                conn.execute(
                    "INSERT INTO fact_daily_spend VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (f"SPD-{spend_seq:05d}", cid, ag_id, f"{m_str}-{day:02d}", spend_usd, h_rate, impressions),
                )

        # 5. raw_click_events (~240..380 rows with duplicates and bot/test/internal traffic)
        n_unique_clicks = rng.randint(180, 240)
        invalid_traffic_pool = ("bot", "test", "internal")
        valid_traffic_pool = ("paid", "organic")

        for c_idx in range(1, n_unique_clicks + 1):
            click_id = f"CLK-{c_idx:05d}"
            # Ensure every campaign gets steady coverage
            cid = campaign_ids[(c_idx - 1) % n_campaigns] if c_idx <= n_campaigns * 6 else rng.choice(campaign_ids)
            ag_id = rng.choice(campaign_ad_groups[cid])
            sess_id = f"SES-{c_idx:05d}"
            in_target = c_idx <= int(n_unique_clicks * 0.68)
            m_str = ym if in_target else rng.choice(other_months)
            day = rng.randint(1, 28)
            click_date = f"{m_str}-{day:02d}"

            # Guarantee both valid and invalid traffic across campaigns in target month
            if in_target and (c_idx % 5 == 0):
                traffic_type = invalid_traffic_pool[(c_idx // 5) % len(invalid_traffic_pool)]
            elif rng.random() < 0.78:
                traffic_type = rng.choice(valid_traffic_pool)
            else:
                traffic_type = rng.choice(invalid_traffic_pool)

            cost_base = rng.uniform(1.80, 24.50)
            if cid == focus_campaign:
                cost_base *= rng.uniform(1.10, 1.30)
            click_cost = round(cost_base, 2)
            ingested_base = f"{click_date}T08:{rng.randint(10, 50):02d}:00Z"

            conn.execute(
                """
                INSERT INTO raw_click_events (
                    click_id, ad_group_id, campaign_id, session_id,
                    click_date, traffic_type, click_cost_usd, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (click_id, ag_id, cid, sess_id, click_date, traffic_type, click_cost, ingested_base),
            )

            # Inject duplicate ingestion rows (~35% of target-month valid clicks + some others)
            should_dup = (
                (in_target and traffic_type in valid_traffic_pool and (c_idx % 3 == 0 or rng.random() < 0.25))
                or (not in_target and rng.random() < 0.15)
            )
            if should_dup:
                n_dups = rng.randint(1, 2)
                for d_i in range(1, n_dups + 1):
                    # Occasionally reuse exact ingested_at to exercise event_seq DESC tie-break
                    if d_i == 1 and c_idx % 9 == 0:
                        dup_ingested = ingested_base
                    else:
                        dup_ingested = f"{click_date}T{8 + d_i * 2:02d}:{rng.randint(10, 55):02d}:00Z"
                    revised_cost = round(click_cost * rng.uniform(0.92, 1.12), 2)
                    conn.execute(
                        """
                        INSERT INTO raw_click_events (
                            click_id, ad_group_id, campaign_id, session_id,
                            click_date, traffic_type, click_cost_usd, ingested_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (click_id, ag_id, cid, sess_id, click_date, traffic_type, revised_cost, dup_ingested),
                    )

        # 6. fact_conversions (~140..190 rows) & 7. bridge_conversion_touchpoints (~380..540 rows)
        n_conversions = rng.randint(145, 190)
        tp_seq = 0
        invalid_conv_statuses = ("bot", "test", "internal", "cancelled")

        for conv_idx in range(1, n_conversions + 1):
            conv_id = f"CNV-{conv_idx:05d}"
            sess_id = f"SES-C{conv_idx:05d}"
            in_target = conv_idx <= int(n_conversions * 0.70)
            m_str = ym if in_target else rng.choice(other_months)
            day = rng.randint(1, 28)
            conv_date_str = f"{m_str}-{day:02d}"
            conv_date = _parse_date(conv_date_str)

            # Status mix: guaranteed confirmed AND bot/test/internal/cancelled in target month
            if in_target and conv_idx <= n_campaigns * 4:
                conv_status = "confirmed"
            elif in_target and conv_idx % 4 == 0:
                conv_status = invalid_conv_statuses[(conv_idx // 4) % len(invalid_conv_statuses)]
            else:
                conv_status = "confirmed" if rng.random() < 0.74 else rng.choice(invalid_conv_statuses)

            # Pick primary (last_touch) campaign deterministically across all campaigns
            c_last = campaign_ids[(conv_idx - 1) % n_campaigns] if conv_idx <= n_campaigns * 5 else rng.choice(campaign_ids)

            rev_base = rng.uniform(140.0, 1750.0)
            if c_last == focus_campaign:
                rev_base *= rng.uniform(1.18, 1.40)
            conv_rev = round(rev_base, 2)

            # Nullable bonus_credit_usd: guaranteed mix of NULL and non-NULL per campaign
            if conv_idx <= n_campaigns * 2:
                bonus_credit: float | None = None if conv_idx <= n_campaigns else round(rng.uniform(18.0, 140.0), 2)
            else:
                bonus_credit = None if rng.random() < 0.55 else round(rng.uniform(15.0, 165.0), 2)

            conn.execute(
                "INSERT INTO fact_conversions VALUES (?, ?, ?, ?, ?, ?)",
                (conv_id, sess_id, conv_date_str, conv_rev, conv_status, bonus_credit),
            )

            # Build 2..4 touchpoints for this conversion
            n_touches = rng.randint(2, 4)
            weights = _WEIGHT_TEMPLATES[n_touches]

            # Build touchpoint specifications: oldest first, newest (last_touch) last
            # Guarantee same-campaign multi-adgroup fanout AND >7 day stale touchpoints
            touch_campaigns: list[str] = []
            other_campaigns = [c for c in campaign_ids if c != c_last]
            for t_i in range(n_touches - 1):
                if t_i == 0 and (conv_idx % 2 == 0 or rng.random() < 0.65):
                    # Same campaign as last_touch -> genuine same-campaign fanout!
                    touch_campaigns.append(c_last)
                else:
                    touch_campaigns.append(rng.choice(other_campaigns))
            touch_campaigns.append(c_last)  # final touchpoint is always last_touch

            # Days before conversion: strictly decreasing toward last_touch
            last_days = rng.randint(0, 5)  # always within 7-day window
            prior_days: list[int] = []
            for t_i in range(n_touches - 1):
                if t_i == 0 and (conv_idx % 2 == 1 or rng.random() < 0.60):
                    # Outside 7-day attribution window (9..26 days)
                    d_val = rng.randint(9, 26)
                else:
                    d_val = rng.randint(last_days + 1, 14)
                prior_days.append(d_val)
            prior_days.sort(reverse=True)
            all_days = prior_days + [last_days]

            used_ags_for_last = list(campaign_ad_groups[c_last])
            rng.shuffle(used_ags_for_last)
            ag_cursor = 0

            for t_idx in range(n_touches):
                tp_seq += 1
                t_cid = touch_campaigns[t_idx]
                if t_cid == c_last:
                    t_ag = used_ags_for_last[ag_cursor % len(used_ags_for_last)]
                    ag_cursor += 1
                else:
                    t_ag = rng.choice(campaign_ad_groups[t_cid])

                d_before = all_days[t_idx]
                t_click_date = (conv_date - dt.timedelta(days=d_before)).isoformat()
                if t_idx == n_touches - 1:
                    pos = "last_touch"
                elif t_idx == 0:
                    pos = "first_touch"
                else:
                    pos = "mid_touch"

                conn.execute(
                    "INSERT INTO bridge_conversion_touchpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        f"TP-{tp_seq:06d}",
                        conv_id,
                        t_cid,
                        t_ag,
                        t_click_date,
                        d_before,
                        pos,
                        weights[t_idx],
                    ),
                )

        conn.commit()
        return {
            "target_ym": ym,
            "target_start": start_date,
            "target_next": next_date,
            "affected_entity_id": focus_campaign,
            "campaign_ids": campaign_ids,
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
        ym = str(meta["target_ym"])
        start_date = str(meta.get("target_start") or _month_window(ym)[1])
        next_date = str(meta.get("target_next") or _month_window(ym)[2])
        task_rng = random.Random(seed * 104729 + 17)
        style = task_rng.randint(0, 1)

        broken_sql: str | None = None
        fixed_sql: str | None = None
        require_index_plan = False
        index_table_hint: str | None = None
        index_name_hint: str | None = None
        requires_query_fix = bug_class != "simple_lookup"
        query_rel_path: str | None = (
            None
            if not requires_query_fix
            else ("queries/solution.sql" if greenfield else "queries/failing_query.sql")
        )

        if bug_class == "join_fanout":
            report_name = f"Campaign-Influenced Conversion Revenue ({ym})"
            expected_columns = ("campaign_id", "confirmed_conversions", "influenced_revenue_usd")
            if style == 0:
                fixed_sql = (
                    "WITH distinct_campaign_conv AS (\n"
                    "    SELECT DISTINCT campaign_id, conversion_id\n"
                    "    FROM bridge_conversion_touchpoints\n"
                    ")\n"
                    "SELECT\n"
                    "    d.campaign_id,\n"
                    "    COUNT(c.conversion_id) AS confirmed_conversions,\n"
                    "    ROUND(SUM(c.conversion_revenue_usd), 2) AS influenced_revenue_usd\n"
                    "FROM distinct_campaign_conv d\n"
                    "JOIN fact_conversions c ON c.conversion_id = d.conversion_id\n"
                    "WHERE c.conversion_status = 'confirmed'\n"
                    f"  AND c.conversion_date >= '{start_date}'\n"
                    f"  AND c.conversion_date < '{next_date}'\n"
                    "GROUP BY d.campaign_id\n"
                    "ORDER BY influenced_revenue_usd DESC, d.campaign_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    b.campaign_id,\n"
                    "    COUNT(DISTINCT c.conversion_id) AS confirmed_conversions,\n"
                    "    ROUND(SUM(c.conversion_revenue_usd), 2) AS influenced_revenue_usd\n"
                    "FROM fact_conversions c\n"
                    "JOIN bridge_conversion_touchpoints b ON b.conversion_id = c.conversion_id\n"
                    "WHERE c.conversion_status = 'confirmed'\n"
                    f"  AND c.conversion_date >= '{start_date}'\n"
                    f"  AND c.conversion_date < '{next_date}'\n"
                    "GROUP BY b.campaign_id\n"
                    "ORDER BY influenced_revenue_usd DESC, b.campaign_id ASC;"
                )
            else:
                fixed_sql = (
                    "SELECT\n"
                    "    u.campaign_id,\n"
                    "    COUNT(c.conversion_id) AS confirmed_conversions,\n"
                    "    ROUND(SUM(c.conversion_revenue_usd), 2) AS influenced_revenue_usd\n"
                    "FROM (\n"
                    "    SELECT DISTINCT campaign_id, conversion_id\n"
                    "    FROM bridge_conversion_touchpoints\n"
                    ") u\n"
                    "INNER JOIN fact_conversions c ON c.conversion_id = u.conversion_id\n"
                    "WHERE c.conversion_status = 'confirmed'\n"
                    f"  AND c.conversion_date >= '{start_date}'\n"
                    f"  AND c.conversion_date < '{next_date}'\n"
                    "GROUP BY u.campaign_id\n"
                    "ORDER BY influenced_revenue_usd DESC, u.campaign_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    b.campaign_id,\n"
                    "    COUNT(c.conversion_id) AS confirmed_conversions,\n"
                    "    ROUND(SUM(c.conversion_revenue_usd), 2) AS influenced_revenue_usd\n"
                    "FROM bridge_conversion_touchpoints b\n"
                    "INNER JOIN fact_conversions c ON c.conversion_id = b.conversion_id\n"
                    "WHERE c.conversion_status = 'confirmed'\n"
                    f"  AND c.conversion_date >= '{start_date}'\n"
                    f"  AND c.conversion_date < '{next_date}'\n"
                    "GROUP BY b.campaign_id\n"
                    "ORDER BY influenced_revenue_usd DESC, b.campaign_id ASC;"
                )
            complaint_title = f"Inflated campaign-influenced revenue totals for {ym}"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` joins `fact_conversions` "
                    f"with `bridge_conversion_touchpoints` for {ym} (`conversion_date` in "
                    f"`[{start_date}, {next_date})`), and growth finance reports that campaign-level "
                    f"influenced revenue (`conversion_revenue_usd`) is dramatically overstated."
                ),
                report_symptom_intro=(
                    f"Growth finance flagged the `{report_name}` report for {ym}: campaign-influenced "
                    "revenue totals are substantially higher than actual confirmed conversion volume "
                    "for several campaigns with multi-touch journeys."
                ),
                symptom_only_intro=(
                    f"Our marketing leadership noticed that {ym} campaign-influenced conversion revenue "
                    "looks far too high—almost double or triple what finance booked—especially on "
                    "campaigns where shoppers clicked multiple ads before converting. "
                    f"Please produce the accurate {ym} campaign-influenced conversion revenue breakdown."
                ),
                output_spec_detailed=(
                    "Columns `(campaign_id, confirmed_conversions, influenced_revenue_usd)` rounded to "
                    "2 decimal places, ordered by `influenced_revenue_usd DESC, campaign_id ASC`."
                ),
                output_spec_business=(
                    "3 columns in order: (1) campaign identifier, (2) confirmed conversion count, "
                    "(3) campaign-influenced revenue in USD rounded to 2 decimal places; ordered "
                    "descending by column 3, then ascending by column 1."
                ),
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `campaign_id` and `key_metric_value` to row 1's "
                    "`influenced_revenue_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's campaign identifier (column 1) and "
                    "`key_metric_value` to its revenue figure (column 3)."
                ),
            )

        elif bug_class == "status_leak":
            report_name = f"Monthly Confirmed Attributed Revenue ({ym})"
            expected_columns = ("campaign_id", "confirmed_touchpoints", "attributed_revenue_usd")
            if style == 0:
                fixed_sql = (
                    "SELECT\n"
                    "    b.campaign_id,\n"
                    "    COUNT(*) AS confirmed_touchpoints,\n"
                    "    ROUND(SUM(c.conversion_revenue_usd * b.credit_weight), 2) AS attributed_revenue_usd\n"
                    "FROM bridge_conversion_touchpoints b\n"
                    "JOIN fact_conversions c ON c.conversion_id = b.conversion_id\n"
                    "WHERE c.conversion_status = 'confirmed'\n"
                    "  AND b.days_before_conversion <= 7\n"
                    f"  AND c.conversion_date >= '{start_date}'\n"
                    f"  AND c.conversion_date < '{next_date}'\n"
                    "GROUP BY b.campaign_id\n"
                    "ORDER BY attributed_revenue_usd DESC, b.campaign_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    b.campaign_id,\n"
                    "    COUNT(*) AS confirmed_touchpoints,\n"
                    "    ROUND(SUM(c.conversion_revenue_usd * b.credit_weight), 2) AS attributed_revenue_usd\n"
                    "FROM bridge_conversion_touchpoints b\n"
                    "JOIN fact_conversions c ON c.conversion_id = b.conversion_id\n"
                    "WHERE c.conversion_status != 'cancelled'\n"
                    "  AND b.days_before_conversion <= 7\n"
                    f"  AND c.conversion_date >= '{start_date}'\n"
                    f"  AND c.conversion_date < '{next_date}'\n"
                    "GROUP BY b.campaign_id\n"
                    "ORDER BY attributed_revenue_usd DESC, b.campaign_id ASC;"
                )
            else:
                fixed_sql = (
                    "WITH valid_conversions AS (\n"
                    "    SELECT conversion_id, conversion_revenue_usd\n"
                    "    FROM fact_conversions\n"
                    "    WHERE conversion_status = 'confirmed'\n"
                    f"      AND conversion_date >= '{start_date}'\n"
                    f"      AND conversion_date < '{next_date}'\n"
                    ")\n"
                    "SELECT\n"
                    "    b.campaign_id,\n"
                    "    COUNT(*) AS confirmed_touchpoints,\n"
                    "    ROUND(SUM(v.conversion_revenue_usd * b.credit_weight), 2) AS attributed_revenue_usd\n"
                    "FROM bridge_conversion_touchpoints b\n"
                    "INNER JOIN valid_conversions v ON v.conversion_id = b.conversion_id\n"
                    "WHERE b.days_before_conversion <= 7\n"
                    "GROUP BY b.campaign_id\n"
                    "ORDER BY attributed_revenue_usd DESC, b.campaign_id ASC;"
                )
                broken_sql = (
                    "WITH valid_conversions AS (\n"
                    "    SELECT conversion_id, conversion_revenue_usd\n"
                    "    FROM fact_conversions\n"
                    f"    WHERE conversion_date >= '{start_date}'\n"
                    f"      AND conversion_date < '{next_date}'\n"
                    ")\n"
                    "SELECT\n"
                    "    b.campaign_id,\n"
                    "    COUNT(*) AS confirmed_touchpoints,\n"
                    "    ROUND(SUM(v.conversion_revenue_usd * b.credit_weight), 2) AS attributed_revenue_usd\n"
                    "FROM bridge_conversion_touchpoints b\n"
                    "INNER JOIN valid_conversions v ON v.conversion_id = b.conversion_id\n"
                    "WHERE b.days_before_conversion <= 7\n"
                    "GROUP BY b.campaign_id\n"
                    "ORDER BY attributed_revenue_usd DESC, b.campaign_id ASC;"
                )
            complaint_title = f"Non-production traffic leaking into {ym} attributed revenue"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` aggregates weighted "
                    f"revenue from `fact_conversions` and `bridge_conversion_touchpoints` for {ym} "
                    f"(`conversion_date` in `[{start_date}, {next_date})`), but QA noticed invalid "
                    "`conversion_status` rows leaking into the campaign totals."
                ),
                report_symptom_intro=(
                    f"Performance marketing reported that `{report_name}` for {ym} is overstated "
                    "because non-qualifying conversions from automated or QA activity are leaking "
                    "into net attributed revenue."
                ),
                symptom_only_intro=(
                    f"Our {ym} campaign attribution figures are higher than verified customer bookings. "
                    "Analysts suspect invalid or non-customer conversion records are sneaking into "
                    f"the weighted attribution totals. Please deliver the clean {ym} campaign "
                    "attributed revenue table."
                ),
                output_spec_detailed=(
                    "Columns `(campaign_id, confirmed_touchpoints, attributed_revenue_usd)` rounded to "
                    "2 decimal places, ordered by `attributed_revenue_usd DESC, campaign_id ASC`."
                ),
                output_spec_business=(
                    "3 columns in order: (1) campaign identifier, (2) eligible confirmed touchpoint "
                    "count, (3) weighted attributed revenue in USD rounded to 2 decimal places; "
                    "ordered descending by column 3, then ascending by column 1."
                ),
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `campaign_id` and `key_metric_value` to row 1's "
                    "`attributed_revenue_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's campaign identifier (column 1) and "
                    "`key_metric_value` to its attributed revenue (column 3)."
                ),
            )

        elif bug_class == "null_propagation":
            report_name = f"Last-Touch Net Conversion Payout ({ym})"
            expected_columns = ("campaign_id", "confirmed_conversions", "net_payout_usd")
            if style == 0:
                fixed_sql = (
                    "SELECT\n"
                    "    b.campaign_id,\n"
                    "    COUNT(c.conversion_id) AS confirmed_conversions,\n"
                    "    ROUND(SUM(c.conversion_revenue_usd + COALESCE(c.bonus_credit_usd, 0.0)), 2) AS net_payout_usd\n"
                    "FROM fact_conversions c\n"
                    "JOIN bridge_conversion_touchpoints b\n"
                    "  ON b.conversion_id = c.conversion_id\n"
                    " AND b.touch_position = 'last_touch'\n"
                    "WHERE c.conversion_status = 'confirmed'\n"
                    f"  AND c.conversion_date >= '{start_date}'\n"
                    f"  AND c.conversion_date < '{next_date}'\n"
                    "GROUP BY b.campaign_id\n"
                    "ORDER BY net_payout_usd DESC, b.campaign_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    b.campaign_id,\n"
                    "    COUNT(c.conversion_id) AS confirmed_conversions,\n"
                    "    ROUND(SUM(c.conversion_revenue_usd + c.bonus_credit_usd), 2) AS net_payout_usd\n"
                    "FROM fact_conversions c\n"
                    "JOIN bridge_conversion_touchpoints b\n"
                    "  ON b.conversion_id = c.conversion_id\n"
                    " AND b.touch_position = 'last_touch'\n"
                    "WHERE c.conversion_status = 'confirmed'\n"
                    f"  AND c.conversion_date >= '{start_date}'\n"
                    f"  AND c.conversion_date < '{next_date}'\n"
                    "GROUP BY b.campaign_id\n"
                    "ORDER BY net_payout_usd DESC, b.campaign_id ASC;"
                )
            else:
                fixed_sql = (
                    "WITH last_touch_payouts AS (\n"
                    "    SELECT\n"
                    "        b.campaign_id,\n"
                    "        c.conversion_id,\n"
                    "        c.conversion_revenue_usd + COALESCE(c.bonus_credit_usd, 0.0) AS payout_usd\n"
                    "    FROM fact_conversions c\n"
                    "    INNER JOIN bridge_conversion_touchpoints b ON b.conversion_id = c.conversion_id\n"
                    "    WHERE b.touch_position = 'last_touch'\n"
                    "      AND c.conversion_status = 'confirmed'\n"
                    f"      AND c.conversion_date >= '{start_date}'\n"
                    f"      AND c.conversion_date < '{next_date}'\n"
                    ")\n"
                    "SELECT\n"
                    "    campaign_id,\n"
                    "    COUNT(conversion_id) AS confirmed_conversions,\n"
                    "    ROUND(SUM(payout_usd), 2) AS net_payout_usd\n"
                    "FROM last_touch_payouts\n"
                    "GROUP BY campaign_id\n"
                    "ORDER BY net_payout_usd DESC, campaign_id ASC;"
                )
                broken_sql = (
                    "WITH last_touch_payouts AS (\n"
                    "    SELECT\n"
                    "        b.campaign_id,\n"
                    "        c.conversion_id,\n"
                    "        c.conversion_revenue_usd + c.bonus_credit_usd AS payout_usd\n"
                    "    FROM fact_conversions c\n"
                    "    INNER JOIN bridge_conversion_touchpoints b ON b.conversion_id = c.conversion_id\n"
                    "    WHERE b.touch_position = 'last_touch'\n"
                    "      AND c.conversion_status = 'confirmed'\n"
                    f"      AND c.conversion_date >= '{start_date}'\n"
                    f"      AND c.conversion_date < '{next_date}'\n"
                    ")\n"
                    "SELECT\n"
                    "    campaign_id,\n"
                    "    COUNT(conversion_id) AS confirmed_conversions,\n"
                    "    ROUND(SUM(payout_usd), 2) AS net_payout_usd\n"
                    "FROM last_touch_payouts\n"
                    "GROUP BY campaign_id\n"
                    "ORDER BY net_payout_usd DESC, campaign_id ASC;"
                )
            complaint_title = f"Understated last-touch net conversion payouts for {ym}"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` computes last-touch "
                    f"net payout from `fact_conversions` (`conversion_revenue_usd`, `bonus_credit_usd`) "
                    f"and `bridge_conversion_touchpoints` for {ym}, but totals are missing more than "
                    "half of confirmed revenue."
                ),
                report_symptom_intro=(
                    f"Partner accounting flagged `{report_name}` for {ym}: net conversion payout "
                    "totals are way below confirmed conversion revenue, as if conversions without "
                    "bonus credits are vanishing from the sum."
                ),
                symptom_only_intro=(
                    f"For {ym}, our last-touch campaign payout numbers look mysteriously low compared "
                    "to the confirmed conversion counts right next to them—orders that had no "
                    "promotional bonus appear to be excluded from the dollar totals. Please produce "
                    f"the corrected {ym} last-touch net conversion payout breakdown."
                ),
                output_spec_detailed=(
                    "Columns `(campaign_id, confirmed_conversions, net_payout_usd)` rounded to "
                    "2 decimal places, ordered by `net_payout_usd DESC, campaign_id ASC`."
                ),
                output_spec_business=(
                    "3 columns in order: (1) campaign identifier, (2) confirmed conversion count, "
                    "(3) last-touch net conversion payout in USD rounded to 2 decimal places; "
                    "ordered descending by column 3, then ascending by column 1."
                ),
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `campaign_id` and `key_metric_value` to row 1's "
                    "`net_payout_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's campaign identifier (column 1) and "
                    "`key_metric_value` to its net payout (column 3)."
                ),
            )

        elif bug_class == "duplicate_ingestion":
            report_name = f"Deduplicated Valid Click Spend ({ym})"
            expected_columns = ("campaign_id", "valid_clicks", "valid_click_spend_usd")
            if style == 0:
                fixed_sql = (
                    "WITH ranked_clicks AS (\n"
                    "    SELECT\n"
                    "        click_id,\n"
                    "        campaign_id,\n"
                    "        click_date,\n"
                    "        traffic_type,\n"
                    "        click_cost_usd,\n"
                    "        ROW_NUMBER() OVER (\n"
                    "            PARTITION BY click_id\n"
                    "            ORDER BY ingested_at DESC, event_seq DESC\n"
                    "        ) AS rn\n"
                    "    FROM raw_click_events\n"
                    ")\n"
                    "SELECT\n"
                    "    campaign_id,\n"
                    "    COUNT(*) AS valid_clicks,\n"
                    "    ROUND(SUM(click_cost_usd), 2) AS valid_click_spend_usd\n"
                    "FROM ranked_clicks\n"
                    "WHERE rn = 1\n"
                    "  AND traffic_type IN ('paid', 'organic')\n"
                    f"  AND click_date >= '{start_date}'\n"
                    f"  AND click_date < '{next_date}'\n"
                    "GROUP BY campaign_id\n"
                    "ORDER BY valid_click_spend_usd DESC, campaign_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    campaign_id,\n"
                    "    COUNT(*) AS valid_clicks,\n"
                    "    ROUND(SUM(click_cost_usd), 2) AS valid_click_spend_usd\n"
                    "FROM raw_click_events\n"
                    "WHERE traffic_type IN ('paid', 'organic')\n"
                    f"  AND click_date >= '{start_date}'\n"
                    f"  AND click_date < '{next_date}'\n"
                    "GROUP BY campaign_id\n"
                    "ORDER BY valid_click_spend_usd DESC, campaign_id ASC;"
                )
            else:
                fixed_sql = (
                    "SELECT\n"
                    "    dedup.campaign_id,\n"
                    "    COUNT(*) AS valid_clicks,\n"
                    "    ROUND(SUM(dedup.click_cost_usd), 2) AS valid_click_spend_usd\n"
                    "FROM (\n"
                    "    SELECT\n"
                    "        campaign_id,\n"
                    "        click_date,\n"
                    "        traffic_type,\n"
                    "        click_cost_usd,\n"
                    "        ROW_NUMBER() OVER (\n"
                    "            PARTITION BY click_id\n"
                    "            ORDER BY ingested_at DESC, event_seq DESC\n"
                    "        ) AS rn\n"
                    "    FROM raw_click_events\n"
                    ") dedup\n"
                    "WHERE dedup.rn = 1\n"
                    "  AND dedup.traffic_type IN ('paid', 'organic')\n"
                    f"  AND dedup.click_date >= '{start_date}'\n"
                    f"  AND dedup.click_date < '{next_date}'\n"
                    "GROUP BY dedup.campaign_id\n"
                    "ORDER BY valid_click_spend_usd DESC, dedup.campaign_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    r.campaign_id,\n"
                    "    COUNT(r.click_id) AS valid_clicks,\n"
                    "    ROUND(SUM(r.click_cost_usd), 2) AS valid_click_spend_usd\n"
                    "FROM raw_click_events r\n"
                    "WHERE r.traffic_type IN ('paid', 'organic')\n"
                    f"  AND r.click_date >= '{start_date}'\n"
                    f"  AND r.click_date < '{next_date}'\n"
                    "GROUP BY r.campaign_id\n"
                    "ORDER BY valid_click_spend_usd DESC, r.campaign_id ASC;"
                )
            complaint_title = f"Overstated valid click spend after ETL replays in {ym}"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` aggregates `click_cost_usd` "
                    f"from `raw_click_events` for {ym}, but media buyers say spend totals are inflated "
                    "following duplicate click-log ingestion batches."
                ),
                report_symptom_intro=(
                    f"Media operations flagged `{report_name}` for {ym}: valid click counts and click "
                    "spend exceed ad-network invoices after repeated upstream feed deliveries."
                ),
                symptom_only_intro=(
                    f"Our {ym} valid click spend report is coming in noticeably higher than what the "
                    "ad networks billed us, likely because some click events were ingested more than "
                    f"once. Please produce the accurate {ym} valid click spend by campaign."
                ),
                output_spec_detailed=(
                    "Columns `(campaign_id, valid_clicks, valid_click_spend_usd)` rounded to "
                    "2 decimal places, ordered by `valid_click_spend_usd DESC, campaign_id ASC`."
                ),
                output_spec_business=(
                    "3 columns in order: (1) campaign identifier, (2) deduplicated valid click count, "
                    "(3) valid click spend in USD rounded to 2 decimal places; ordered descending by "
                    "column 3, then ascending by column 1."
                ),
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `campaign_id` and `key_metric_value` to row 1's "
                    "`valid_click_spend_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's campaign identifier (column 1) and "
                    "`key_metric_value` to its valid click spend (column 3)."
                ),
            )

        elif bug_class == "historical_vs_current":
            report_name = f"Monthly Agency Commission Fee ({ym})"
            expected_columns = ("campaign_id", "media_spend_usd", "commission_fee_usd")
            if style == 0:
                fixed_sql = (
                    "SELECT\n"
                    "    s.campaign_id,\n"
                    "    ROUND(SUM(s.spend_usd), 2) AS media_spend_usd,\n"
                    "    ROUND(SUM(s.spend_usd * s.rate_on_day), 2) AS commission_fee_usd\n"
                    "FROM fact_daily_spend s\n"
                    f"WHERE s.spend_date >= '{start_date}'\n"
                    f"  AND s.spend_date < '{next_date}'\n"
                    "GROUP BY s.campaign_id\n"
                    "ORDER BY commission_fee_usd DESC, s.campaign_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    s.campaign_id,\n"
                    "    ROUND(SUM(s.spend_usd), 2) AS media_spend_usd,\n"
                    "    ROUND(SUM(s.spend_usd * c.current_commission_rate), 2) AS commission_fee_usd\n"
                    "FROM fact_daily_spend s\n"
                    "JOIN dim_campaigns c ON c.campaign_id = s.campaign_id\n"
                    f"WHERE s.spend_date >= '{start_date}'\n"
                    f"  AND s.spend_date < '{next_date}'\n"
                    "GROUP BY s.campaign_id\n"
                    "ORDER BY commission_fee_usd DESC, s.campaign_id ASC;"
                )
            else:
                fixed_sql = (
                    "WITH daily_fees AS (\n"
                    "    SELECT\n"
                    "        s.campaign_id,\n"
                    "        s.spend_usd,\n"
                    "        s.spend_usd * s.rate_on_day AS fee_usd\n"
                    "    FROM fact_daily_spend s\n"
                    "    JOIN dim_campaigns c ON c.campaign_id = s.campaign_id\n"
                    f"    WHERE s.spend_date >= '{start_date}'\n"
                    f"      AND s.spend_date < '{next_date}'\n"
                    ")\n"
                    "SELECT\n"
                    "    campaign_id,\n"
                    "    ROUND(SUM(spend_usd), 2) AS media_spend_usd,\n"
                    "    ROUND(SUM(fee_usd), 2) AS commission_fee_usd\n"
                    "FROM daily_fees\n"
                    "GROUP BY campaign_id\n"
                    "ORDER BY commission_fee_usd DESC, campaign_id ASC;"
                )
                broken_sql = (
                    "WITH daily_fees AS (\n"
                    "    SELECT\n"
                    "        s.campaign_id,\n"
                    "        s.spend_usd,\n"
                    "        s.spend_usd * c.current_commission_rate AS fee_usd\n"
                    "    FROM fact_daily_spend s\n"
                    "    JOIN dim_campaigns c ON c.campaign_id = s.campaign_id\n"
                    f"    WHERE s.spend_date >= '{start_date}'\n"
                    f"      AND s.spend_date < '{next_date}'\n"
                    ")\n"
                    "SELECT\n"
                    "    campaign_id,\n"
                    "    ROUND(SUM(spend_usd), 2) AS media_spend_usd,\n"
                    "    ROUND(SUM(fee_usd), 2) AS commission_fee_usd\n"
                    "FROM daily_fees\n"
                    "GROUP BY campaign_id\n"
                    "ORDER BY commission_fee_usd DESC, campaign_id ASC;"
                )
            complaint_title = f"Agency commission fees drifted after rate amendment for {ym}"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` calculates agency fees "
                    f"across `fact_daily_spend` and `dim_campaigns` for {ym}, but finance noted that "
                    "historical fees changed retroactively after a recent contract rate update."
                ),
                report_symptom_intro=(
                    f"Finance challenged `{report_name}` for {ym}: historical agency commission fees "
                    "shifted upward after a newer commission schedule was entered."
                ),
                symptom_only_intro=(
                    f"After our media agency raised its fee rates this quarter, our historical {ym} "
                    "agency commission numbers unexpectedly jumped too. Please produce the accurate "
                    f"historical {ym} media spend and agency commission fee by campaign."
                ),
                output_spec_detailed=(
                    "Columns `(campaign_id, media_spend_usd, commission_fee_usd)` rounded to "
                    "2 decimal places, ordered by `commission_fee_usd DESC, campaign_id ASC`."
                ),
                output_spec_business=(
                    "3 columns in order: (1) campaign identifier, (2) monthly media spend in USD "
                    "rounded to 2 decimal places, (3) historical agency commission fee in USD "
                    "rounded to 2 decimal places; ordered descending by column 3, then ascending by column 1."
                ),
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `campaign_id` and `key_metric_value` to row 1's "
                    "`commission_fee_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's campaign identifier (column 1) and "
                    "`key_metric_value` to its commission fee (column 3)."
                ),
            )

        elif bug_class == "domain_formula":
            report_name = f"7-Day Multi-Touch Attributed Revenue ({ym})"
            expected_columns = ("campaign_id", "eligible_touchpoints", "attributed_revenue_usd")
            if style == 0:
                fixed_sql = (
                    "SELECT\n"
                    "    b.campaign_id,\n"
                    "    COUNT(*) AS eligible_touchpoints,\n"
                    "    ROUND(SUM(c.conversion_revenue_usd * b.credit_weight), 2) AS attributed_revenue_usd\n"
                    "FROM bridge_conversion_touchpoints b\n"
                    "JOIN fact_conversions c ON c.conversion_id = b.conversion_id\n"
                    "WHERE c.conversion_status = 'confirmed'\n"
                    "  AND b.days_before_conversion <= 7\n"
                    f"  AND c.conversion_date >= '{start_date}'\n"
                    f"  AND c.conversion_date < '{next_date}'\n"
                    "GROUP BY b.campaign_id\n"
                    "ORDER BY attributed_revenue_usd DESC, b.campaign_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    b.campaign_id,\n"
                    "    COUNT(*) AS eligible_touchpoints,\n"
                    "    ROUND(SUM(c.conversion_revenue_usd * b.credit_weight), 2) AS attributed_revenue_usd\n"
                    "FROM bridge_conversion_touchpoints b\n"
                    "JOIN fact_conversions c ON c.conversion_id = b.conversion_id\n"
                    "WHERE c.conversion_status = 'confirmed'\n"
                    f"  AND c.conversion_date >= '{start_date}'\n"
                    f"  AND c.conversion_date < '{next_date}'\n"
                    "GROUP BY b.campaign_id\n"
                    "ORDER BY attributed_revenue_usd DESC, b.campaign_id ASC;"
                )
            else:
                fixed_sql = (
                    "WITH eligible_touches AS (\n"
                    "    SELECT\n"
                    "        b.campaign_id,\n"
                    "        c.conversion_revenue_usd * b.credit_weight AS weighted_rev\n"
                    "    FROM bridge_conversion_touchpoints b\n"
                    "    INNER JOIN fact_conversions c ON c.conversion_id = b.conversion_id\n"
                    "    WHERE c.conversion_status = 'confirmed'\n"
                    "      AND b.days_before_conversion <= 7\n"
                    f"      AND c.conversion_date >= '{start_date}'\n"
                    f"      AND c.conversion_date < '{next_date}'\n"
                    ")\n"
                    "SELECT\n"
                    "    campaign_id,\n"
                    "    COUNT(*) AS eligible_touchpoints,\n"
                    "    ROUND(SUM(weighted_rev), 2) AS attributed_revenue_usd\n"
                    "FROM eligible_touches\n"
                    "GROUP BY campaign_id\n"
                    "ORDER BY attributed_revenue_usd DESC, campaign_id ASC;"
                )
                broken_sql = (
                    "WITH eligible_touches AS (\n"
                    "    SELECT\n"
                    "        b.campaign_id,\n"
                    "        c.conversion_revenue_usd AS weighted_rev\n"
                    "    FROM bridge_conversion_touchpoints b\n"
                    "    INNER JOIN fact_conversions c ON c.conversion_id = b.conversion_id\n"
                    "    WHERE c.conversion_status = 'confirmed'\n"
                    "      AND b.days_before_conversion <= 30\n"
                    f"      AND c.conversion_date >= '{start_date}'\n"
                    f"      AND c.conversion_date < '{next_date}'\n"
                    ")\n"
                    "SELECT\n"
                    "    campaign_id,\n"
                    "    COUNT(*) AS eligible_touchpoints,\n"
                    "    ROUND(SUM(weighted_rev), 2) AS attributed_revenue_usd\n"
                    "FROM eligible_touches\n"
                    "GROUP BY campaign_id\n"
                    "ORDER BY attributed_revenue_usd DESC, campaign_id ASC;"
                )
            complaint_title = f"Attribution window and credit formula mismatch for {ym}"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` aggregates attributed "
                    f"revenue from `fact_conversions` and `bridge_conversion_touchpoints` for {ym}, "
                    "but marketing analytics says the attribution policy rules are not being applied properly."
                ),
                report_symptom_intro=(
                    f"Marketing analytics flagged `{report_name}` for {ym}: attributed revenue does "
                    "not match the official multi-touch attribution policy."
                ),
                symptom_only_intro=(
                    f"Our {ym} campaign attribution revenue numbers look inflated because older ad "
                    "interactions and unweighted credit are slipping past the official attribution "
                    f"policy. Please compute the policy-compliant {ym} attributed revenue per campaign."
                ),
                output_spec_detailed=(
                    "Columns `(campaign_id, eligible_touchpoints, attributed_revenue_usd)` rounded to "
                    "2 decimal places, ordered by `attributed_revenue_usd DESC, campaign_id ASC`."
                ),
                output_spec_business=(
                    "3 columns in order: (1) campaign identifier, (2) policy-eligible touchpoint count, "
                    "(3) attributed revenue in USD rounded to 2 decimal places; ordered descending by "
                    "column 3, then ascending by column 1."
                ),
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `campaign_id` and `key_metric_value` to row 1's "
                    "`attributed_revenue_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's campaign identifier (column 1) and "
                    "`key_metric_value` to its attributed revenue (column 3)."
                ),
            )

        elif bug_class == "non_sargable_date":
            report_name = f"Monthly Raw Click Ingestion Summary ({ym})"
            expected_columns = ("campaign_id", "raw_click_events", "raw_click_cost_usd")
            require_index_plan = True
            index_table_hint = "raw_click_events"
            index_name_hint = "idx_raw_click_events_date"
            if style == 0:
                fixed_sql = (
                    "SELECT\n"
                    "    campaign_id,\n"
                    "    COUNT(*) AS raw_click_events,\n"
                    "    ROUND(SUM(click_cost_usd), 2) AS raw_click_cost_usd\n"
                    "FROM raw_click_events\n"
                    f"WHERE click_date >= '{start_date}'\n"
                    f"  AND click_date < '{next_date}'\n"
                    "GROUP BY campaign_id\n"
                    "ORDER BY raw_click_cost_usd DESC, campaign_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    campaign_id,\n"
                    "    COUNT(*) AS raw_click_events,\n"
                    "    ROUND(SUM(click_cost_usd), 2) AS raw_click_cost_usd\n"
                    "FROM raw_click_events\n"
                    f"WHERE strftime('%Y-%m', click_date) = '{ym}'\n"
                    "GROUP BY campaign_id\n"
                    "ORDER BY raw_click_cost_usd DESC, campaign_id ASC;"
                )
            else:
                fixed_sql = (
                    "SELECT\n"
                    "    r.campaign_id,\n"
                    "    COUNT(r.event_seq) AS raw_click_events,\n"
                    "    ROUND(SUM(r.click_cost_usd), 2) AS raw_click_cost_usd\n"
                    "FROM raw_click_events r\n"
                    f"WHERE r.click_date >= '{start_date}'\n"
                    f"  AND r.click_date < '{next_date}'\n"
                    "GROUP BY r.campaign_id\n"
                    "ORDER BY raw_click_cost_usd DESC, r.campaign_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    r.campaign_id,\n"
                    "    COUNT(r.event_seq) AS raw_click_events,\n"
                    "    ROUND(SUM(r.click_cost_usd), 2) AS raw_click_cost_usd\n"
                    "FROM raw_click_events r\n"
                    f"WHERE substr(r.click_date, 1, 7) = '{ym}'\n"
                    "GROUP BY r.campaign_id\n"
                    "ORDER BY raw_click_cost_usd DESC, r.campaign_id ASC;"
                )
            complaint_title = f"Full table scan SLA violation on {ym} click ingestion query"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=False,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` returns the expected "
                    f"numbers for {ym}, but DBA monitoring flagged a full table scan on "
                    "`raw_click_events` because the filter on `click_date` defeats the index."
                ),
                report_symptom_intro=(
                    f"Database operations flagged `{report_name}` for {ym}: the query in "
                    "`queries/failing_query.sql` triggers a full table scan instead of an index search "
                    "on the date column while preserving the exact same output rows."
                ),
                symptom_only_intro=(
                    f"Our {ym} raw click volume query in `queries/failing_query.sql` is running slow "
                    "in production because its monthly date filter prevents SQLite from using the "
                    "date index. Rewrite the query so `EXPLAIN QUERY PLAN` uses an index search "
                    "with no table scan while returning the exact same results."
                ),
                output_spec_detailed=(
                    "Preserve exact columns `(campaign_id, raw_click_events, raw_click_cost_usd)` "
                    "and ordering `raw_click_cost_usd DESC, campaign_id ASC`."
                ),
                output_spec_business=(
                    "Preserve the exact same 3 columns and values in order: (1) campaign identifier, "
                    "(2) raw click event count, (3) total raw click cost in USD rounded to 2 decimals; "
                    "ordered descending by column 3, then ascending by column 1."
                ),
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `campaign_id` and `key_metric_value` to row 1's "
                    "`raw_click_cost_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's campaign identifier (column 1) and "
                    "`key_metric_value` to its total raw click cost (column 3)."
                ),
                extra_constraint=(
                    "`EXPLAIN QUERY PLAN` must perform an index `SEARCH` with zero full-table `SCAN` steps."
                ),
            )

        elif bug_class == "cross_table_reconciliation":
            report_name = f"Campaign Net Margin Reconciliation ({ym})"
            expected_columns = (
                "campaign_id",
                "total_spend_usd",
                "attributed_revenue_usd",
                "net_margin_usd",
            )
            if style == 0:
                fixed_sql = (
                    "WITH daily_spend AS (\n"
                    "    SELECT\n"
                    "        campaign_id,\n"
                    "        SUM(spend_usd) AS daily_spend_usd\n"
                    "    FROM fact_daily_spend\n"
                    f"    WHERE spend_date >= '{start_date}'\n"
                    f"      AND spend_date < '{next_date}'\n"
                    "    GROUP BY campaign_id\n"
                    "),\n"
                    "dedup_clicks AS (\n"
                    "    SELECT\n"
                    "        campaign_id,\n"
                    "        click_date,\n"
                    "        traffic_type,\n"
                    "        click_cost_usd,\n"
                    "        ROW_NUMBER() OVER (\n"
                    "            PARTITION BY click_id\n"
                    "            ORDER BY ingested_at DESC, event_seq DESC\n"
                    "        ) AS rn\n"
                    "    FROM raw_click_events\n"
                    "),\n"
                    "valid_click_spend AS (\n"
                    "    SELECT\n"
                    "        campaign_id,\n"
                    "        SUM(click_cost_usd) AS click_spend_usd\n"
                    "    FROM dedup_clicks\n"
                    "    WHERE rn = 1\n"
                    "      AND traffic_type IN ('paid', 'organic')\n"
                    f"      AND click_date >= '{start_date}'\n"
                    f"      AND click_date < '{next_date}'\n"
                    "    GROUP BY campaign_id\n"
                    "),\n"
                    "attr_rev AS (\n"
                    "    SELECT\n"
                    "        b.campaign_id,\n"
                    "        SUM(c.conversion_revenue_usd * b.credit_weight) AS attributed_revenue_usd\n"
                    "    FROM bridge_conversion_touchpoints b\n"
                    "    JOIN fact_conversions c ON c.conversion_id = b.conversion_id\n"
                    "    WHERE c.conversion_status = 'confirmed'\n"
                    "      AND b.days_before_conversion <= 7\n"
                    f"      AND c.conversion_date >= '{start_date}'\n"
                    f"      AND c.conversion_date < '{next_date}'\n"
                    "    GROUP BY b.campaign_id\n"
                    "),\n"
                    "combined AS (\n"
                    "    SELECT\n"
                    "        dc.campaign_id,\n"
                    "        ROUND(COALESCE(ds.daily_spend_usd, 0.0) + COALESCE(vc.click_spend_usd, 0.0), 2) AS total_spend_usd,\n"
                    "        ROUND(COALESCE(ar.attributed_revenue_usd, 0.0), 2) AS attributed_revenue_usd\n"
                    "    FROM dim_campaigns dc\n"
                    "    LEFT JOIN daily_spend ds ON ds.campaign_id = dc.campaign_id\n"
                    "    LEFT JOIN valid_click_spend vc ON vc.campaign_id = dc.campaign_id\n"
                    "    LEFT JOIN attr_rev ar ON ar.campaign_id = dc.campaign_id\n"
                    ")\n"
                    "SELECT\n"
                    "    campaign_id,\n"
                    "    total_spend_usd,\n"
                    "    attributed_revenue_usd,\n"
                    "    ROUND(attributed_revenue_usd - total_spend_usd, 2) AS net_margin_usd\n"
                    "FROM combined\n"
                    "WHERE total_spend_usd > 0 OR attributed_revenue_usd > 0\n"
                    "ORDER BY net_margin_usd DESC, campaign_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    dc.campaign_id,\n"
                    "    ROUND(COALESCE(SUM(s.spend_usd), 0.0) + COALESCE(SUM(r.click_cost_usd), 0.0), 2) AS total_spend_usd,\n"
                    "    ROUND(COALESCE(SUM(c.conversion_revenue_usd * b.credit_weight), 0.0), 2) AS attributed_revenue_usd,\n"
                    "    ROUND(\n"
                    "        COALESCE(SUM(c.conversion_revenue_usd * b.credit_weight), 0.0)\n"
                    "        - (COALESCE(SUM(s.spend_usd), 0.0) + COALESCE(SUM(r.click_cost_usd), 0.0)),\n"
                    "        2\n"
                    "    ) AS net_margin_usd\n"
                    "FROM dim_campaigns dc\n"
                    "LEFT JOIN fact_daily_spend s\n"
                    f"  ON s.campaign_id = dc.campaign_id AND s.spend_date >= '{start_date}' AND s.spend_date < '{next_date}'\n"
                    "LEFT JOIN raw_click_events r\n"
                    f"  ON r.campaign_id = dc.campaign_id AND r.click_date >= '{start_date}' AND r.click_date < '{next_date}'\n"
                    "LEFT JOIN bridge_conversion_touchpoints b ON b.campaign_id = dc.campaign_id\n"
                    "LEFT JOIN fact_conversions c\n"
                    f"  ON c.conversion_id = b.conversion_id AND c.conversion_date >= '{start_date}' AND c.conversion_date < '{next_date}'\n"
                    "GROUP BY dc.campaign_id\n"
                    "ORDER BY net_margin_usd DESC, dc.campaign_id ASC;"
                )
            else:
                fixed_sql = (
                    "WITH spend_by_campaign AS (\n"
                    "    SELECT\n"
                    "        dc.campaign_id,\n"
                    "        ROUND(COALESCE(ds.daily_spend, 0.0) + COALESCE(cs.click_spend, 0.0), 2) AS total_spend_usd\n"
                    "    FROM dim_campaigns dc\n"
                    "    LEFT JOIN (\n"
                    "        SELECT campaign_id, SUM(spend_usd) AS daily_spend\n"
                    "        FROM fact_daily_spend\n"
                    f"        WHERE spend_date >= '{start_date}' AND spend_date < '{next_date}'\n"
                    "        GROUP BY campaign_id\n"
                    "    ) ds ON ds.campaign_id = dc.campaign_id\n"
                    "    LEFT JOIN (\n"
                    "        SELECT campaign_id, SUM(click_cost_usd) AS click_spend\n"
                    "        FROM (\n"
                    "            SELECT\n"
                    "                campaign_id,\n"
                    "                click_date,\n"
                    "                traffic_type,\n"
                    "                click_cost_usd,\n"
                    "                ROW_NUMBER() OVER (PARTITION BY click_id ORDER BY ingested_at DESC, event_seq DESC) AS rn\n"
                    "            FROM raw_click_events\n"
                    "        )\n"
                    "        WHERE rn = 1\n"
                    "          AND traffic_type IN ('paid', 'organic')\n"
                    f"          AND click_date >= '{start_date}' AND click_date < '{next_date}'\n"
                    "        GROUP BY campaign_id\n"
                    "    ) cs ON cs.campaign_id = dc.campaign_id\n"
                    "),\n"
                    "rev_by_campaign AS (\n"
                    "    SELECT\n"
                    "        b.campaign_id,\n"
                    "        ROUND(SUM(c.conversion_revenue_usd * b.credit_weight), 2) AS attributed_revenue_usd\n"
                    "    FROM bridge_conversion_touchpoints b\n"
                    "    INNER JOIN fact_conversions c ON c.conversion_id = b.conversion_id\n"
                    "    WHERE c.conversion_status = 'confirmed'\n"
                    "      AND b.days_before_conversion <= 7\n"
                    f"      AND c.conversion_date >= '{start_date}' AND c.conversion_date < '{next_date}'\n"
                    "    GROUP BY b.campaign_id\n"
                    ")\n"
                    "SELECT\n"
                    "    s.campaign_id,\n"
                    "    s.total_spend_usd,\n"
                    "    COALESCE(r.attributed_revenue_usd, 0.0) AS attributed_revenue_usd,\n"
                    "    ROUND(COALESCE(r.attributed_revenue_usd, 0.0) - s.total_spend_usd, 2) AS net_margin_usd\n"
                    "FROM spend_by_campaign s\n"
                    "LEFT JOIN rev_by_campaign r ON r.campaign_id = s.campaign_id\n"
                    "WHERE s.total_spend_usd > 0 OR COALESCE(r.attributed_revenue_usd, 0.0) > 0\n"
                    "ORDER BY net_margin_usd DESC, s.campaign_id ASC;"
                )
                broken_sql = (
                    "WITH spend_by_campaign AS (\n"
                    "    SELECT\n"
                    "        dc.campaign_id,\n"
                    "        ROUND(COALESCE(ds.daily_spend, 0.0) + COALESCE(cs.click_spend, 0.0), 2) AS total_spend_usd\n"
                    "    FROM dim_campaigns dc\n"
                    "    LEFT JOIN (\n"
                    "        SELECT campaign_id, SUM(spend_usd) AS daily_spend\n"
                    "        FROM fact_daily_spend\n"
                    f"        WHERE spend_date >= '{start_date}' AND spend_date < '{next_date}'\n"
                    "        GROUP BY campaign_id\n"
                    "    ) ds ON ds.campaign_id = dc.campaign_id\n"
                    "    LEFT JOIN (\n"
                    "        SELECT campaign_id, SUM(click_cost_usd) AS click_spend\n"
                    "        FROM raw_click_events\n"
                    f"        WHERE click_date >= '{start_date}' AND click_date < '{next_date}'\n"
                    "        GROUP BY campaign_id\n"
                    "    ) cs ON cs.campaign_id = dc.campaign_id\n"
                    "),\n"
                    "rev_by_campaign AS (\n"
                    "    SELECT\n"
                    "        b.campaign_id,\n"
                    "        ROUND(SUM(c.conversion_revenue_usd * b.credit_weight), 2) AS attributed_revenue_usd\n"
                    "    FROM bridge_conversion_touchpoints b\n"
                    "    INNER JOIN fact_conversions c ON c.conversion_id = b.conversion_id\n"
                    f"    WHERE c.conversion_date >= '{start_date}' AND c.conversion_date < '{next_date}'\n"
                    "    GROUP BY b.campaign_id\n"
                    ")\n"
                    "SELECT\n"
                    "    s.campaign_id,\n"
                    "    s.total_spend_usd,\n"
                    "    COALESCE(r.attributed_revenue_usd, 0.0) AS attributed_revenue_usd,\n"
                    "    ROUND(COALESCE(r.attributed_revenue_usd, 0.0) - s.total_spend_usd, 2) AS net_margin_usd\n"
                    "FROM spend_by_campaign s\n"
                    "LEFT JOIN rev_by_campaign r ON r.campaign_id = s.campaign_id\n"
                    "WHERE s.total_spend_usd > 0 OR COALESCE(r.attributed_revenue_usd, 0.0) > 0\n"
                    "ORDER BY net_margin_usd DESC, s.campaign_id ASC;"
                )
            complaint_title = f"Spend vs. attributed revenue reconciliation mismatch for {ym}"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` reconciles daily spend "
                    "(`fact_daily_spend`) and valid click spend (`raw_click_events`) against attributed "
                    f"revenue (`fact_conversions`, `bridge_conversion_touchpoints`) for {ym}, but the "
                    "resulting `net_margin_usd` figures are severely distorted."
                ),
                report_symptom_intro=(
                    f"FP&A flagged `{report_name}` for {ym}: total spend, attributed revenue, and net "
                    "margin per campaign fail to reconcile against the official marketing rules."
                ),
                symptom_only_intro=(
                    f"Finance and marketing cannot agree on {ym} campaign profitability: the current "
                    "net margin reconciliation double-counts costs and includes invalid attribution "
                    f"credits. Please produce the accurate {ym} campaign spend vs. attributed revenue "
                    "net margin reconciliation."
                ),
                output_spec_detailed=(
                    "Columns `(campaign_id, total_spend_usd, attributed_revenue_usd, net_margin_usd)` "
                    "rounded to 2 decimal places, ordered by `net_margin_usd DESC, campaign_id ASC`."
                ),
                output_spec_business=(
                    "4 columns in order: (1) campaign identifier, (2) total combined spend in USD, "
                    "(3) policy-compliant attributed revenue in USD, (4) net margin in USD "
                    "(all currency columns rounded to 2 decimal places); ordered descending by "
                    "column 4, then ascending by column 1."
                ),
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `campaign_id` and `key_metric_value` to row 1's "
                    "`net_margin_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's campaign identifier (column 1) and "
                    "`key_metric_value` to its net margin (column 4)."
                ),
            )

        elif bug_class == "missing_group_by":
            report_name = f"Monthly Media Spend by Campaign ({ym})"
            if style == 0:
                expected_columns = ("campaign_id", "campaign_name", "total_spend_usd")
                fixed_sql = (
                    "SELECT\n"
                    "    c.campaign_id,\n"
                    "    c.campaign_name,\n"
                    "    ROUND(SUM(s.spend_usd), 2) AS total_spend_usd\n"
                    "FROM fact_daily_spend s\n"
                    "JOIN dim_campaigns c ON c.campaign_id = s.campaign_id\n"
                    f"WHERE s.spend_date >= '{start_date}'\n"
                    f"  AND s.spend_date < '{next_date}'\n"
                    "GROUP BY c.campaign_id, c.campaign_name\n"
                    "ORDER BY total_spend_usd DESC, c.campaign_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    c.campaign_id,\n"
                    "    c.campaign_name,\n"
                    "    ROUND(SUM(s.spend_usd), 2) AS total_spend_usd\n"
                    "FROM fact_daily_spend s\n"
                    "JOIN dim_campaigns c ON c.campaign_id = s.campaign_id\n"
                    f"WHERE s.spend_date >= '{start_date}'\n"
                    f"  AND s.spend_date < '{next_date}'\n"
                    "ORDER BY total_spend_usd DESC, c.campaign_id ASC;"
                )
                out_det = (
                    "Columns `(campaign_id, campaign_name, total_spend_usd)` rounded to 2 decimal places, "
                    "ordered by `total_spend_usd DESC, campaign_id ASC`."
                )
                out_bus = (
                    "3 columns in order: (1) campaign identifier, (2) campaign display name, "
                    "(3) total monthly media spend in USD rounded to 2 decimal places; ordered "
                    "descending by column 3, then ascending by column 1."
                )
            else:
                expected_columns = ("campaign_id", "channel_id", "total_spend_usd")
                fixed_sql = (
                    "SELECT\n"
                    "    c.campaign_id,\n"
                    "    c.channel_id,\n"
                    "    ROUND(SUM(s.spend_usd), 2) AS total_spend_usd\n"
                    "FROM fact_daily_spend s\n"
                    "INNER JOIN dim_campaigns c ON c.campaign_id = s.campaign_id\n"
                    f"WHERE s.spend_date >= '{start_date}'\n"
                    f"  AND s.spend_date < '{next_date}'\n"
                    "GROUP BY c.campaign_id, c.channel_id\n"
                    "ORDER BY total_spend_usd DESC, c.campaign_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    c.campaign_id,\n"
                    "    c.channel_id,\n"
                    "    ROUND(SUM(s.spend_usd), 2) AS total_spend_usd\n"
                    "FROM fact_daily_spend s\n"
                    "INNER JOIN dim_campaigns c ON c.campaign_id = s.campaign_id\n"
                    f"WHERE s.spend_date >= '{start_date}'\n"
                    f"  AND s.spend_date < '{next_date}'\n"
                    "GROUP BY c.channel_id\n"
                    "ORDER BY total_spend_usd DESC, c.campaign_id ASC;"
                )
                out_det = (
                    "Columns `(campaign_id, channel_id, total_spend_usd)` rounded to 2 decimal places, "
                    "ordered by `total_spend_usd DESC, campaign_id ASC`."
                )
                out_bus = (
                    "3 columns in order: (1) campaign identifier, (2) channel identifier, "
                    "(3) total monthly media spend in USD rounded to 2 decimal places; ordered "
                    "descending by column 3, then ascending by column 1."
                )
            complaint_title = f"Collapsed rows in {ym} campaign spend summary"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=False,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` sums `spend_usd` from "
                    f"`fact_daily_spend` joined to `dim_campaigns` for {ym}, but the output is collapsing "
                    "multiple campaigns into fewer rows because of a missing `GROUP BY` grouping."
                ),
                report_symptom_intro=(
                    f"Analysts reported that `{report_name}` in `queries/failing_query.sql` for {ym} "
                    "returns too few rows—multiple campaigns are being collapsed together instead of "
                    "one row per campaign."
                ),
                symptom_only_intro=(
                    f"The {ym} campaign spend query in `queries/failing_query.sql` is collapsing rows "
                    "instead of returning one line per campaign."
                ),
                output_spec_detailed=out_det,
                output_spec_business=out_bus,
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `campaign_id` and `key_metric_value` to row 1's "
                    "`total_spend_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's campaign identifier (column 1) and "
                    "`key_metric_value` to its total spend (column 3)."
                ),
            )

        elif bug_class == "simple_lookup":
            if style == 0:
                report_name = "Active Campaign Budget Ranking"
                expected_columns = ("campaign_id", "campaign_name", "budget_usd")
                lookup_sql = (
                    "SELECT\n"
                    "    campaign_id,\n"
                    "    campaign_name,\n"
                    "    ROUND(budget_usd, 2) AS budget_usd\n"
                    "FROM dim_campaigns\n"
                    "WHERE campaign_status = 'active'\n"
                    "ORDER BY budget_usd DESC, campaign_id ASC;"
                )
                complaint_title = "Quick lookup: largest active campaign budget"
                complaint_body = _format_complaint(
                    clarity_level=clarity_level,
                    greenfield=False,
                    query_rel_path=None,
                    detailed_intro=(
                        "Please run a read-only lookup against `dim_campaigns` to find the active "
                        "campaign (`campaign_status = 'active'`) with the largest `budget_usd`."
                    ),
                    report_symptom_intro=(
                        f"Please run a read-only lookup for `{report_name}` to identify which active "
                        "campaign has the largest allocated media budget."
                    ),
                    symptom_only_intro=(
                        "Marketing leadership needs a quick ad-hoc answer: which currently active "
                        "campaign has the largest allocated media budget, and what is that budget in USD?"
                    ),
                    output_spec_detailed=(
                        "Query returning `(campaign_id, campaign_name, budget_usd)` ordered by "
                        "`budget_usd DESC, campaign_id ASC`."
                    ),
                    output_spec_business=(
                        "Read-only query identifying the active campaign with the highest allocated "
                        "budget in USD (rounded to 2 decimal places), tie-breaking ascending by campaign identifier."
                    ),
                    diagnosis_spec_detailed=(
                        "Set `affected_entity_id` to the top `campaign_id` and `key_metric_value` to its `budget_usd`."
                    ),
                    diagnosis_spec_business=(
                        "Set `affected_entity_id` to the top campaign identifier and `key_metric_value` "
                        "to its allocated budget in USD."
                    ),
                )
            else:
                report_name = f"Top Campaign Daily Spend Lookup ({ym})"
                expected_columns = ("campaign_id", "spend_days", "total_spend_usd")
                lookup_sql = (
                    "SELECT\n"
                    "    campaign_id,\n"
                    "    COUNT(*) AS spend_days,\n"
                    "    ROUND(SUM(spend_usd), 2) AS total_spend_usd\n"
                    "FROM fact_daily_spend\n"
                    f"WHERE spend_date >= '{start_date}'\n"
                    f"  AND spend_date < '{next_date}'\n"
                    "GROUP BY campaign_id\n"
                    "ORDER BY total_spend_usd DESC, campaign_id ASC;"
                )
                complaint_title = f"Quick lookup: highest-spend campaign in {ym}"
                complaint_body = _format_complaint(
                    clarity_level=clarity_level,
                    greenfield=False,
                    query_rel_path=None,
                    detailed_intro=(
                        f"Please run a read-only lookup against `fact_daily_spend` for {ym} "
                        f"(`spend_date` in `[{start_date}, {next_date})`) to find the `campaign_id` "
                        "with the highest total `spend_usd`."
                    ),
                    report_symptom_intro=(
                        f"Please run a read-only lookup for `{report_name}` to identify which campaign "
                        f"had the highest recorded daily media spend in {ym}."
                    ),
                    symptom_only_intro=(
                        f"Finance wants a quick ad-hoc lookup: which campaign recorded the highest "
                        f"total daily media spend during {ym}, and what was its total spend in USD?"
                    ),
                    output_spec_detailed=(
                        "Query returning `(campaign_id, spend_days, total_spend_usd)` rounded to "
                        "2 decimal places, ordered by `total_spend_usd DESC, campaign_id ASC`."
                    ),
                    output_spec_business=(
                        "Read-only query identifying the campaign with the largest total daily media "
                        f"spend in {ym} (rounded to 2 decimal places), tie-breaking ascending by campaign identifier."
                    ),
                    diagnosis_spec_detailed=(
                        "Set `affected_entity_id` to the top `campaign_id` and `key_metric_value` to its "
                        "`total_spend_usd`."
                    ),
                    diagnosis_spec_business=(
                        "Set `affected_entity_id` to the top campaign identifier and `key_metric_value` "
                        "to its total media spend in USD."
                    ),
                )
        else:
            raise ValueError(f"Unsupported bug_class for {self.domain_id}: {bug_class}")

        if greenfield:
            broken_sql = None

        eval_sql = fixed_sql if fixed_sql is not None else lookup_sql
        expected_rows = [tuple(row) for row in conn.execute(eval_sql).fetchall()]
        if not expected_rows:
            raise RuntimeError(
                f"{self.domain_id}/{bug_class} seed={seed} ym={ym} produced empty expected_rows"
            )

        affected_entity_id = str(expected_rows[0][0])
        key_metric_value = expected_rows[0][-1]

        return DomainTaskContent(
            bug_class=bug_class,
            domain_id=self.domain_id,
            clarity_level=clarity_level,
            greenfield=greenfield,
            requires_query_fix=requires_query_fix,
            query_rel_path=query_rel_path,
            broken_sql=broken_sql,
            fixed_sql=fixed_sql,
            expected_columns=expected_columns,
            expected_rows=expected_rows,
            affected_entity_id=affected_entity_id,
            key_metric_value=key_metric_value,
            evidence_sql=eval_sql,
            complaint_title=complaint_title,
            complaint_body=complaint_body,
            report_name=report_name,
            require_index_plan=require_index_plan,
            index_table_hint=index_table_hint,
            index_name_hint=index_name_hint,
            ground_truth_meta={
                "target_ym": ym,
                "target_start": start_date,
                "target_next": next_date,
                "sql_style": style,
                "domain_id": self.domain_id,
            },
        )
