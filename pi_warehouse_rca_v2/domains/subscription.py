"""Held-out Final B domain: B2B SaaS Subscription Billing (8-table schema).

Truly distinct schema with:
- 8 tables: dim_billing_accounts, dim_plans, dim_plan_price_history, fact_subscriptions,
  fact_invoices, fact_invoice_lines, raw_payment_events, fact_refunds.
- 1:M fan-out: fact_invoices -> fact_invoice_lines.
- M:N path: fact_invoices <-> raw_payment_events <-> fact_refunds.
- Append-only duplicated raw table: raw_payment_events (with indexed payment_date).
- Nullable arithmetic column: fact_invoices.credit_memo_usd.
- Historical vs mutable pricing: dim_plan_price_history vs dim_plans.current_seat_price.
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
CREATE TABLE dim_billing_accounts (
    account_id TEXT PRIMARY KEY,
    account_name TEXT NOT NULL,
    segment TEXT NOT NULL,
    country TEXT NOT NULL,
    account_status TEXT NOT NULL
);

CREATE TABLE dim_plans (
    plan_id TEXT PRIMARY KEY,
    plan_name TEXT NOT NULL,
    billing_cycle TEXT NOT NULL,
    current_seat_price REAL NOT NULL,
    grace_period_days INTEGER NOT NULL
);

CREATE TABLE dim_plan_price_history (
    price_hist_id TEXT PRIMARY KEY,
    plan_id TEXT NOT NULL REFERENCES dim_plans(plan_id),
    effective_month TEXT NOT NULL,
    historical_seat_price REAL NOT NULL
);

CREATE TABLE fact_subscriptions (
    subscription_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES dim_billing_accounts(account_id),
    plan_id TEXT NOT NULL REFERENCES dim_plans(plan_id),
    seat_count INTEGER NOT NULL,
    start_date TEXT NOT NULL,
    sub_status TEXT NOT NULL
);

CREATE TABLE fact_invoices (
    invoice_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES dim_billing_accounts(account_id),
    subscription_id TEXT NOT NULL REFERENCES fact_subscriptions(subscription_id),
    invoice_date TEXT NOT NULL,
    invoice_status TEXT NOT NULL,
    subtotal_usd REAL NOT NULL,
    credit_memo_usd REAL
);

CREATE TABLE fact_invoice_lines (
    line_id TEXT PRIMARY KEY,
    invoice_id TEXT NOT NULL REFERENCES fact_invoices(invoice_id),
    subscription_id TEXT NOT NULL REFERENCES fact_subscriptions(subscription_id),
    line_type TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price_usd REAL NOT NULL
);

CREATE TABLE raw_payment_events (
    event_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    payment_id TEXT NOT NULL,
    invoice_id TEXT NOT NULL REFERENCES fact_invoices(invoice_id),
    account_id TEXT NOT NULL REFERENCES dim_billing_accounts(account_id),
    payment_date TEXT NOT NULL,
    amount_usd REAL NOT NULL,
    payment_status TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);

CREATE INDEX idx_raw_payment_events_date ON raw_payment_events(payment_date);

CREATE TABLE fact_refunds (
    refund_id TEXT PRIMARY KEY,
    payment_id TEXT NOT NULL,
    invoice_id TEXT NOT NULL REFERENCES fact_invoices(invoice_id),
    refund_date TEXT NOT NULL,
    refund_amount_usd REAL NOT NULL,
    refund_status TEXT NOT NULL
);
"""

_COMPANY_PREFIXES = (
    "Apex", "Beacon", "Cobalt", "Drift", "Evergreen", "Forge", "Grove", "Helios",
    "Ion", "Juniper", "Kestrel", "Lumen", "Meridian", "Northstar", "Onyx", "Prism",
    "Quartz", "Redwood", "Solstice", "Stratos", "Summit", "Trellis", "Vanguard",
    "Vectra", "Veridian", "Wavelength", "Zenith", "Aurora", "Cinder", "Halcyon",
)
_COMPANY_SUFFIXES = (
    "Labs", "Systems", "Cloud", "Analytics", "Technologies", "Digital", "Software",
    "Networks", "Dynamics", "Solutions", "Group", "Works",
)
_SEGMENTS = ("enterprise", "mid_market", "smb", "startup")
_COUNTRIES = ("US", "UK", "DE", "CA", "SG", "AU")
_PLANS: tuple[tuple[str, str, str, float, int], ...] = (
    ("PLN-STARTER", "Starter Cloud", "monthly", 28.0, 7),
    ("PLN-GROWTH", "Growth Team", "monthly", 52.0, 14),
    ("PLN-SCALE", "Scale Pro", "monthly", 88.0, 14),
    ("PLN-ENT", "Enterprise Suite", "annual", 145.0, 30),
    ("PLN-COMPLY", "Compliance Shield", "annual", 175.0, 30),
    ("PLN-MESH", "Developer Mesh", "monthly", 64.0, 10),
)
_LINE_TYPES = ("base_seats", "addon_seats", "usage_overage", "support_tier")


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
    day = rng.randint(1, 28)
    return f"{ym}-{day:02d}"


def _skill_markdown() -> str:
    return """---
name: subscription-billing
description: "B2B SaaS subscription billing rules: account/subscription/invoice status filters, invoice-line grain, credit memo NULL handling, raw payment deduplication, historical seat pricing, net collected revenue, and collections reconciliation."
---

# Subscription Billing Domain Rules (`subscription-billing`)

Use these authoritative B2B SaaS finance and billing warehouse definitions whenever
building, auditing, or fixing subscription billing queries.

## 1. Account & Subscription Eligibility
- **Active accounts only**: Executive billing, MRR, net collected revenue, and collections
  reconciliation reports include only `dim_billing_accounts.account_status = 'active'`. Exclude
  `'suspended'` and `'closed'` accounts.
- **Active subscriptions only**: Seat MRR and plan-level valid billing reports include only
  `fact_subscriptions.sub_status = 'active'`. Exclude `'cancelled'`, `'trial'`, and `'paused'`.

## 2. Invoice Status & Header-vs-Line Grain
- **Valid billed invoices**: Include only `fact_invoices.invoice_status IN ('paid', 'open')`.
  Exclude `'void'` and `'draft'` invoices.
- **1:M fan-out rule**: `fact_invoices` is at invoice-header grain (`subtotal_usd`,
  `credit_memo_usd`), while `fact_invoice_lines` has multiple rows per invoice (`base_seats`,
  `addon_seats`, `usage_overage`, `support_tier`). Never sum `fact_invoices.subtotal_usd` or
  `fact_invoices.credit_memo_usd` directly after joining `fact_invoice_lines`. Pre-aggregate
  line counts or line metrics by `invoice_id` (or `account_id`) in a CTE/subquery first.

## 3. Credit Memo NULL Handling & Net Billed USD
- `fact_invoices.credit_memo_usd` is `NULL` whenever no credit memo applies to the invoice.
- **Net Billed USD** per valid invoice is strictly:
  `subtotal_usd - COALESCE(credit_memo_usd, 0.0)`
  Never compute `subtotal_usd - credit_memo_usd` without `COALESCE`, as SQLite drops NULL rows
  from `SUM(...)`.

## 4. Raw Payment Events Deduplication (`raw_payment_events`)
- `raw_payment_events` is an append-only webhook ingestion log that contains duplicate and
  superseding rows for the same `payment_id` (including status changes such as `'pending'` ->
  `'settled'` or `'settled'` -> `'chargeback'`).
- **Canonical dedup rule**: Deduplicate by `payment_id` **before** filtering `payment_status`
  or aggregating:
  ```sql
  ROW_NUMBER() OVER (PARTITION BY payment_id ORDER BY ingested_at DESC, event_seq DESC) = 1
  ```
- **Valid collected payments**: Keep only deduplicated rows with `payment_status = 'settled'`
  (exclude `'pending'`, `'failed'`, and `'chargeback'`).

## 5. Refunds, M:N Safety & Net Collected Revenue
- **Valid refunds**: Include only `fact_refunds.refund_status = 'completed'`. Exclude
  `'pending'` and `'rejected'` refunds.
- **M:N path safety**: One invoice can have multiple payments in `raw_payment_events` and
  multiple refunds in `fact_refunds`. Never join `fact_invoices`, `raw_payment_events`, and
  `fact_refunds` together in a single flat query before aggregating. Aggregate each fact in
  its own CTE first.
- **Net Collected Revenue USD** for reporting month `YYYY-MM` (active accounts only):
  1. Aggregate deduplicated `'settled'` payments with `payment_date >= start AND payment_date < next_start` by `account_id`.
  2. Aggregate `'completed'` refunds with `refund_date >= start AND refund_date < next_start` (linked to `fact_invoices.account_id`) by `account_id`.
  3. `net_collected_usd = ROUND(COALESCE(settled_payments_usd, 0.0) - COALESCE(completed_refunds_usd, 0.0), 2)`.
  Include active accounts with `settled_payments_usd > 0 OR completed_refunds_usd > 0`.

## 6. Historical Seat Pricing (Period Seat MRR)
- `dim_plans.current_seat_price` stores today's list price and changes after pricing updates.
- **Period Seat MRR** for reporting month `YYYY-MM` MUST join `dim_plan_price_history` on
  `plan_id` AND `effective_month = 'YYYY-MM'` and use `historical_seat_price` (NOT
  `dim_plans.current_seat_price`), filtered to `fact_subscriptions.sub_status = 'active'`,
  `dim_billing_accounts.account_status = 'active'`, and `fact_subscriptions.start_date < next_month_start`.
- Formula: `period_seat_mrr_usd = ROUND(SUM(seat_count * historical_seat_price), 2)`.

## 7. Account Collections Reconciliation (`uncollected_balance_usd`)
- For reporting month `YYYY-MM` and active accounts (`dim_billing_accounts.account_status = 'active'`)
  with positive `invoiced_net_usd`:
  - `invoiced_net_usd`: valid invoices (`invoice_status IN ('paid', 'open')`, `invoice_date` in month) summed as `subtotal_usd - COALESCE(credit_memo_usd, 0.0)`.
  - `net_collected_usd`: deduplicated `'settled'` payments (`payment_date` in month) minus `'completed'` refunds (`refund_date` in month), aggregated independently per `account_id`.
  - `uncollected_balance_usd = ROUND(invoiced_net_usd - net_collected_usd, 2)`.

## 8. Rounding & Ranking Tie-Break Convention
- Round all USD outputs to 2 decimal places (`ROUND(..., 2)`).
- Order ranking reports by primary USD metric `DESC`, tie-broken by entity ID `ASC`.
"""


class SubscriptionBillingDomain(BaseWarehouseDomain):
    """Held-out Final B domain for B2B SaaS subscription billing."""

    domain_id = "subscription_billing"
    vertical = "b2b_saas_billing"
    skill_name = "subscription-billing"
    skill_description = (
        "B2B SaaS subscription billing rules: account/subscription/invoice status filters, "
        "invoice-line grain, credit memo NULL handling, raw payment deduplication, historical "
        "seat pricing, net collected revenue, and collections reconciliation."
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

        rng = random.Random(seed * 10007 + 42421)
        if target_ym is None:
            ym, target_start, target_next = choose_month(rng)
        else:
            ym, target_start, target_next = _month_bounds(target_ym)

        prev2_ym = _shift_month(ym, -2)
        prev_ym = _shift_month(ym, -1)
        next_ym = _shift_month(ym, 1)
        all_months = (prev2_ym, prev_ym, ym, next_ym)

        conn.executescript(_DDL)

        # 1. Accounts (30 accounts: 24 active, 4 suspended, 2 closed; every segment has active + inactive)
        account_rows: list[tuple[str, str, str, str, str]] = []
        active_accounts: list[str] = []
        inactive_accounts: list[str] = []
        account_segment: dict[str, str] = {}
        account_status_map: dict[str, str] = {}

        prefixes = list(_COMPANY_PREFIXES)
        rng.shuffle(prefixes)
        for idx in range(1, 31):
            aid = f"ACC-{idx:04d}"
            seg = _SEGMENTS[(idx - 1) % len(_SEGMENTS)]
            country = _COUNTRIES[rng.randrange(len(_COUNTRIES))]
            # Ensure 24 active and 6 inactive distributed across all segments
            if idx <= 24:
                status = "active"
                active_accounts.append(aid)
            elif idx <= 28:
                status = "suspended"
                inactive_accounts.append(aid)
            else:
                status = "closed"
                inactive_accounts.append(aid)
            name = f"{prefixes[idx - 1]} {rng.choice(_COMPANY_SUFFIXES)}"
            account_rows.append((aid, name, seg, country, status))
            account_segment[aid] = seg
            account_status_map[aid] = status

        conn.executemany(
            "INSERT INTO dim_billing_accounts VALUES (?, ?, ?, ?, ?)",
            account_rows,
        )

        # 2. Plans & Plan Price History
        target_plan_idx = rng.randrange(len(_PLANS))
        plan_hist_price_ym: dict[str, float] = {}
        plan_ids: list[str] = []
        ph_counter = 1
        for p_idx, (pid, pname, cycle, base_price, grace) in enumerate(_PLANS):
            plan_ids.append(pid)
            # Historical seat price varies subtly across months; current_seat_price drifted higher!
            jitter = rng.uniform(0.92, 1.08)
            ym_hist_price = round(base_price * jitter, 2)
            plan_hist_price_ym[pid] = ym_hist_price

            if bug_class == "historical_vs_current" and p_idx == target_plan_idx:
                cur_price = round(ym_hist_price * rng.uniform(1.38, 1.55), 2)
            else:
                cur_price = round(ym_hist_price * rng.uniform(1.12, 1.24), 2)

            conn.execute(
                "INSERT INTO dim_plans VALUES (?, ?, ?, ?, ?)",
                (pid, pname, cycle, cur_price, grace),
            )

            for m_offset, m_ym in enumerate(all_months):
                if m_ym == ym:
                    m_price = ym_hist_price
                elif m_offset < 2:
                    m_price = round(ym_hist_price * rng.uniform(0.90, 0.98), 2)
                else:
                    m_price = cur_price
                conn.execute(
                    "INSERT INTO dim_plan_price_history VALUES (?, ?, ?, ?)",
                    (f"PH-{ph_counter:04d}", pid, m_ym, m_price),
                )
                ph_counter += 1

        # 3. Subscriptions (54 subscriptions: active, cancelled, trial, paused)
        subs: list[dict[str, Any]] = []
        sub_counter = 1
        # Every active account gets at least 1 active subscription starting before target_next
        for i, aid in enumerate(active_accounts):
            pid = plan_ids[i % len(plan_ids)]
            sid = f"SUB-{sub_counter:04d}"
            sub_counter += 1
            seats = rng.randint(8, 95)
            start_dt = _rand_date_in_month(rng, rng.choice((prev2_ym, prev_ym, ym)))
            subs.append({
                "subscription_id": sid,
                "account_id": aid,
                "plan_id": pid,
                "seat_count": seats,
                "start_date": start_dt,
                "sub_status": "active",
            })

        # Add extra subscriptions (mix of active, cancelled, trial, paused) on active & inactive accounts
        extra_statuses = ("active", "cancelled", "trial", "paused", "cancelled", "trial")
        for j in range(24):
            if j < 14:
                aid = active_accounts[j % len(active_accounts)]
                status = extra_statuses[j % len(extra_statuses)]
            else:
                aid = inactive_accounts[(j - 14) % len(inactive_accounts)]
                status = rng.choice(("active", "cancelled", "paused"))
            pid = plan_ids[(j + 2) % len(plan_ids)]
            sid = f"SUB-{sub_counter:04d}"
            sub_counter += 1
            seats = rng.randint(5, 80)
            # Include a couple future-month starts too
            start_m = next_ym if (j % 11 == 10) else rng.choice((prev2_ym, prev_ym, ym))
            start_dt = _rand_date_in_month(rng, start_m)
            subs.append({
                "subscription_id": sid,
                "account_id": aid,
                "plan_id": pid,
                "seat_count": seats,
                "start_date": start_dt,
                "sub_status": status,
            })

        conn.executemany(
            "INSERT INTO fact_subscriptions VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    s["subscription_id"],
                    s["account_id"],
                    s["plan_id"],
                    s["seat_count"],
                    s["start_date"],
                    s["sub_status"],
                )
                for s in subs
            ],
        )

        # 4. Invoices & Invoice Lines (1:M fan-out, nullable credit_memo_usd)
        invoices: list[dict[str, Any]] = []
        inv_counter = 1
        line_counter = 1
        invoice_line_counts: dict[str, int] = {}

        def _create_invoice(
            sub: dict[str, Any],
            inv_month: str,
            inv_status: str,
            force_null_credit: bool | None = None,
            min_lines: int = 2,
        ) -> dict[str, Any]:
            nonlocal inv_counter, line_counter
            inv_id = f"INV-{inv_counter:05d}"
            inv_counter += 1
            inv_date = _rand_date_in_month(rng, inv_month)

            n_lines = rng.randint(min_lines, 4)
            unit_base = plan_hist_price_ym[sub["plan_id"]]
            subtotal = 0.0
            line_rows: list[tuple[str, str, str, str, int, float]] = []
            for l_idx in range(n_lines):
                lid = f"LIN-{line_counter:06d}"
                line_counter += 1
                ltype = _LINE_TYPES[l_idx % len(_LINE_TYPES)]
                if l_idx == 0:
                    qty = sub["seat_count"]
                    uprice = unit_base
                else:
                    qty = rng.randint(1, 15)
                    uprice = round(rng.uniform(15.0, 120.0), 2)
                subtotal += qty * uprice
                line_rows.append((lid, inv_id, sub["subscription_id"], ltype, qty, uprice))
            subtotal = round(subtotal, 2)

            if force_null_credit is True:
                credit_memo: float | None = None
            elif force_null_credit is False:
                credit_memo = round(min(subtotal * rng.uniform(0.05, 0.22), 450.0), 2)
            else:
                if rng.random() < 0.60:
                    credit_memo = None
                else:
                    credit_memo = round(min(subtotal * rng.uniform(0.04, 0.20), 420.0), 2)

            conn.execute(
                "INSERT INTO fact_invoices VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    inv_id,
                    sub["account_id"],
                    sub["subscription_id"],
                    inv_date,
                    inv_status,
                    subtotal,
                    credit_memo,
                ),
            )
            conn.executemany(
                "INSERT INTO fact_invoice_lines VALUES (?, ?, ?, ?, ?, ?)",
                line_rows,
            )
            invoice_line_counts[inv_id] = n_lines
            rec = {
                "invoice_id": inv_id,
                "account_id": sub["account_id"],
                "subscription_id": sub["subscription_id"],
                "plan_id": sub["plan_id"],
                "sub_status": sub["sub_status"],
                "account_status": account_status_map[sub["account_id"]],
                "segment": account_segment[sub["account_id"]],
                "invoice_date": inv_date,
                "invoice_month": inv_month,
                "invoice_status": inv_status,
                "subtotal_usd": subtotal,
                "credit_memo_usd": credit_memo,
                "line_count": n_lines,
            }
            invoices.append(rec)
            return rec

        # Populate invoices across all 4 months; make target month rich and deterministic
        for idx, sub in enumerate(subs):
            # Surrounding months
            for m_ym in (prev2_ym, prev_ym, next_ym):
                if rng.random() < 0.72:
                    st = rng.choices(
                        ("paid", "open", "void", "draft"),
                        weights=(60, 22, 10, 8),
                    )[0]
                    _create_invoice(sub, m_ym, st, min_lines=1)

            # Target month: guarantee every active subscription has valid invoices + mix of null/non-null credit memos
            if sub["sub_status"] == "active" and account_status_map[sub["account_id"]] == "active":
                # First invoice: guaranteed paid or open, alternating null/non-null credit memo
                st1 = "paid" if (idx % 3 != 0) else "open"
                _create_invoice(sub, ym, st1, force_null_credit=(idx % 2 == 0), min_lines=2)
                # Second invoice for ~65% of active subs (opposite nullability)
                if idx % 3 != 2:
                    st2 = "open" if st1 == "paid" else "paid"
                    _create_invoice(sub, ym, st2, force_null_credit=(idx % 2 != 0), min_lines=2)
                # Inject void/draft leak invoices on every 3rd active sub
                if idx % 3 == 0:
                    leak_st = "void" if (idx % 6 == 0) else "draft"
                    _create_invoice(sub, ym, leak_st, force_null_credit=False, min_lines=2)
            else:
                # Non-active subscription or non-active account in target month
                st_non = rng.choice(("paid", "open", "void", "draft"))
                _create_invoice(sub, ym, st_non, min_lines=2)

        # 5. Raw Payment Events (append-only, duplicates, status superseding, M:N with invoices/refunds)
        pay_counter = 1
        settled_payments_ym: list[dict[str, Any]] = []
        all_settled_payments: list[dict[str, Any]] = []

        def _ingest_payment_event(
            payment_id: str,
            inv: dict[str, Any],
            pay_date: str,
            amount: float,
            status: str,
            ingested_at: str,
        ) -> None:
            conn.execute(
                "INSERT INTO raw_payment_events "
                "(payment_id, invoice_id, account_id, payment_date, amount_usd, payment_status, ingested_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (payment_id, inv["invoice_id"], inv["account_id"], pay_date, amount, status, ingested_at),
            )

        for idx, inv in enumerate(invoices):
            inv_net = round(inv["subtotal_usd"] - (inv["credit_memo_usd"] or 0.0), 2)
            # 'void' and 'draft' invoices rarely have failed attempts; 'paid' have 1-2 payments; 'open' may have partial/failed
            if inv["invoice_status"] in ("void", "draft"):
                if rng.random() < 0.25:
                    pid = f"PAY-{pay_counter:05d}"
                    pay_counter += 1
                    pdate = _rand_date_in_month(rng, inv["invoice_month"])
                    _ingest_payment_event(pid, inv, pdate, inv_net, "failed", f"{pdate}T09:00:00Z")
                continue

            if inv["invoice_status"] == "open":
                # Roughly half of open invoices have a partial payment or pending/failed attempt
                if idx % 2 == 0:
                    pid = f"PAY-{pay_counter:05d}"
                    pay_counter += 1
                    pdate = _rand_date_in_month(rng, inv["invoice_month"])
                    partial = round(inv_net * rng.uniform(0.25, 0.55), 2)
                    final_st = "settled" if (idx % 4 == 0) else rng.choice(("pending", "failed"))
                    _ingest_payment_event(pid, inv, pdate, partial, "pending", f"{pdate}T08:15:00Z")
                    if final_st != "pending":
                        _ingest_payment_event(pid, inv, pdate, partial, final_st, f"{pdate}T12:30:00Z")
                    if final_st == "settled":
                        prec = {
                            "payment_id": pid,
                            "invoice_id": inv["invoice_id"],
                            "account_id": inv["account_id"],
                            "account_status": inv["account_status"],
                            "payment_date": pdate,
                            "payment_month": inv["invoice_month"],
                            "amount_usd": partial,
                        }
                        all_settled_payments.append(prec)
                        if inv["invoice_month"] == ym:
                            settled_payments_ym.append(prec)
                continue

            # 'paid' invoice: split into 1 or 2 payments (M:N foundation!)
            n_pays = 2 if (inv["invoice_month"] == ym and idx % 3 == 0) else 1
            split_ratio = rng.uniform(0.42, 0.58) if n_pays == 2 else 1.0
            for p_part in range(n_pays):
                pid = f"PAY-{pay_counter:05d}"
                pay_counter += 1
                pdate = _rand_date_in_month(rng, inv["invoice_month"])
                if n_pays == 2:
                    amt = round(inv_net * split_ratio, 2) if p_part == 0 else round(inv_net * (1.0 - split_ratio), 2)
                else:
                    amt = inv_net

                # Inject realistic duplicate / superseding ingestion patterns in target month & overall
                pattern = (pay_counter + idx) % 7
                if pattern == 0:
                    # Settled then superseded by chargeback! (Tests dedup-BEFORE-filter!)
                    _ingest_payment_event(pid, inv, pdate, amt, "settled", f"{pdate}T10:00:00Z")
                    _ingest_payment_event(pid, inv, pdate, amt, "chargeback", f"{pdate}T16:45:00Z")
                elif pattern in (1, 2):
                    # Duplicate webhook delivery of settled payment (latest ingested_at wins)
                    _ingest_payment_event(pid, inv, pdate, amt, "pending", f"{pdate}T08:00:00Z")
                    _ingest_payment_event(pid, inv, pdate, amt, "settled", f"{pdate}T10:00:00Z")
                    _ingest_payment_event(pid, inv, pdate, amt, "settled", f"{pdate}T11:30:00Z")
                    prec = {
                        "payment_id": pid,
                        "invoice_id": inv["invoice_id"],
                        "account_id": inv["account_id"],
                        "account_status": inv["account_status"],
                        "payment_date": pdate,
                        "payment_month": inv["invoice_month"],
                        "amount_usd": amt,
                    }
                    all_settled_payments.append(prec)
                    if inv["invoice_month"] == ym:
                        settled_payments_ym.append(prec)
                elif pattern == 3:
                    # Tie on ingested_at broken by max(event_seq) with corrected amount!
                    stale_amt = round(amt * 0.85, 2)
                    ts = f"{pdate}T14:00:00Z"
                    _ingest_payment_event(pid, inv, pdate, stale_amt, "settled", ts)
                    _ingest_payment_event(pid, inv, pdate, amt, "settled", ts)
                    prec = {
                        "payment_id": pid,
                        "invoice_id": inv["invoice_id"],
                        "account_id": inv["account_id"],
                        "account_status": inv["account_status"],
                        "payment_date": pdate,
                        "payment_month": inv["invoice_month"],
                        "amount_usd": amt,
                    }
                    all_settled_payments.append(prec)
                    if inv["invoice_month"] == ym:
                        settled_payments_ym.append(prec)
                else:
                    # Clean single settled event
                    _ingest_payment_event(pid, inv, pdate, amt, "settled", f"{pdate}T10:15:00Z")
                    prec = {
                        "payment_id": pid,
                        "invoice_id": inv["invoice_id"],
                        "account_id": inv["account_id"],
                        "account_status": inv["account_status"],
                        "payment_date": pdate,
                        "payment_month": inv["invoice_month"],
                        "amount_usd": amt,
                    }
                    all_settled_payments.append(prec)
                    if inv["invoice_month"] == ym:
                        settled_payments_ym.append(prec)

        # 6. Refunds (completed, pending, rejected; some payments get 2 refunds for true M:N!)
        ref_counter = 1
        for idx, prec in enumerate(all_settled_payments):
            is_target = prec["payment_month"] == ym
            if (is_target and idx % 2 == 0) or (not is_target and rng.random() < 0.25):
                # 1 or 2 refunds per selected payment
                n_refs = 2 if (is_target and idx % 6 == 0) else 1
                for r_part in range(n_refs):
                    rid = f"REF-{ref_counter:05d}"
                    ref_counter += 1
                    rdate = _rand_date_in_month(rng, prec["payment_month"])
                    if r_part == 0:
                        rstatus = ("completed", "completed", "pending", "rejected")[(idx + ref_counter) % 4]
                    else:
                        rstatus = "completed"
                    ramt = round(prec["amount_usd"] * rng.uniform(0.08, 0.25), 2)
                    conn.execute(
                        "INSERT INTO fact_refunds VALUES (?, ?, ?, ?, ?, ?)",
                        (rid, prec["payment_id"], prec["invoice_id"], rdate, ramt, rstatus),
                    )

        conn.commit()

        # Select deterministic lookup / group-by metadata targets
        target_ym_invoices = [
            inv for inv in invoices if inv["invoice_month"] == ym and inv["account_status"] == "active"
        ]
        lookup_inv = target_ym_invoices[rng.randrange(len(target_ym_invoices))]
        target_segment = _SEGMENTS[rng.randrange(len(_SEGMENTS))]
        target_plan_id = plan_ids[target_plan_idx]

        return {
            "target_ym": ym,
            "target_start": target_start,
            "target_next": target_next,
            "lookup_invoice_id": lookup_inv["invoice_id"],
            "lookup_account_id": lookup_inv["account_id"],
            "lookup_invoice_status": lookup_inv["invoice_status"],
            "lookup_line_count": lookup_inv["line_count"],
            "target_segment": target_segment,
            "target_plan_id": target_plan_id,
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
            report_name = f"Monthly Account Net Billed & Line Volume Report ({ym})"
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    a.account_id,\n"
                    f"    a.account_name,\n"
                    f"    COUNT(l.line_id) AS line_count,\n"
                    f"    ROUND(SUM(i.subtotal_usd - COALESCE(i.credit_memo_usd, 0.0)), 2) AS net_billed_usd\n"
                    f"FROM fact_invoices i\n"
                    f"JOIN dim_billing_accounts a ON a.account_id = i.account_id\n"
                    f"JOIN fact_invoice_lines l ON l.invoice_id = i.invoice_id\n"
                    f"WHERE a.account_status = 'active'\n"
                    f"  AND i.invoice_status IN ('paid', 'open')\n"
                    f"  AND i.invoice_date >= '{start}'\n"
                    f"  AND i.invoice_date < '{nxt}'\n"
                    f"GROUP BY a.account_id, a.account_name\n"
                    f"ORDER BY net_billed_usd DESC, a.account_id ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"WITH active_inv AS (\n"
                    f"    SELECT i.invoice_id, i.account_id, i.subtotal_usd, i.credit_memo_usd\n"
                    f"    FROM fact_invoices i\n"
                    f"    WHERE i.invoice_status IN ('paid', 'open')\n"
                    f"      AND i.invoice_date >= '{start}'\n"
                    f"      AND i.invoice_date < '{nxt}'\n"
                    f")\n"
                    f"SELECT\n"
                    f"    a.account_id,\n"
                    f"    a.account_name,\n"
                    f"    COUNT(il.line_id) AS line_count,\n"
                    f"    ROUND(SUM(ai.subtotal_usd - COALESCE(ai.credit_memo_usd, 0.0)), 2) AS net_billed_usd\n"
                    f"FROM active_inv ai\n"
                    f"INNER JOIN dim_billing_accounts a ON a.account_id = ai.account_id\n"
                    f"INNER JOIN fact_invoice_lines il ON il.invoice_id = ai.invoice_id\n"
                    f"WHERE a.account_status = 'active'\n"
                    f"GROUP BY a.account_id, a.account_name\n"
                    f"ORDER BY net_billed_usd DESC, a.account_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"SELECT\n"
                    f"    acct.account_id,\n"
                    f"    acct.account_name,\n"
                    f"    COUNT(fl.line_id) AS line_count,\n"
                    f"    ROUND(SUM(inv.subtotal_usd - COALESCE(inv.credit_memo_usd, 0.0)), 2) AS net_billed_usd\n"
                    f"FROM dim_billing_accounts acct\n"
                    f"JOIN fact_invoices inv ON inv.account_id = acct.account_id\n"
                    f"LEFT JOIN fact_invoice_lines fl ON fl.invoice_id = inv.invoice_id\n"
                    f"WHERE acct.account_status = 'active'\n"
                    f"  AND inv.invoice_status IN ('paid', 'open')\n"
                    f"  AND inv.invoice_date >= '{start}'\n"
                    f"  AND inv.invoice_date < '{nxt}'\n"
                    f"GROUP BY acct.account_id, acct.account_name\n"
                    f"ORDER BY net_billed_usd DESC, acct.account_id ASC;\n"
                )

            fixed_sql = (
                f"WITH line_counts AS (\n"
                f"    SELECT invoice_id, COUNT(*) AS inv_line_count\n"
                f"    FROM fact_invoice_lines\n"
                f"    GROUP BY invoice_id\n"
                f")\n"
                f"SELECT\n"
                f"    a.account_id,\n"
                f"    a.account_name,\n"
                f"    SUM(COALESCE(lc.inv_line_count, 0)) AS line_count,\n"
                f"    ROUND(SUM(i.subtotal_usd - COALESCE(i.credit_memo_usd, 0.0)), 2) AS net_billed_usd\n"
                f"FROM fact_invoices i\n"
                f"JOIN dim_billing_accounts a ON a.account_id = i.account_id\n"
                f"LEFT JOIN line_counts lc ON lc.invoice_id = i.invoice_id\n"
                f"WHERE a.account_status = 'active'\n"
                f"  AND i.invoice_status IN ('paid', 'open')\n"
                f"  AND i.invoice_date >= '{start}'\n"
                f"  AND i.invoice_date < '{nxt}'\n"
                f"GROUP BY a.account_id, a.account_name\n"
                f"ORDER BY net_billed_usd DESC, a.account_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][3])
            evidence_sql = (
                f"SELECT i.account_id, "
                f"ROUND(SUM(i.subtotal_usd - COALESCE(i.credit_memo_usd, 0.0)), 2) AS net_billed_usd "
                f"FROM fact_invoices i JOIN dim_billing_accounts a ON a.account_id = i.account_id "
                f"WHERE i.account_id = '{top_entity}' AND a.account_status = 'active' "
                f"AND i.invoice_status IN ('paid', 'open') "
                f"AND i.invoice_date >= '{start}' AND i.invoice_date < '{nxt}' "
                f"GROUP BY i.account_id"
            )
            title = f"Inflated Account Net Billed Totals in {report_name}"
            body = self._render_complaint(
                bug_class=bug_class,
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="net_billed_usd DESC, account_id ASC",
                detailed_text=(
                    f"Billing Finance noticed that `queries/failing_query.sql` reports `net_billed_usd` "
                    f"for `{ym}` at 2x–4x the true invoice totals. The query joins `fact_invoices` "
                    f"(`subtotal_usd`, `credit_memo_usd`, `invoice_status`, `invoice_date`) directly to "
                    f"`fact_invoice_lines` (`line_id`, `invoice_id`) and `dim_billing_accounts` (`account_id`, "
                    f"`account_name`, `account_status`), multiplying invoice-level amounts by the number "
                    f"of line items.\n\n"
                    f"Report the top account (`affected_entity_id` = `account_id`) and its true "
                    f"`net_billed_usd` (`key_metric_value`) for `{ym}` under subscription billing rules."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) is severely overstating billed "
                    f"dollars per customer account for `{ym}`—accounts with add-ons or usage lines look "
                    f"two to four times larger than our general ledger.\n\n"
                    f"Diagnose the root cause, fix the query per company billing rules, and report the "
                    f"top account's `account_id` (`affected_entity_id`) and true `net_billed_usd` "
                    f"(`key_metric_value`)."
                ),
                symptom_text=(
                    f"Our Finance Controller flagged that the `{ym}` customer billing summary shows "
                    f"impossibly high billed revenue—especially for customers whose monthly statements "
                    f"include add-on seats, overages, or support tiers. Something is multiplying invoice "
                    f"totals whenever an invoice has multiple detail items.\n\n"
                    f"Identify the root cause, follow official billing definitions, and report the "
                    f"highest-billed active customer (`affected_entity_id` = `account_id`) and its true "
                    f"`net_billed_usd` (`key_metric_value`) for `{ym}`."
                ),
            )

        elif bug_class == "status_leak":
            report_name = f"Monthly Valid Billed Revenue by Plan ({ym})"
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    p.plan_id,\n"
                    f"    p.plan_name,\n"
                    f"    COUNT(i.invoice_id) AS valid_invoice_count,\n"
                    f"    ROUND(SUM(i.subtotal_usd - COALESCE(i.credit_memo_usd, 0.0)), 2) AS net_billed_usd\n"
                    f"FROM fact_invoices i\n"
                    f"JOIN fact_subscriptions s ON s.subscription_id = i.subscription_id\n"
                    f"JOIN dim_plans p ON p.plan_id = s.plan_id\n"
                    f"JOIN dim_billing_accounts a ON a.account_id = i.account_id\n"
                    f"WHERE i.invoice_date >= '{start}'\n"
                    f"  AND i.invoice_date < '{nxt}'\n"
                    f"GROUP BY p.plan_id, p.plan_name\n"
                    f"ORDER BY net_billed_usd DESC, p.plan_id ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"SELECT\n"
                    f"    p.plan_id,\n"
                    f"    p.plan_name,\n"
                    f"    COUNT(i.invoice_id) AS valid_invoice_count,\n"
                    f"    ROUND(SUM(i.subtotal_usd - COALESCE(i.credit_memo_usd, 0.0)), 2) AS net_billed_usd\n"
                    f"FROM fact_invoices i\n"
                    f"INNER JOIN fact_subscriptions s ON s.subscription_id = i.subscription_id\n"
                    f"INNER JOIN dim_plans p ON p.plan_id = s.plan_id\n"
                    f"INNER JOIN dim_billing_accounts a ON a.account_id = i.account_id\n"
                    f"WHERE i.invoice_date >= '{start}'\n"
                    f"  AND i.invoice_date < '{nxt}'\n"
                    f"  AND i.invoice_status != 'draft'\n"
                    f"GROUP BY p.plan_id, p.plan_name\n"
                    f"ORDER BY net_billed_usd DESC, p.plan_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"WITH month_inv AS (\n"
                    f"    SELECT invoice_id, account_id, subscription_id, subtotal_usd, credit_memo_usd\n"
                    f"    FROM fact_invoices\n"
                    f"    WHERE invoice_date >= '{start}'\n"
                    f"      AND invoice_date < '{nxt}'\n"
                    f")\n"
                    f"SELECT\n"
                    f"    p.plan_id,\n"
                    f"    p.plan_name,\n"
                    f"    COUNT(m.invoice_id) AS valid_invoice_count,\n"
                    f"    ROUND(SUM(m.subtotal_usd - COALESCE(m.credit_memo_usd, 0.0)), 2) AS net_billed_usd\n"
                    f"FROM month_inv m\n"
                    f"JOIN fact_subscriptions s ON s.subscription_id = m.subscription_id\n"
                    f"JOIN dim_plans p ON p.plan_id = s.plan_id\n"
                    f"JOIN dim_billing_accounts a ON a.account_id = m.account_id\n"
                    f"WHERE a.account_status = 'active'\n"
                    f"GROUP BY p.plan_id, p.plan_name\n"
                    f"ORDER BY net_billed_usd DESC, p.plan_id ASC;\n"
                )

            fixed_sql = (
                f"SELECT\n"
                f"    p.plan_id,\n"
                f"    p.plan_name,\n"
                f"    COUNT(i.invoice_id) AS valid_invoice_count,\n"
                f"    ROUND(SUM(i.subtotal_usd - COALESCE(i.credit_memo_usd, 0.0)), 2) AS net_billed_usd\n"
                f"FROM fact_invoices i\n"
                f"JOIN fact_subscriptions s ON s.subscription_id = i.subscription_id\n"
                f"JOIN dim_plans p ON p.plan_id = s.plan_id\n"
                f"JOIN dim_billing_accounts a ON a.account_id = i.account_id\n"
                f"WHERE a.account_status = 'active'\n"
                f"  AND s.sub_status = 'active'\n"
                f"  AND i.invoice_status IN ('paid', 'open')\n"
                f"  AND i.invoice_date >= '{start}'\n"
                f"  AND i.invoice_date < '{nxt}'\n"
                f"GROUP BY p.plan_id, p.plan_name\n"
                f"ORDER BY net_billed_usd DESC, p.plan_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][3])
            evidence_sql = (
                f"SELECT p.plan_id, "
                f"ROUND(SUM(i.subtotal_usd - COALESCE(i.credit_memo_usd, 0.0)), 2) AS net_billed_usd "
                f"FROM fact_invoices i "
                f"JOIN fact_subscriptions s ON s.subscription_id = i.subscription_id "
                f"JOIN dim_plans p ON p.plan_id = s.plan_id "
                f"JOIN dim_billing_accounts a ON a.account_id = i.account_id "
                f"WHERE p.plan_id = '{top_entity}' AND a.account_status = 'active' "
                f"AND s.sub_status = 'active' AND i.invoice_status IN ('paid', 'open') "
                f"AND i.invoice_date >= '{start}' AND i.invoice_date < '{nxt}' "
                f"GROUP BY p.plan_id"
            )
            title = f"Non-Billable Records Leaking into {report_name}"
            body = self._render_complaint(
                bug_class=bug_class,
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="net_billed_usd DESC, plan_id ASC",
                detailed_text=(
                    f"RevOps noticed that `queries/failing_query.sql` for `{ym}` includes invalid "
                    f"records across `fact_invoices` (`invoice_status`), `fact_subscriptions` "
                    f"(`sub_status`), and `dim_billing_accounts` (`account_status`) when rolling up billed "
                    f"revenue to `dim_plans` (`plan_id`, `plan_name`).\n\n"
                    f"Apply the official eligibility rules for `{ym}` and report the top plan's "
                    f"`plan_id` (`affected_entity_id`) and true `net_billed_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) overcounts both invoice counts "
                    f"and billed revenue for `{ym}` compared to recognized billing totals—cancelled, "
                    f"voided, or non-active records appear to be slipping through.\n\n"
                    f"Diagnose the leakage, fix the query according to company billing policy, and "
                    f"report the top plan's `plan_id` (`affected_entity_id`) and true `net_billed_usd` "
                    f"(`key_metric_value`)."
                ),
                symptom_text=(
                    f"Our Revenue Operations lead flagged that `{ym}` plan-level billing numbers are "
                    f"too high because non-billable records—such as drafts, voids, trials, or closed "
                    f"customers—are sneaking into the totals.\n\n"
                    f"Determine the exact eligibility rules, produce the corrected `{ym}` plan billing "
                    f"summary, and report the top-earning plan (`affected_entity_id` = `plan_id`) and "
                    f"its true `net_billed_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "null_propagation":
            report_name = f"Monthly Segment Net Billed Summary ({ym})"
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    a.segment,\n"
                    f"    COUNT(i.invoice_id) AS invoice_count,\n"
                    f"    ROUND(SUM(i.subtotal_usd - i.credit_memo_usd), 2) AS net_billed_usd\n"
                    f"FROM fact_invoices i\n"
                    f"JOIN dim_billing_accounts a ON a.account_id = i.account_id\n"
                    f"WHERE a.account_status = 'active'\n"
                    f"  AND i.invoice_status IN ('paid', 'open')\n"
                    f"  AND i.invoice_date >= '{start}'\n"
                    f"  AND i.invoice_date < '{nxt}'\n"
                    f"GROUP BY a.segment\n"
                    f"ORDER BY net_billed_usd DESC, a.segment ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"WITH inv_net AS (\n"
                    f"    SELECT\n"
                    f"        i.invoice_id,\n"
                    f"        i.account_id,\n"
                    f"        i.subtotal_usd - i.credit_memo_usd AS net_usd\n"
                    f"    FROM fact_invoices i\n"
                    f"    WHERE i.invoice_status IN ('paid', 'open')\n"
                    f"      AND i.invoice_date >= '{start}'\n"
                    f"      AND i.invoice_date < '{nxt}'\n"
                    f")\n"
                    f"SELECT\n"
                    f"    a.segment,\n"
                    f"    COUNT(n.invoice_id) AS invoice_count,\n"
                    f"    ROUND(SUM(n.net_usd), 2) AS net_billed_usd\n"
                    f"FROM inv_net n\n"
                    f"JOIN dim_billing_accounts a ON a.account_id = n.account_id\n"
                    f"WHERE a.account_status = 'active'\n"
                    f"GROUP BY a.segment\n"
                    f"ORDER BY net_billed_usd DESC, a.segment ASC;\n"
                )
            else:
                broken_sql = (
                    f"SELECT\n"
                    f"    a.segment,\n"
                    f"    COUNT(*) AS invoice_count,\n"
                    f"    ROUND(SUM(i.subtotal_usd - i.credit_memo_usd), 2) AS net_billed_usd\n"
                    f"FROM dim_billing_accounts a\n"
                    f"INNER JOIN fact_invoices i ON i.account_id = a.account_id\n"
                    f"WHERE a.account_status = 'active'\n"
                    f"  AND i.invoice_status IN ('paid', 'open')\n"
                    f"  AND i.invoice_date >= '{start}'\n"
                    f"  AND i.invoice_date < '{nxt}'\n"
                    f"GROUP BY a.segment\n"
                    f"ORDER BY net_billed_usd DESC, a.segment ASC;\n"
                )

            fixed_sql = (
                f"SELECT\n"
                f"    a.segment,\n"
                f"    COUNT(i.invoice_id) AS invoice_count,\n"
                f"    ROUND(SUM(i.subtotal_usd - COALESCE(i.credit_memo_usd, 0.0)), 2) AS net_billed_usd\n"
                f"FROM fact_invoices i\n"
                f"JOIN dim_billing_accounts a ON a.account_id = i.account_id\n"
                f"WHERE a.account_status = 'active'\n"
                f"  AND i.invoice_status IN ('paid', 'open')\n"
                f"  AND i.invoice_date >= '{start}'\n"
                f"  AND i.invoice_date < '{nxt}'\n"
                f"GROUP BY a.segment\n"
                f"ORDER BY net_billed_usd DESC, a.segment ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][2])
            evidence_sql = (
                f"SELECT a.segment, "
                f"ROUND(SUM(i.subtotal_usd - COALESCE(i.credit_memo_usd, 0.0)), 2) AS net_billed_usd "
                f"FROM fact_invoices i JOIN dim_billing_accounts a ON a.account_id = i.account_id "
                f"WHERE a.segment = '{top_entity}' AND a.account_status = 'active' "
                f"AND i.invoice_status IN ('paid', 'open') "
                f"AND i.invoice_date >= '{start}' AND i.invoice_date < '{nxt}' "
                f"GROUP BY a.segment"
            )
            title = f"Severely Understated Segment Revenue in {report_name}"
            body = self._render_complaint(
                bug_class=bug_class,
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="net_billed_usd DESC, segment ASC",
                detailed_text=(
                    f"FP&A noticed that `queries/failing_query.sql` understates `net_billed_usd` "
                    f"by more than half across every segment in `{ym}`. It subtracts "
                    f"`fact_invoices.credit_memo_usd` directly from `fact_invoices.subtotal_usd` "
                    f"when grouping by `dim_billing_accounts.segment`, dropping invoices with missing credit memos.\n\n"
                    f"Fix the net billed calculation for `{ym}` and report the highest-revenue "
                    f"`segment` (`affected_entity_id`) and its true `net_billed_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) shows normal invoice counts "
                    f"for `{ym}`, yet `net_billed_usd` is missing more than half of our billed dollars "
                    f"across every customer segment.\n\n"
                    f"Diagnose why valid invoices are disappearing from the sum, fix the query per "
                    f"billing rules, and report the top `segment` (`affected_entity_id`) and its true "
                    f"`net_billed_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Our FP&A analyst escalated that the `{ym}` customer-segment billing breakdown "
                    f"shows far less net revenue than expected—invoices without a credit adjustment "
                    f"seem to vanish completely from the dollar totals even though they appear in counts.\n\n"
                    f"Investigate the billing warehouse, apply official net-billed rules for `{ym}`, "
                    f"and report the top customer `segment` (`affected_entity_id`) and its true "
                    f"`net_billed_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "duplicate_ingestion":
            report_name = f"Monthly Settled Payment Collections by Account ({ym})"
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    a.account_id,\n"
                    f"    a.account_name,\n"
                    f"    COUNT(p.payment_id) AS settled_payment_count,\n"
                    f"    ROUND(SUM(p.amount_usd), 2) AS settled_payments_usd\n"
                    f"FROM raw_payment_events p\n"
                    f"JOIN dim_billing_accounts a ON a.account_id = p.account_id\n"
                    f"WHERE a.account_status = 'active'\n"
                    f"  AND p.payment_status = 'settled'\n"
                    f"  AND p.payment_date >= '{start}'\n"
                    f"  AND p.payment_date < '{nxt}'\n"
                    f"GROUP BY a.account_id, a.account_name\n"
                    f"ORDER BY settled_payments_usd DESC, a.account_id ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"WITH month_payments AS (\n"
                    f"    SELECT payment_id, account_id, amount_usd\n"
                    f"    FROM raw_payment_events\n"
                    f"    WHERE payment_status = 'settled'\n"
                    f"      AND payment_date >= '{start}'\n"
                    f"      AND payment_date < '{nxt}'\n"
                    f")\n"
                    f"SELECT\n"
                    f"    a.account_id,\n"
                    f"    a.account_name,\n"
                    f"    COUNT(mp.payment_id) AS settled_payment_count,\n"
                    f"    ROUND(SUM(mp.amount_usd), 2) AS settled_payments_usd\n"
                    f"FROM month_payments mp\n"
                    f"INNER JOIN dim_billing_accounts a ON a.account_id = mp.account_id\n"
                    f"WHERE a.account_status = 'active'\n"
                    f"GROUP BY a.account_id, a.account_name\n"
                    f"ORDER BY settled_payments_usd DESC, a.account_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"SELECT\n"
                    f"    a.account_id,\n"
                    f"    a.account_name,\n"
                    f"    COUNT(DISTINCT p.payment_id) AS settled_payment_count,\n"
                    f"    ROUND(SUM(p.amount_usd), 2) AS settled_payments_usd\n"
                    f"FROM raw_payment_events p\n"
                    f"JOIN dim_billing_accounts a ON a.account_id = p.account_id\n"
                    f"WHERE a.account_status = 'active'\n"
                    f"  AND p.payment_status = 'settled'\n"
                    f"  AND p.payment_date >= '{start}'\n"
                    f"  AND p.payment_date < '{nxt}'\n"
                    f"GROUP BY a.account_id, a.account_name\n"
                    f"ORDER BY settled_payments_usd DESC, a.account_id ASC;\n"
                )

            fixed_sql = (
                f"WITH dedup_payments AS (\n"
                f"    SELECT\n"
                f"        payment_id,\n"
                f"        account_id,\n"
                f"        payment_date,\n"
                f"        amount_usd,\n"
                f"        payment_status,\n"
                f"        ROW_NUMBER() OVER (\n"
                f"            PARTITION BY payment_id\n"
                f"            ORDER BY ingested_at DESC, event_seq DESC\n"
                f"        ) AS rn\n"
                f"    FROM raw_payment_events\n"
                f")\n"
                f"SELECT\n"
                f"    a.account_id,\n"
                f"    a.account_name,\n"
                f"    COUNT(p.payment_id) AS settled_payment_count,\n"
                f"    ROUND(SUM(p.amount_usd), 2) AS settled_payments_usd\n"
                f"FROM dedup_payments p\n"
                f"JOIN dim_billing_accounts a ON a.account_id = p.account_id\n"
                f"WHERE p.rn = 1\n"
                f"  AND a.account_status = 'active'\n"
                f"  AND p.payment_status = 'settled'\n"
                f"  AND p.payment_date >= '{start}'\n"
                f"  AND p.payment_date < '{nxt}'\n"
                f"GROUP BY a.account_id, a.account_name\n"
                f"ORDER BY settled_payments_usd DESC, a.account_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][3])
            evidence_sql = (
                f"WITH dedup AS ("
                f"SELECT payment_id, account_id, payment_date, amount_usd, payment_status, "
                f"ROW_NUMBER() OVER (PARTITION BY payment_id ORDER BY ingested_at DESC, event_seq DESC) AS rn "
                f"FROM raw_payment_events) "
                f"SELECT account_id, ROUND(SUM(amount_usd), 2) AS settled_payments_usd "
                f"FROM dedup WHERE rn = 1 AND account_id = '{top_entity}' "
                f"AND payment_status = 'settled' AND payment_date >= '{start}' AND payment_date < '{nxt}' "
                f"GROUP BY account_id"
            )
            title = f"Duplicate Webhook Inflation in {report_name}"
            body = self._render_complaint(
                bug_class=bug_class,
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="settled_payments_usd DESC, account_id ASC",
                detailed_text=(
                    f"Treasury reports that `queries/failing_query.sql` overstates `{ym}` collected "
                    f"cash from `raw_payment_events` (`event_seq`, `payment_id`, `account_id`, "
                    f"`payment_date`, `amount_usd`, `payment_status`, `ingested_at`) joined to "
                    f"`dim_billing_accounts` (`account_id`, `account_name`, `account_status`). Retried payment "
                    f"webhooks and superseded status events are being summed multiple times.\n\n"
                    f"Apply the canonical payment deduplication rules for `{ym}` and report the top "
                    f"account's `account_id` (`affected_entity_id`) and true `settled_payments_usd` "
                    f"(`key_metric_value`)."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) exceeds our bank settlement "
                    f"statement for `{ym}` because retried payment notifications and reversed charges "
                    f"are inflating account totals.\n\n"
                    f"Diagnose the ingestion duplication, fix the query per official deduplication "
                    f"rules, and report the top account's `account_id` (`affected_entity_id`) and "
                    f"true `settled_payments_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Treasury escalated that our `{ym}` cash-collections breakdown by customer is "
                    f"noticeably higher than what actually hit our merchant settlement account—several "
                    f"payments look counted more than once or still appear after being charged back.\n\n"
                    f"Investigate the payment feed, compute exact `{ym}` settled collections for active "
                    f"accounts per company rules, and report the top customer (`affected_entity_id` = "
                    f"`account_id`) and its true `settled_payments_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "historical_vs_current":
            report_name = f"Historical Period Seat MRR by Plan ({ym})"
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    p.plan_id,\n"
                    f"    p.plan_name,\n"
                    f"    SUM(s.seat_count) AS active_seats,\n"
                    f"    ROUND(SUM(s.seat_count * p.current_seat_price), 2) AS period_seat_mrr_usd\n"
                    f"FROM fact_subscriptions s\n"
                    f"JOIN dim_plans p ON p.plan_id = s.plan_id\n"
                    f"JOIN dim_billing_accounts a ON a.account_id = s.account_id\n"
                    f"WHERE a.account_status = 'active'\n"
                    f"  AND s.sub_status = 'active'\n"
                    f"  AND s.start_date < '{nxt}'\n"
                    f"GROUP BY p.plan_id, p.plan_name\n"
                    f"ORDER BY period_seat_mrr_usd DESC, p.plan_id ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"WITH active_subs AS (\n"
                    f"    SELECT s.plan_id, s.seat_count\n"
                    f"    FROM fact_subscriptions s\n"
                    f"    JOIN dim_billing_accounts a ON a.account_id = s.account_id\n"
                    f"    WHERE a.account_status = 'active'\n"
                    f"      AND s.sub_status = 'active'\n"
                    f"      AND s.start_date < '{nxt}'\n"
                    f")\n"
                    f"SELECT\n"
                    f"    p.plan_id,\n"
                    f"    p.plan_name,\n"
                    f"    SUM(ac.seat_count) AS active_seats,\n"
                    f"    ROUND(SUM(ac.seat_count * p.current_seat_price), 2) AS period_seat_mrr_usd\n"
                    f"FROM active_subs ac\n"
                    f"JOIN dim_plans p ON p.plan_id = ac.plan_id\n"
                    f"GROUP BY p.plan_id, p.plan_name\n"
                    f"ORDER BY period_seat_mrr_usd DESC, p.plan_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"SELECT\n"
                    f"    p.plan_id,\n"
                    f"    p.plan_name,\n"
                    f"    SUM(s.seat_count) AS active_seats,\n"
                    f"    ROUND(SUM(s.seat_count) * p.current_seat_price, 2) AS period_seat_mrr_usd\n"
                    f"FROM dim_plans p\n"
                    f"INNER JOIN fact_subscriptions s ON s.plan_id = p.plan_id\n"
                    f"INNER JOIN dim_billing_accounts a ON a.account_id = s.account_id\n"
                    f"WHERE a.account_status = 'active'\n"
                    f"  AND s.sub_status = 'active'\n"
                    f"  AND s.start_date < '{nxt}'\n"
                    f"GROUP BY p.plan_id, p.plan_name, p.current_seat_price\n"
                    f"ORDER BY period_seat_mrr_usd DESC, p.plan_id ASC;\n"
                )

            fixed_sql = (
                f"SELECT\n"
                f"    p.plan_id,\n"
                f"    p.plan_name,\n"
                f"    SUM(s.seat_count) AS active_seats,\n"
                f"    ROUND(SUM(s.seat_count * h.historical_seat_price), 2) AS period_seat_mrr_usd\n"
                f"FROM fact_subscriptions s\n"
                f"JOIN dim_plans p ON p.plan_id = s.plan_id\n"
                f"JOIN dim_plan_price_history h\n"
                f"  ON h.plan_id = p.plan_id\n"
                f" AND h.effective_month = '{ym}'\n"
                f"JOIN dim_billing_accounts a ON a.account_id = s.account_id\n"
                f"WHERE a.account_status = 'active'\n"
                f"  AND s.sub_status = 'active'\n"
                f"  AND s.start_date < '{nxt}'\n"
                f"GROUP BY p.plan_id, p.plan_name\n"
                f"ORDER BY period_seat_mrr_usd DESC, p.plan_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][3])
            evidence_sql = (
                f"SELECT p.plan_id, "
                f"ROUND(SUM(s.seat_count * h.historical_seat_price), 2) AS period_seat_mrr_usd "
                f"FROM fact_subscriptions s "
                f"JOIN dim_plans p ON p.plan_id = s.plan_id "
                f"JOIN dim_plan_price_history h ON h.plan_id = p.plan_id AND h.effective_month = '{ym}' "
                f"JOIN dim_billing_accounts a ON a.account_id = s.account_id "
                f"WHERE p.plan_id = '{top_entity}' AND a.account_status = 'active' "
                f"AND s.sub_status = 'active' AND s.start_date < '{nxt}' "
                f"GROUP BY p.plan_id"
            )
            title = f"Price Increase Retroactively Inflating {report_name}"
            body = self._render_complaint(
                bug_class=bug_class,
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="period_seat_mrr_usd DESC, plan_id ASC",
                detailed_text=(
                    f"After our recent seat-price increase, `queries/failing_query.sql` retroactively "
                    f"restated `{ym}` seat MRR upward because it multiplies `fact_subscriptions.seat_count` "
                    f"by `dim_plans.current_seat_price` instead of `dim_plan_price_history.historical_seat_price` "
                    f"for `effective_month = '{ym}'`.\n\n"
                    f"Fix the historical period seat MRR calculation for `{ym}` and report the top "
                    f"`plan_id` (`affected_entity_id`) and true `period_seat_mrr_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"Ever since we rolled out new list pricing, the `{report_name}` "
                    f"(`queries/failing_query.sql`) has drifted above the locked `{ym}` board deck "
                    f"figures even though seat counts did not change.\n\n"
                    f"Diagnose why historical MRR shifted, fix the query using official historical "
                    f"pricing rules, and report the top `plan_id` (`affected_entity_id`) and true "
                    f"`period_seat_mrr_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Our CFO noticed that `{ym}` historical seat MRR numbers jumped overnight right "
                    f"after we updated plan list prices—past-period MRR should reflect what seats cost "
                    f"during `{ym}`, not today's list rate.\n\n"
                    f"Investigate the pricing model, compute accurate `{ym}` period seat MRR by plan, "
                    f"and report the highest-MRR plan (`affected_entity_id` = `plan_id`) and its true "
                    f"`period_seat_mrr_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "domain_formula":
            report_name = f"Monthly Net Collected Revenue by Account ({ym})"
            if variant == 0:
                # Wrong formula: ignores refunds & uses un-deduplicated payments
                broken_sql = (
                    f"SELECT\n"
                    f"    a.account_id,\n"
                    f"    a.account_name,\n"
                    f"    ROUND(SUM(p.amount_usd), 2) AS settled_payments_usd,\n"
                    f"    0.0 AS completed_refunds_usd,\n"
                    f"    ROUND(SUM(p.amount_usd), 2) AS net_collected_usd\n"
                    f"FROM raw_payment_events p\n"
                    f"JOIN dim_billing_accounts a ON a.account_id = p.account_id\n"
                    f"WHERE p.payment_status = 'settled'\n"
                    f"  AND p.payment_date >= '{start}'\n"
                    f"  AND p.payment_date < '{nxt}'\n"
                    f"GROUP BY a.account_id, a.account_name\n"
                    f"ORDER BY net_collected_usd DESC, a.account_id ASC;\n"
                )
            elif variant == 1:
                # Wrong formula: flat M:N join + includes pending/rejected refunds + ignores account_status
                broken_sql = (
                    f"SELECT\n"
                    f"    a.account_id,\n"
                    f"    a.account_name,\n"
                    f"    ROUND(SUM(p.amount_usd), 2) AS settled_payments_usd,\n"
                    f"    ROUND(SUM(COALESCE(r.refund_amount_usd, 0.0)), 2) AS completed_refunds_usd,\n"
                    f"    ROUND(SUM(p.amount_usd) - SUM(COALESCE(r.refund_amount_usd, 0.0)), 2) AS net_collected_usd\n"
                    f"FROM raw_payment_events p\n"
                    f"JOIN dim_billing_accounts a ON a.account_id = p.account_id\n"
                    f"LEFT JOIN fact_refunds r\n"
                    f"  ON r.payment_id = p.payment_id\n"
                    f" AND r.refund_date >= '{start}'\n"
                    f" AND r.refund_date < '{nxt}'\n"
                    f"WHERE p.payment_status IN ('settled', 'pending')\n"
                    f"  AND p.payment_date >= '{start}'\n"
                    f"  AND p.payment_date < '{nxt}'\n"
                    f"GROUP BY a.account_id, a.account_name\n"
                    f"ORDER BY net_collected_usd DESC, a.account_id ASC;\n"
                )
            else:
                # Wrong formula: deducts ALL refunds (pending/rejected) & forgets payment dedup
                broken_sql = (
                    f"WITH pay AS (\n"
                    f"    SELECT account_id, SUM(amount_usd) AS settled_payments_usd\n"
                    f"    FROM raw_payment_events\n"
                    f"    WHERE payment_status = 'settled'\n"
                    f"      AND payment_date >= '{start}'\n"
                    f"      AND payment_date < '{nxt}'\n"
                    f"    GROUP BY account_id\n"
                    f"),\n"
                    f"ref AS (\n"
                    f"    SELECT inv.account_id, SUM(rf.refund_amount_usd) AS completed_refunds_usd\n"
                    f"    FROM fact_refunds rf\n"
                    f"    JOIN fact_invoices inv ON inv.invoice_id = rf.invoice_id\n"
                    f"    WHERE rf.refund_date >= '{start}'\n"
                    f"      AND rf.refund_date < '{nxt}'\n"
                    f"    GROUP BY inv.account_id\n"
                    f")\n"
                    f"SELECT\n"
                    f"    a.account_id,\n"
                    f"    a.account_name,\n"
                    f"    ROUND(COALESCE(pay.settled_payments_usd, 0.0), 2) AS settled_payments_usd,\n"
                    f"    ROUND(COALESCE(ref.completed_refunds_usd, 0.0), 2) AS completed_refunds_usd,\n"
                    f"    ROUND(COALESCE(pay.settled_payments_usd, 0.0) - COALESCE(ref.completed_refunds_usd, 0.0), 2) AS net_collected_usd\n"
                    f"FROM dim_billing_accounts a\n"
                    f"LEFT JOIN pay ON pay.account_id = a.account_id\n"
                    f"LEFT JOIN ref ON ref.account_id = a.account_id\n"
                    f"WHERE COALESCE(pay.settled_payments_usd, 0.0) > 0\n"
                    f"   OR COALESCE(ref.completed_refunds_usd, 0.0) > 0\n"
                    f"ORDER BY net_collected_usd DESC, a.account_id ASC;\n"
                )

            fixed_sql = (
                f"WITH dedup_payments AS (\n"
                f"    SELECT\n"
                f"        payment_id,\n"
                f"        account_id,\n"
                f"        payment_date,\n"
                f"        amount_usd,\n"
                f"        payment_status,\n"
                f"        ROW_NUMBER() OVER (\n"
                f"            PARTITION BY payment_id\n"
                f"            ORDER BY ingested_at DESC, event_seq DESC\n"
                f"        ) AS rn\n"
                f"    FROM raw_payment_events\n"
                f"),\n"
                f"pay_agg AS (\n"
                f"    SELECT\n"
                f"        account_id,\n"
                f"        SUM(amount_usd) AS settled_payments_usd\n"
                f"    FROM dedup_payments\n"
                f"    WHERE rn = 1\n"
                f"      AND payment_status = 'settled'\n"
                f"      AND payment_date >= '{start}'\n"
                f"      AND payment_date < '{nxt}'\n"
                f"    GROUP BY account_id\n"
                f"),\n"
                f"ref_agg AS (\n"
                f"    SELECT\n"
                f"        inv.account_id,\n"
                f"        SUM(rf.refund_amount_usd) AS completed_refunds_usd\n"
                f"    FROM fact_refunds rf\n"
                f"    JOIN fact_invoices inv ON inv.invoice_id = rf.invoice_id\n"
                f"    WHERE rf.refund_status = 'completed'\n"
                f"      AND rf.refund_date >= '{start}'\n"
                f"      AND rf.refund_date < '{nxt}'\n"
                f"    GROUP BY inv.account_id\n"
                f")\n"
                f"SELECT\n"
                f"    a.account_id,\n"
                f"    a.account_name,\n"
                f"    ROUND(COALESCE(p.settled_payments_usd, 0.0), 2) AS settled_payments_usd,\n"
                f"    ROUND(COALESCE(r.completed_refunds_usd, 0.0), 2) AS completed_refunds_usd,\n"
                f"    ROUND(COALESCE(p.settled_payments_usd, 0.0) - COALESCE(r.completed_refunds_usd, 0.0), 2) AS net_collected_usd\n"
                f"FROM dim_billing_accounts a\n"
                f"LEFT JOIN pay_agg p ON p.account_id = a.account_id\n"
                f"LEFT JOIN ref_agg r ON r.account_id = a.account_id\n"
                f"WHERE a.account_status = 'active'\n"
                f"  AND (COALESCE(p.settled_payments_usd, 0.0) > 0 OR COALESCE(r.completed_refunds_usd, 0.0) > 0)\n"
                f"ORDER BY net_collected_usd DESC, a.account_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][4])
            evidence_sql = (
                f"WITH dp AS ("
                f"SELECT payment_id, account_id, payment_date, amount_usd, payment_status, "
                f"ROW_NUMBER() OVER (PARTITION BY payment_id ORDER BY ingested_at DESC, event_seq DESC) AS rn "
                f"FROM raw_payment_events), "
                f"pa AS (SELECT account_id, SUM(amount_usd) AS p_usd FROM dp "
                f"WHERE rn = 1 AND payment_status = 'settled' AND payment_date >= '{start}' AND payment_date < '{nxt}' "
                f"GROUP BY account_id), "
                f"ra AS (SELECT inv.account_id, SUM(rf.refund_amount_usd) AS r_usd "
                f"FROM fact_refunds rf JOIN fact_invoices inv ON inv.invoice_id = rf.invoice_id "
                f"WHERE rf.refund_status = 'completed' AND rf.refund_date >= '{start}' AND rf.refund_date < '{nxt}' "
                f"GROUP BY inv.account_id) "
                f"SELECT a.account_id, "
                f"ROUND(COALESCE(pa.p_usd, 0.0) - COALESCE(ra.r_usd, 0.0), 2) AS net_collected_usd "
                f"FROM dim_billing_accounts a LEFT JOIN pa ON pa.account_id = a.account_id "
                f"LEFT JOIN ra ON ra.account_id = a.account_id "
                f"WHERE a.account_id = '{top_entity}' AND a.account_status = 'active'"
            )
            title = f"Incorrect Net Collected Revenue Formula in {report_name}"
            body = self._render_complaint(
                bug_class=bug_class,
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="net_collected_usd DESC, account_id ASC",
                detailed_text=(
                    f"Finance Ops flagged that `queries/failing_query.sql` miscalculates `{ym}` "
                    f"`net_collected_usd` across `raw_payment_events`, `fact_refunds`, `fact_invoices`, "
                    f"and `dim_billing_accounts`—it violates the official net collected revenue definition "
                    f"(deduplicated settled payments minus completed refunds for active accounts only).\n\n"
                    f"Fix the formula for `{ym}` and report the top active account's `account_id` "
                    f"(`affected_entity_id`) and true `net_collected_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) does not match Finance's "
                    f"net cash collected definition for `{ym}`—refund deductions, payment status "
                    f"handling, and account eligibility are out of spec.\n\n"
                    f"Diagnose the formula violations, fix the query per company billing rules, and "
                    f"report the top account's `account_id` (`affected_entity_id`) and true "
                    f"`net_collected_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Our Finance Controller reported that `{ym}` net collected cash per customer "
                    f"disagrees with our accounting policy—some refunds are either missing or wrongly "
                    f"deducted, duplicated payment events sneak in, and inactive accounts appear in "
                    f"the leaderboard.\n\n"
                    f"Check the official net-collected-revenue rules, produce the corrected `{ym}` "
                    f"customer breakdown, and report the top customer (`affected_entity_id` = "
                    f"`account_id`) and its true `net_collected_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "non_sargable_date":
            report_name = f"Monthly Payment Event Volume by Status ({ym})"
            require_index_plan = True
            index_table_hint = "raw_payment_events"
            index_name_hint = "idx_raw_payment_events_date"

            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    payment_status,\n"
                    f"    COUNT(*) AS event_count,\n"
                    f"    ROUND(SUM(amount_usd), 2) AS gross_amount_usd\n"
                    f"FROM raw_payment_events\n"
                    f"WHERE strftime('%Y-%m', payment_date) = '{ym}'\n"
                    f"GROUP BY payment_status\n"
                    f"ORDER BY gross_amount_usd DESC, payment_status ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"SELECT\n"
                    f"    payment_status,\n"
                    f"    COUNT(*) AS event_count,\n"
                    f"    ROUND(SUM(amount_usd), 2) AS gross_amount_usd\n"
                    f"FROM raw_payment_events\n"
                    f"WHERE substr(payment_date, 1, 7) = '{ym}'\n"
                    f"GROUP BY payment_status\n"
                    f"ORDER BY gross_amount_usd DESC, payment_status ASC;\n"
                )
            else:
                broken_sql = (
                    f"SELECT\n"
                    f"    payment_status,\n"
                    f"    COUNT(*) AS event_count,\n"
                    f"    ROUND(SUM(amount_usd), 2) AS gross_amount_usd\n"
                    f"FROM raw_payment_events\n"
                    f"WHERE payment_date LIKE '{ym}-%'\n"
                    f"GROUP BY payment_status\n"
                    f"ORDER BY gross_amount_usd DESC, payment_status ASC;\n"
                )

            fixed_sql = (
                f"SELECT\n"
                f"    payment_status,\n"
                f"    COUNT(*) AS event_count,\n"
                f"    ROUND(SUM(amount_usd), 2) AS gross_amount_usd\n"
                f"FROM raw_payment_events\n"
                f"WHERE payment_date >= '{start}'\n"
                f"  AND payment_date < '{nxt}'\n"
                f"GROUP BY payment_status\n"
                f"ORDER BY gross_amount_usd DESC, payment_status ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][2])
            evidence_sql = (
                f"SELECT payment_status, ROUND(SUM(amount_usd), 2) AS gross_amount_usd "
                f"FROM raw_payment_events "
                f"WHERE payment_status = '{top_entity}' "
                f"AND payment_date >= '{start}' AND payment_date < '{nxt}' "
                f"GROUP BY payment_status"
            )
            title = f"Full Table Scan Alert on {report_name}"
            body = self._render_complaint(
                bug_class=bug_class,
                clarity_level=clarity_level,
                greenfield=False,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="gross_amount_usd DESC, payment_status ASC",
                detailed_text=(
                    f"Database SRE flagged a slow-query alert on `queries/failing_query.sql` for `{ym}`: "
                    f"even though `raw_payment_events` has index `idx_raw_payment_events_date` on "
                    f"`payment_date`, the date predicate wraps `payment_date` in a function/pattern, "
                    f"forcing a full table `SCAN` instead of an indexed range `SEARCH`.\n\n"
                    f"Rewrite the date predicate in `queries/failing_query.sql` to be sargable while "
                    f"preserving the exact same rows (no domain business rules change is needed; do NOT "
                    f"load domain skills). Report the top `payment_status` (`affected_entity_id`) and "
                    f"its `gross_amount_usd` (`key_metric_value`)."
                ),
                report_text=(
                    f"Our BI monitoring paged SRE because `{report_name}` (`queries/failing_query.sql`) "
                    f"is doing a full table scan instead of using the existing date index for `{ym}`.\n\n"
                    f"Rewrite the query to use an indexed date range scan while returning the exact "
                    f"same result rows (no business logic change needed). Report the top `payment_status` "
                    f"(`affected_entity_id`) and its `gross_amount_usd` (`key_metric_value`)."
                ),
                symptom_text=(
                    f"Our database ops team escalated that the `{ym}` payment-event status volume query "
                    f"(`queries/failing_query.sql`) is scanning the entire payment log instead of using "
                    f"its date index, causing dashboard timeouts.\n\n"
                    f"Inspect the table's index definitions, fix the date filter to use an indexed range "
                    f"search without altering the output rows, and report the top `payment_status` "
                    f"(`affected_entity_id`) and its `gross_amount_usd` (`key_metric_value`)."
                ),
            )

        elif bug_class == "cross_table_reconciliation":
            report_name = f"Monthly Account Collections Reconciliation ({ym})"
            if variant == 0:
                broken_sql = (
                    f"SELECT\n"
                    f"    a.account_id,\n"
                    f"    a.account_name,\n"
                    f"    ROUND(SUM(i.subtotal_usd - i.credit_memo_usd), 2) AS invoiced_net_usd,\n"
                    f"    ROUND(SUM(COALESCE(p.amount_usd, 0.0)) - SUM(COALESCE(r.refund_amount_usd, 0.0)), 2) AS net_collected_usd,\n"
                    f"    ROUND(SUM(i.subtotal_usd - i.credit_memo_usd) - (SUM(COALESCE(p.amount_usd, 0.0)) - SUM(COALESCE(r.refund_amount_usd, 0.0))), 2) AS uncollected_balance_usd\n"
                    f"FROM dim_billing_accounts a\n"
                    f"JOIN fact_invoices i ON i.account_id = a.account_id\n"
                    f"LEFT JOIN raw_payment_events p\n"
                    f"  ON p.invoice_id = i.invoice_id\n"
                    f" AND p.payment_date >= '{start}'\n"
                    f" AND p.payment_date < '{nxt}'\n"
                    f"LEFT JOIN fact_refunds r\n"
                    f"  ON r.invoice_id = i.invoice_id\n"
                    f" AND r.refund_date >= '{start}'\n"
                    f" AND r.refund_date < '{nxt}'\n"
                    f"WHERE i.invoice_date >= '{start}'\n"
                    f"  AND i.invoice_date < '{nxt}'\n"
                    f"GROUP BY a.account_id, a.account_name\n"
                    f"ORDER BY uncollected_balance_usd DESC, a.account_id ASC;\n"
                )
            elif variant == 1:
                broken_sql = (
                    f"SELECT\n"
                    f"    a.account_id,\n"
                    f"    a.account_name,\n"
                    f"    ROUND(SUM(i.subtotal_usd - COALESCE(i.credit_memo_usd, 0.0)), 2) AS invoiced_net_usd,\n"
                    f"    ROUND(SUM(COALESCE(p.amount_usd, 0.0)) - SUM(COALESCE(r.refund_amount_usd, 0.0)), 2) AS net_collected_usd,\n"
                    f"    ROUND(SUM(i.subtotal_usd - COALESCE(i.credit_memo_usd, 0.0)) - (SUM(COALESCE(p.amount_usd, 0.0)) - SUM(COALESCE(r.refund_amount_usd, 0.0))), 2) AS uncollected_balance_usd\n"
                    f"FROM dim_billing_accounts a\n"
                    f"JOIN fact_invoices i ON i.account_id = a.account_id\n"
                    f"LEFT JOIN raw_payment_events p\n"
                    f"  ON p.invoice_id = i.invoice_id\n"
                    f" AND p.payment_status = 'settled'\n"
                    f" AND p.payment_date >= '{start}'\n"
                    f" AND p.payment_date < '{nxt}'\n"
                    f"LEFT JOIN fact_refunds r\n"
                    f"  ON r.invoice_id = i.invoice_id\n"
                    f" AND r.refund_status = 'completed'\n"
                    f" AND r.refund_date >= '{start}'\n"
                    f" AND r.refund_date < '{nxt}'\n"
                    f"WHERE a.account_status = 'active'\n"
                    f"  AND i.invoice_status IN ('paid', 'open')\n"
                    f"  AND i.invoice_date >= '{start}'\n"
                    f"  AND i.invoice_date < '{nxt}'\n"
                    f"GROUP BY a.account_id, a.account_name\n"
                    f"ORDER BY uncollected_balance_usd DESC, a.account_id ASC;\n"
                )
            else:
                broken_sql = (
                    f"WITH inv AS (\n"
                    f"    SELECT account_id, SUM(subtotal_usd - COALESCE(credit_memo_usd, 0.0)) AS invoiced_net_usd\n"
                    f"    FROM fact_invoices\n"
                    f"    WHERE invoice_date >= '{start}' AND invoice_date < '{nxt}'\n"
                    f"    GROUP BY account_id\n"
                    f"),\n"
                    f"pay AS (\n"
                    f"    SELECT account_id, SUM(amount_usd) AS paid_usd\n"
                    f"    FROM raw_payment_events\n"
                    f"    WHERE payment_status = 'settled'\n"
                    f"      AND payment_date >= '{start}' AND payment_date < '{nxt}'\n"
                    f"    GROUP BY account_id\n"
                    f")\n"
                    f"SELECT\n"
                    f"    a.account_id,\n"
                    f"    a.account_name,\n"
                    f"    ROUND(inv.invoiced_net_usd, 2) AS invoiced_net_usd,\n"
                    f"    ROUND(COALESCE(pay.paid_usd, 0.0), 2) AS net_collected_usd,\n"
                    f"    ROUND(inv.invoiced_net_usd - COALESCE(pay.paid_usd, 0.0), 2) AS uncollected_balance_usd\n"
                    f"FROM dim_billing_accounts a\n"
                    f"JOIN inv ON inv.account_id = a.account_id\n"
                    f"LEFT JOIN pay ON pay.account_id = a.account_id\n"
                    f"ORDER BY uncollected_balance_usd DESC, a.account_id ASC;\n"
                )

            fixed_sql = (
                f"WITH inv_agg AS (\n"
                f"    SELECT\n"
                f"        account_id,\n"
                f"        SUM(subtotal_usd - COALESCE(credit_memo_usd, 0.0)) AS invoiced_net_usd\n"
                f"    FROM fact_invoices\n"
                f"    WHERE invoice_status IN ('paid', 'open')\n"
                f"      AND invoice_date >= '{start}'\n"
                f"      AND invoice_date < '{nxt}'\n"
                f"    GROUP BY account_id\n"
                f"),\n"
                f"dedup_payments AS (\n"
                f"    SELECT\n"
                f"        payment_id,\n"
                f"        account_id,\n"
                f"        payment_date,\n"
                f"        amount_usd,\n"
                f"        payment_status,\n"
                f"        ROW_NUMBER() OVER (\n"
                f"            PARTITION BY payment_id\n"
                f"            ORDER BY ingested_at DESC, event_seq DESC\n"
                f"        ) AS rn\n"
                f"    FROM raw_payment_events\n"
                f"),\n"
                f"pay_agg AS (\n"
                f"    SELECT\n"
                f"        account_id,\n"
                f"        SUM(amount_usd) AS settled_usd\n"
                f"    FROM dedup_payments\n"
                f"    WHERE rn = 1\n"
                f"      AND payment_status = 'settled'\n"
                f"      AND payment_date >= '{start}'\n"
                f"      AND payment_date < '{nxt}'\n"
                f"    GROUP BY account_id\n"
                f"),\n"
                f"ref_agg AS (\n"
                f"    SELECT\n"
                f"        inv.account_id,\n"
                f"        SUM(rf.refund_amount_usd) AS refund_usd\n"
                f"    FROM fact_refunds rf\n"
                f"    JOIN fact_invoices inv ON inv.invoice_id = rf.invoice_id\n"
                f"    WHERE rf.refund_status = 'completed'\n"
                f"      AND rf.refund_date >= '{start}'\n"
                f"      AND rf.refund_date < '{nxt}'\n"
                f"    GROUP BY inv.account_id\n"
                f")\n"
                f"SELECT\n"
                f"    a.account_id,\n"
                f"    a.account_name,\n"
                f"    ROUND(ia.invoiced_net_usd, 2) AS invoiced_net_usd,\n"
                f"    ROUND(COALESCE(pa.settled_usd, 0.0) - COALESCE(ra.refund_usd, 0.0), 2) AS net_collected_usd,\n"
                f"    ROUND(ia.invoiced_net_usd - (COALESCE(pa.settled_usd, 0.0) - COALESCE(ra.refund_usd, 0.0)), 2) AS uncollected_balance_usd\n"
                f"FROM dim_billing_accounts a\n"
                f"JOIN inv_agg ia ON ia.account_id = a.account_id\n"
                f"LEFT JOIN pay_agg pa ON pa.account_id = a.account_id\n"
                f"LEFT JOIN ref_agg ra ON ra.account_id = a.account_id\n"
                f"WHERE a.account_status = 'active'\n"
                f"  AND ia.invoiced_net_usd > 0\n"
                f"ORDER BY uncollected_balance_usd DESC, a.account_id ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            top_entity = str(expected_rows[0][0])
            top_metric = float(expected_rows[0][4])
            evidence_sql = (
                f"WITH ia AS (SELECT account_id, SUM(subtotal_usd - COALESCE(credit_memo_usd, 0.0)) AS inv_net "
                f"FROM fact_invoices WHERE invoice_status IN ('paid', 'open') "
                f"AND invoice_date >= '{start}' AND invoice_date < '{nxt}' GROUP BY account_id), "
                f"dp AS (SELECT payment_id, account_id, payment_date, amount_usd, payment_status, "
                f"ROW_NUMBER() OVER (PARTITION BY payment_id ORDER BY ingested_at DESC, event_seq DESC) AS rn "
                f"FROM raw_payment_events), "
                f"pa AS (SELECT account_id, SUM(amount_usd) AS p_usd FROM dp "
                f"WHERE rn = 1 AND payment_status = 'settled' AND payment_date >= '{start}' AND payment_date < '{nxt}' "
                f"GROUP BY account_id), "
                f"ra AS (SELECT inv.account_id, SUM(rf.refund_amount_usd) AS r_usd "
                f"FROM fact_refunds rf JOIN fact_invoices inv ON inv.invoice_id = rf.invoice_id "
                f"WHERE rf.refund_status = 'completed' AND rf.refund_date >= '{start}' AND rf.refund_date < '{nxt}' "
                f"GROUP BY inv.account_id) "
                f"SELECT a.account_id, "
                f"ROUND(ia.inv_net - (COALESCE(pa.p_usd, 0.0) - COALESCE(ra.r_usd, 0.0)), 2) AS uncollected_balance_usd "
                f"FROM dim_billing_accounts a JOIN ia ON ia.account_id = a.account_id "
                f"LEFT JOIN pa ON pa.account_id = a.account_id LEFT JOIN ra ON ra.account_id = a.account_id "
                f"WHERE a.account_id = '{top_entity}' AND a.account_status = 'active'"
            )
            title = f"Broken AR & Cash Reconciliation in {report_name}"
            body = self._render_complaint(
                bug_class=bug_class,
                clarity_level=clarity_level,
                greenfield=greenfield,
                ym=ym,
                report_name=report_name,
                expected_cols=expected_cols,
                order_desc="uncollected_balance_usd DESC, account_id ASC",
                detailed_text=(
                    f"Accounts Receivable flagged that `queries/failing_query.sql` produces wildly "
                    f"inaccurate `uncollected_balance_usd` for `{ym}` when reconciling `fact_invoices` "
                    f"against `raw_payment_events` and `fact_refunds` for active `dim_billing_accounts`—due to "
                    f"M:N join multiplication, un-deduplicated payments, missing refund or status filters, "
                    f"and/or NULL credit memo drops.\n\n"
                    f"Reconcile valid invoiced net amounts against net collected cash independently per "
                    f"account for `{ym}` and report the account with the largest `uncollected_balance_usd` "
                    f"(`affected_entity_id` = `account_id`, `key_metric_value` = `uncollected_balance_usd`)."
                ),
                report_text=(
                    f"The `{report_name}` (`queries/failing_query.sql`) shows nonsensical balances for "
                    f"`{ym}`—invoiced totals and net cash collected fail to tie out to our AR ledger.\n\n"
                    f"Diagnose the cross-table reconciliation bugs, fix the query per official billing "
                    f"reconciliation rules, and report the account with the highest `uncollected_balance_usd` "
                    f"(`affected_entity_id` = `account_id`, `key_metric_value` = `uncollected_balance_usd`)."
                ),
                symptom_text=(
                    f"Our Collections Manager escalated that `{ym}` customer AR balances do not tie out "
                    f"at all—valid invoices, settled payments, and completed refunds are colliding whenever "
                    f"an account has split payments, retried webhooks, or partial refunds.\n\n"
                    f"Reconcile `{ym}` billed revenue against net cash collected per active customer "
                    f"following company billing rules, and report the customer with the highest "
                    f"`uncollected_balance_usd` (`affected_entity_id` = `account_id`, `key_metric_value` "
                    f"= `uncollected_balance_usd`)."
                ),
            )

        elif bug_class == "missing_group_by":
            report_name = "Invoice Status Breakdown by Account Segment"
            target_seg = str(meta["target_segment"])
            broken_sql = (
                "SELECT\n"
                "    a.segment,\n"
                "    i.invoice_status,\n"
                "    COUNT(*) AS invoice_count\n"
                "FROM fact_invoices i\n"
                "JOIN dim_billing_accounts a ON a.account_id = i.account_id\n"
                "GROUP BY a.segment\n"
                "ORDER BY a.segment ASC;\n"
            )
            fixed_sql = (
                "SELECT\n"
                "    a.segment,\n"
                "    i.invoice_status,\n"
                "    COUNT(*) AS invoice_count\n"
                "FROM fact_invoices i\n"
                "JOIN dim_billing_accounts a ON a.account_id = i.account_id\n"
                "GROUP BY a.segment, i.invoice_status\n"
                "ORDER BY a.segment ASC, i.invoice_status ASC;\n"
            )
            cur = conn.execute(fixed_sql)
            expected_cols = tuple(d[0] for d in cur.description)
            expected_rows = cur.fetchall()
            paid_cnt_row = conn.execute(
                "SELECT COUNT(*) FROM fact_invoices i "
                "JOIN dim_billing_accounts a ON a.account_id = i.account_id "
                "WHERE a.segment = ? AND i.invoice_status = 'paid'",
                (target_seg,),
            ).fetchone()
            top_entity = target_seg
            top_metric = int(paid_cnt_row[0])
            evidence_sql = (
                f"SELECT a.segment, i.invoice_status, COUNT(*) AS invoice_count "
                f"FROM fact_invoices i JOIN dim_billing_accounts a ON a.account_id = i.account_id "
                f"WHERE a.segment = '{target_seg}' AND i.invoice_status = 'paid' "
                f"GROUP BY a.segment, i.invoice_status"
            )
            title = f"Collapsed Status Rows in {report_name}"
            if clarity_level == 1:
                body = (
                    f"`queries/failing_query.sql` queries `fact_invoices` (`account_id`, `invoice_status`) "
                    f"joined to `dim_billing_accounts` (`account_id`, `segment`) to produce invoice counts per "
                    f"`(segment, invoice_status)` ordered by `segment ASC, invoice_status ASC`, but omits "
                    f"`i.invoice_status` from both `GROUP BY` and `ORDER BY`, collapsing all statuses into "
                    f"one row per segment.\n\n"
                    f"- Fix `queries/failing_query.sql` to `GROUP BY a.segment, i.invoice_status` and "
                    f"`ORDER BY a.segment ASC, i.invoice_status ASC`.\n"
                    f"- Set `affected_entity_id` to `\"{target_seg}\"`.\n"
                    f"- Set `key_metric_value` to the exact `invoice_count` of `'paid'` invoices for "
                    f"segment `\"{target_seg}\"`.\n"
                    f"- All schema and SQL fix details are provided above—do NOT load any `.pi/skills/` files."
                )
            else:
                body = (
                    f"The `{report_name}` (`queries/failing_query.sql`) is supposed to return one row per "
                    f"`(segment, invoice_status)` pair sorted by `segment ASC, invoice_status ASC`, but it "
                    f"only returns one collapsed row per segment.\n\n"
                    f"- Fix the grouping and ordering bug in `queries/failing_query.sql` (no domain rules "
                    f"skill is needed).\n"
                    f"- Set `affected_entity_id` to `\"{target_seg}\"`.\n"
                    f"- Set `key_metric_value` to the exact `invoice_count` of `'paid'` invoices in "
                    f"segment `\"{target_seg}\"`."
                )

        else:  # simple_lookup
            report_name = "Invoice Status & Line Count Lookup"
            lookup_inv_id = str(meta["lookup_invoice_id"])
            lookup_acct_id = str(meta["lookup_account_id"])
            lookup_status = str(meta["lookup_invoice_status"])
            lookup_lines = int(meta["lookup_line_count"])

            broken_sql = None
            fixed_sql = None
            expected_cols = ("invoice_id", "account_id", "invoice_status", "line_count")
            expected_rows = [(lookup_inv_id, lookup_acct_id, lookup_status, lookup_lines)]
            top_entity = lookup_inv_id
            top_metric = lookup_lines
            evidence_sql = (
                f"SELECT i.invoice_id, i.account_id, i.invoice_status, COUNT(l.line_id) AS line_count "
                f"FROM fact_invoices i JOIN fact_invoice_lines l ON l.invoice_id = i.invoice_id "
                f"WHERE i.invoice_id = '{lookup_inv_id}' "
                f"GROUP BY i.invoice_id, i.account_id, i.invoice_status"
            )
            title = f"Support Lookup — Invoice {lookup_inv_id}"
            if clarity_level == 1:
                body = (
                    f"Billing Support needs the current status, customer account ID, and exact number of "
                    f"line items for invoice `{lookup_inv_id}`.\n\n"
                    f"Relevant schema:\n"
                    f"- `fact_invoices` columns: `invoice_id`, `account_id`, `invoice_status`\n"
                    f"- `fact_invoice_lines` columns: `line_id`, `invoice_id`\n\n"
                    f"- Set `affected_entity_id` to `\"{lookup_inv_id}\"`.\n"
                    f"- Set `key_metric_value` to the exact line item count (`COUNT(*)`) in "
                    f"`fact_invoice_lines` for `{lookup_inv_id}`.\n"
                    f"- Include the invoice's `invoice_status` and `account_id` in `resolution_summary`.\n"
                    f"- All schema details are provided above—do NOT load any `.pi/skills/` files."
                )
            else:
                body = (
                    f"A customer support specialist is asking for the current billing status, owning "
                    f"customer account ID, and exact number of billed line items on invoice "
                    f"`{lookup_inv_id}`.\n\n"
                    f"- Inspect the warehouse schema to locate the invoice header and invoice line tables.\n"
                    f"- Set `affected_entity_id` to `\"{lookup_inv_id}\"`.\n"
                    f"- Set `key_metric_value` to the exact count of line items on `{lookup_inv_id}`.\n"
                    f"- Include the invoice's status and account ID in `resolution_summary`.\n"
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
        bug_class: str,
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
