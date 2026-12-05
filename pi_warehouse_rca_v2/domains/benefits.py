"""Employee Benefits Administration & Claims database domain for Pi-Warehouse-RCA v2."""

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

_BENEFITS_DDL = """
CREATE TABLE dim_departments (
    dept_id TEXT PRIMARY KEY,
    dept_name TEXT NOT NULL,
    cost_center TEXT NOT NULL,
    region TEXT NOT NULL
);

CREATE TABLE dim_employees (
    employee_id TEXT PRIMARY KEY,
    employee_name TEXT NOT NULL,
    dept_id TEXT NOT NULL REFERENCES dim_departments(dept_id),
    hire_date TEXT NOT NULL,
    employment_status TEXT NOT NULL
);

CREATE TABLE dim_dependents (
    dependent_id TEXT PRIMARY KEY,
    employee_id TEXT NOT NULL REFERENCES dim_employees(employee_id),
    relationship TEXT NOT NULL,
    birth_year INTEGER NOT NULL,
    is_verified INTEGER NOT NULL
);

CREATE TABLE dim_benefit_plans (
    plan_id TEXT PRIMARY KEY,
    plan_name TEXT NOT NULL,
    plan_tier TEXT NOT NULL,
    current_monthly_premium REAL NOT NULL,
    waiting_period_days INTEGER NOT NULL,
    annual_coverage_cap REAL NOT NULL
);

CREATE TABLE dim_plan_year_rates (
    rate_id TEXT PRIMARY KEY,
    plan_id TEXT NOT NULL REFERENCES dim_benefit_plans(plan_id),
    effective_month TEXT NOT NULL,
    period_monthly_premium REAL NOT NULL,
    employer_subsidy_pct REAL NOT NULL
);

CREATE TABLE fact_enrollments (
    enrollment_id TEXT PRIMARY KEY,
    employee_id TEXT NOT NULL REFERENCES dim_employees(employee_id),
    plan_id TEXT NOT NULL REFERENCES dim_benefit_plans(plan_id),
    effective_date TEXT NOT NULL,
    enrollment_status TEXT NOT NULL,
    monthly_premium_usd REAL NOT NULL,
    employer_contribution_usd REAL
);

CREATE TABLE raw_benefit_claims (
    claim_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id TEXT NOT NULL,
    enrollment_id TEXT NOT NULL REFERENCES fact_enrollments(enrollment_id),
    employee_id TEXT NOT NULL REFERENCES dim_employees(employee_id),
    plan_id TEXT NOT NULL REFERENCES dim_benefit_plans(plan_id),
    service_date TEXT NOT NULL,
    claim_amount_usd REAL NOT NULL,
    claim_status TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);

CREATE INDEX idx_raw_benefit_claims_date ON raw_benefit_claims(service_date);
"""

_DEPARTMENTS: tuple[tuple[str, str, str], ...] = (
    ("Engineering", "CC-101", "North America"),
    ("Product", "CC-102", "North America"),
    ("Finance", "CC-103", "EMEA"),
    ("Operations", "CC-104", "North America"),
    ("Sales", "CC-105", "EMEA"),
    ("Customer Success", "CC-106", "APAC"),
    ("Legal", "CC-107", "EMEA"),
    ("People Ops", "CC-108", "APAC"),
    ("Security", "CC-109", "LATAM"),
)

_PLANS: tuple[tuple[str, str, str], ...] = (
    ("PLN-01", "PPO Gold Medical", "Gold"),
    ("PLN-02", "PPO Silver Medical", "Silver"),
    ("PLN-03", "HDHP Saver Medical", "Bronze"),
    ("PLN-04", "EPO Metro Medical", "Gold"),
    ("PLN-05", "Premier Dental Plus", "Plus"),
    ("PLN-06", "Executive Vision & Health", "Gold"),
    ("PLN-07", "Family Wellness Bundle", "Silver"),
    ("PLN-08", "Supplemental Life & Health", "Voluntary"),
)

_FIRST_NAMES: tuple[str, ...] = (
    "Elena", "Marcus", "Priya", "Daniel", "Hannah", "Omar", "Sofia", "Liam",
    "Mei", "Noah", "Nadia", "Lucas", "Amara", "Ethan", "Chloe", "Victor",
)

_LAST_NAMES: tuple[str, ...] = (
    "Patel", "Kim", "Rivera", "OConnor", "Mensah", "Novak", "Sato", "Haddad",
    "Silva", "Lindqvist", "Bauer", "Rossi", "Adebayo", "Chen", "Keller", "Morales",
)

_RELATIONSHIPS: tuple[str, ...] = ("spouse", "child", "domestic_partner")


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


class EmployeeBenefitsDomain(BaseWarehouseDomain):
    """HR employee benefits administration, enrollments, plan rates, and claims domain."""

    domain_id = "employee_benefits"
    vertical = "Employee Benefits Administration & Claims"
    skill_name = "employee-benefits"
    skill_description = (
        "Employee benefits grain, dependent fanout prevention, active enrollment and "
        "employment status rules, NULL employer contribution handling, raw claims "
        "deduplication, historical period plan rates, 30-day waiting period, and "
        "coverage cap reconciliation."
    )

    def build_skill_doc(self) -> SkillDoc:
        content = """# Employee Benefits Administration & Claims Skill (`employee-benefits`)

## 1. Domain Scope & Table Grain
This skill governs HR benefits administration analytics across departments, employees, dependents, benefit plans, historical plan-year rate schedules, enrollments, and raw benefit claims.

| Table | Grain | Key Notes |
|---|---|---|
| `dim_departments` | 1 row per `dept_id` | Cost center and organizational hierarchy |
| `dim_employees` | 1 row per `employee_id` | Stores `hire_date` and `employment_status` |
| `dim_dependents` | 1:M child of `dim_employees` (`dependent_id`) | Multiple dependents per employee; `is_verified = 1` indicates verified dependents |
| `dim_benefit_plans` | 1 row per `plan_id` | `current_monthly_premium` is the **mutable current** catalog rate, not historical; `annual_coverage_cap` is plan coverage cap |
| `dim_plan_year_rates` | 1 row per `(plan_id, effective_month)` | Historical period schedule (`period_monthly_premium`, `employer_subsidy_pct`) |
| `fact_enrollments` | M:N (`enrollment_id`, employee × plan) | `employer_contribution_usd` is **nullable** (`NULL` for unsubsidized/voluntary elections) |
| `raw_benefit_claims` | Append-only claim ingest log (`claim_seq`) | May contain duplicate rows sharing the same `claim_id` across carrier feed loads |

## 2. Canonical Business Rules

### A. Active Benefits Eligibility Filter
- Active monthly benefits metrics for a reporting month (`YYYY-MM`, with exclusive upper bound `next_month_start`) MUST include ONLY rows satisfying ALL three conditions:
  1. `fact_enrollments.enrollment_status = 'active'`
  2. `dim_employees.employment_status = 'active'`
  3. `fact_enrollments.effective_date < '<next_month_start>'`
- Exclude `'terminated'`, `'waived'`, `'pending'`, and `'on_leave'` records (including stale `'active'` enrollments tied to terminated employees).

### B. Dependent Fan-Out Prevention
- `dim_dependents` has a 1:M relationship with `dim_employees`.
- NEVER sum `fact_enrollments.monthly_premium_usd` after joining `dim_dependents` directly—doing so multiplies an employee's premium by their dependent count.
- When reporting department active monthly premiums alongside verified dependent counts (`dim_dependents.is_verified = 1` for active employees with `employment_status = 'active'`), pre-aggregate `fact_enrollments` and `dim_dependents` in separate CTEs/subqueries per `dept_id` before joining to `dim_departments`.

### C. Employee Out-of-Pocket Cost & NULL Employer Contribution
- `fact_enrollments.employer_contribution_usd` is `NULL` when a plan election receives zero employer subsidy.
- Employee monthly out-of-pocket cost MUST wrap `employer_contribution_usd` in `COALESCE(..., 0.0)`:
  `ROUND(SUM(fact_enrollments.monthly_premium_usd - COALESCE(fact_enrollments.employer_contribution_usd, 0.0)), 2)`
- Never compute `monthly_premium_usd - employer_contribution_usd` without `COALESCE`, as SQL `NULL` arithmetic silently drops unsubsidized enrollments.

### D. Raw Benefit Claims Deduplication & Approved Status
- `raw_benefit_claims` is append-only and can contain multiple carrier feed rows for the same `claim_id`.
- ALWAYS deduplicate by `claim_id` keeping the single latest row ordered by `ingested_at DESC, claim_seq DESC` (`ROW_NUMBER() OVER (PARTITION BY claim_id ORDER BY ingested_at DESC, claim_seq DESC) = 1`).
- After deduplication, keep ONLY approved claims (`claim_status = 'approved'`) within the target reporting month (`service_date >= '<month_start>' AND service_date < '<next_month_start>'`). Exclude `'denied'`, `'pending'`, and `'reversed'` claims.

### E. Historical Period Plan-Rate Cost
- `dim_benefit_plans.current_monthly_premium` reflects current catalog pricing and MUST NOT be used for historical month reporting.
- Historical period plan-rate cost for reporting month `YYYY-MM` MUST join `dim_plan_year_rates` on `plan_id` AND `effective_month = '<YYYY-MM>'`, summing `dim_plan_year_rates.period_monthly_premium` across active enrollments (`enrollment_status = 'active'`, `employment_status = 'active'`, `effective_date < '<next_month_start>'`).

### F. Eligibility Waiting Period (30-Day Employer Subsidy Rule)
- Corporate policy applies a uniform **30-day waiting period** before an enrollment qualifies for employer benefits subsidy.
- An enrollment qualifies for employer subsidy ONLY when:
  1. `fact_enrollments.enrollment_status = 'active'` AND `dim_employees.employment_status = 'active'`
  2. `fact_enrollments.effective_date < '<next_month_start>'`
  3. `julianday(fact_enrollments.effective_date) - julianday(dim_employees.hire_date) >= 30` (equivalently `fact_enrollments.effective_date >= date(dim_employees.hire_date, '+30 days')`)
- Eligible monthly employer subsidy per department is:
  `ROUND(SUM(COALESCE(fact_enrollments.employer_contribution_usd, 0.0)), 2)`

### G. Department Coverage Cap vs. Approved Claims Reconciliation
For a reporting month (`[month_start, next_month_start)`), reconcile coverage caps against approved claims per `dept_id` using separate pre-aggregated CTEs/subqueries:
1. `total_coverage_cap_usd`: `ROUND(SUM(p.annual_coverage_cap), 2)` over active enrollments (`e.enrollment_status = 'active'`, `emp.employment_status = 'active'`, `e.effective_date < '<next_month_start>'`) joined to `dim_employees emp` and `dim_benefit_plans p`, grouped by `emp.dept_id`.
2. `approved_claims_usd`: Deduplicate `raw_benefit_claims` by `claim_id` (latest `ingested_at`, tie-break max `claim_seq`), filter to `claim_status = 'approved'` and `service_date >= '<month_start>' AND service_date < '<next_month_start>'`, join `dim_employees emp` on `employee_id`, and compute `ROUND(SUM(claim_amount_usd), 2)` grouped by `emp.dept_id`.
3. `remaining_coverage_usd = ROUND(COALESCE(total_coverage_cap_usd, 0.0) - COALESCE(approved_claims_usd, 0.0), 2)`.
4. Include departments with `COALESCE(total_coverage_cap_usd, 0.0) > 0`.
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
        start_dt = _parse_date(start_date)

        conn.executescript(_BENEFITS_DDL)

        # 1. dim_departments (6..9 rows)
        n_depts = rng.randint(6, 9)
        dept_ids: list[str] = []
        dept_pool = list(_DEPARTMENTS[:n_depts])
        for idx, (d_name, cc, region) in enumerate(dept_pool, start=1):
            did = f"DEPT-{idx:02d}"
            dept_ids.append(did)
            conn.execute(
                "INSERT INTO dim_departments VALUES (?, ?, ?, ?)",
                (did, d_name, cc, region),
            )
        focus_dept = rng.choice(dept_ids)

        # 2. dim_benefit_plans (5..8 rows) & 3. dim_plan_year_rates (15..24 rows)
        n_plans = rng.randint(5, len(_PLANS))
        plan_ids: list[str] = []
        period_premiums: dict[str, float] = {}
        used_caps: set[float] = set()
        rate_seq = 0
        selected_plans = list(_PLANS[:n_plans])
        focus_plan = rng.choice([p[0] for p in selected_plans])
        for pid, pname, tier in selected_plans:
            plan_ids.append(pid)
            base_prem = rng.uniform(240.0, 680.0)
            if pid == focus_plan:
                base_prem = rng.uniform(520.0, 760.0)
            p_prem = round(base_prem, 2)
            period_premiums[pid] = p_prem
            if bug_class == "historical_vs_current":
                cur_prem = round(p_prem * rng.uniform(1.28, 1.58), 2)
            else:
                cur_prem = round(p_prem * rng.uniform(1.08, 1.22), 2)
            base_cap = rng.uniform(6500.0, 26000.0)
            if pid == focus_plan:
                base_cap = rng.uniform(18000.0, 29500.0)
            cap = round(base_cap, 2)
            while cap in used_caps:
                cap = round(cap + 250.50, 2)
            used_caps.add(cap)
            conn.execute(
                "INSERT INTO dim_benefit_plans VALUES (?, ?, ?, ?, ?, ?)",
                (pid, pname, tier, cur_prem, 30, cap),
            )

            for m_str, mult in ((prev_ym, 0.96), (ym, 1.00), (after_ym, 1.04)):
                rate_seq += 1
                m_prem = p_prem if m_str == ym else round(p_prem * mult, 2)
                sub_pct = round(rng.uniform(0.55, 0.85), 2)
                conn.execute(
                    "INSERT INTO dim_plan_year_rates VALUES (?, ?, ?, ?, ?)",
                    (f"RT-{rate_seq:04d}", pid, m_str, m_prem, sub_pct),
                )

        # 4. dim_employees (58..84 rows) & 5. dim_dependents (~90..150 rows)
        n_emps = rng.randint(58, 84)
        employees: list[tuple[str, str, dt.date, str, bool]] = []
        dep_seq = 0

        # Ensure every department gets a strong mix of active (tenured + recent) and terminated employees
        dept_weights = [
            rng.uniform(1.3, 1.8) if d == focus_dept else rng.uniform(0.7, 1.3)
            for d in dept_ids
        ]

        for e_idx in range(1, n_emps + 1):
            eid = f"EMP-{e_idx:04d}"
            fname = rng.choice(_FIRST_NAMES)
            lname = rng.choice(_LAST_NAMES)
            # First 4 * n_depts employees cover every department evenly; remainder weighted randomly
            if e_idx <= n_depts * 4:
                did = dept_ids[(e_idx - 1) % n_depts]
                slot = (e_idx - 1) // n_depts  # 0, 1, 2, 3
                if slot in (0, 1):
                    emp_status = "active"
                    is_recent_hire = False
                elif slot == 2:
                    emp_status = "active"
                    is_recent_hire = True
                else:
                    emp_status = "terminated"
                    is_recent_hire = False
            else:
                did = rng.choices(dept_ids, weights=dept_weights, k=1)[0]
                roll = rng.random()
                if roll < 0.80:
                    emp_status = "active"
                elif roll < 0.93:
                    emp_status = "terminated"
                else:
                    emp_status = "on_leave"
                is_recent_hire = emp_status == "active" and rng.random() < 0.28

            if is_recent_hire:
                # Hired 2..20 days before start_dt so enrollment in target month is < 30 days after hire
                hire_dt = start_dt - dt.timedelta(days=rng.randint(2, 16))
            else:
                hire_dt = start_dt - dt.timedelta(days=rng.randint(75, 720))

            employees.append((eid, did, hire_dt, emp_status, is_recent_hire))
            conn.execute(
                "INSERT INTO dim_employees VALUES (?, ?, ?, ?, ?)",
                (eid, f"{fname} {lname}", did, hire_dt.isoformat(), emp_status),
            )

            # Dependents: 0..3 per employee (~75% have >=1, ~48% have >=2 for guaranteed 1:M fanout)
            if e_idx <= n_depts * 2:
                n_deps = rng.randint(2, 3)
            else:
                n_deps = rng.choices((0, 1, 2, 3), weights=(25, 25, 28, 22), k=1)[0]
            for _ in range(n_deps):
                dep_seq += 1
                rel = rng.choice(_RELATIONSHIPS)
                byear = rng.randint(1975, 2022)
                is_ver = 1 if rng.random() < 0.82 else 0
                conn.execute(
                    "INSERT INTO dim_dependents VALUES (?, ?, ?, ?, ?)",
                    (f"DEP-{dep_seq:05d}", eid, rel, byear, is_ver),
                )

        # 6. fact_enrollments (M:N employees x plans, ~120..200 rows)
        enr_seq = 0
        enrollments: list[tuple[str, str, str, str, str]] = []  # (enr_id, emp_id, plan_id, eff_date, enr_status)

        for e_idx, (eid, did, hire_dt, emp_status, is_recent_hire) in enumerate(employees, start=1):
            n_emp_plans = rng.randint(2, 3) if e_idx <= n_depts * 3 else rng.randint(1, 3)
            chosen_plans = rng.sample(plan_ids, k=n_emp_plans)

            for p_pos, pid in enumerate(chosen_plans):
                enr_seq += 1
                enr_id = f"ENR-{enr_seq:05d}"

                if is_recent_hire:
                    # Strictly within 5..20 days after hire_date and strictly < next_date
                    eff_dt = hire_dt + dt.timedelta(days=rng.randint(5, 20))
                    max_eff = start_dt + dt.timedelta(days=25)
                    if eff_dt > max_eff:
                        eff_dt = max_eff
                    # Guarantee eff_dt - hire_dt is strictly in [5, 22]
                    if (eff_dt - hire_dt).days >= 25:
                        hire_dt = eff_dt - dt.timedelta(days=14)
                        conn.execute(
                            "UPDATE dim_employees SET hire_date = ? WHERE employee_id = ?",
                            (hire_dt.isoformat(), eid),
                        )
                else:
                    # Strictly >= 45 days after hire_date; mostly before next_date, few in after_ym
                    if p_pos == 0 or rng.random() < 0.90:
                        eff_dt = start_dt - dt.timedelta(days=rng.randint(0, 30))
                        if (eff_dt - hire_dt).days < 40:
                            eff_dt = hire_dt + dt.timedelta(days=45)
                    else:
                        eff_dt = _parse_date(f"{after_ym}-{rng.randint(1, 15):02d}")

                # Enrollment status: ensure active, terminated, waived all exist, plus stale active on terminated employees
                if emp_status == "active":
                    if p_pos == 0:
                        enr_status = "active"
                    else:
                        roll = rng.random()
                        if roll < 0.68:
                            enr_status = "active"
                        elif roll < 0.84:
                            enr_status = "waived"
                        elif roll < 0.95:
                            enr_status = "terminated"
                        else:
                            enr_status = "pending"
                else:
                    # Stale 'active' enrollments on terminated/on_leave employees to test status_leak
                    enr_status = "active" if (p_pos == 0 or rng.random() < 0.50) else "terminated"

                prem_mult = rng.uniform(1.10, 1.25) if (did == focus_dept or pid == focus_plan) else rng.uniform(0.94, 1.12)
                monthly_prem = round(period_premiums[pid] * prem_mult, 2)

                # Nullable employer_contribution_usd:
                # Guarantee mix of NULL (unsubsidized) and non-NULL across both eligible & ineligible active enrollments
                if is_recent_hire and p_pos == 0:
                    # Non-NULL subsidy on waiting-period-ineligible active enrollment so domain_formula strictly diverges!
                    emp_contrib: float | None = round(monthly_prem * rng.uniform(0.55, 0.78), 2)
                elif emp_status == "active" and enr_status == "active" and (e_idx <= n_depts * 2):
                    emp_contrib = None if (p_pos == 1) else round(monthly_prem * rng.uniform(0.50, 0.78), 2)
                else:
                    emp_contrib = None if rng.random() < 0.45 else round(monthly_prem * rng.uniform(0.45, 0.80), 2)

                eff_str = eff_dt.isoformat()
                conn.execute(
                    "INSERT INTO fact_enrollments VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (enr_id, eid, pid, eff_str, enr_status, monthly_prem, emp_contrib),
                )
                enrollments.append((enr_id, eid, pid, eff_str, enr_status))

        # 7. raw_benefit_claims (~230..360 rows with duplicate claim_ids and mixed claim statuses)
        n_unique_claims = rng.randint(165, 225)
        enr_by_plan: dict[str, list[tuple[str, str, str]]] = {pid: [] for pid in plan_ids}
        for enr_id, eid, pid, _eff, _st in enrollments:
            enr_by_plan[pid].append((enr_id, eid, pid))

        claim_statuses_invalid = ("denied", "pending", "reversed")
        for cl_idx in range(1, n_unique_claims + 1):
            claim_id = f"CLM-{cl_idx:05d}"
            in_target = cl_idx <= int(n_unique_claims * 0.68)
            m_str = ym if in_target else rng.choice(other_months)
            day = rng.randint(1, 28)
            svc_date = f"{m_str}-{day:02d}"

            # Guarantee every plan has steady target-month claims
            if cl_idx <= len(plan_ids) * 8:
                pid = plan_ids[(cl_idx - 1) % len(plan_ids)]
                enr_id, eid, pid = rng.choice(enr_by_plan[pid])
            else:
                enr_id, eid, pid, _eff, _st = rng.choice(enrollments)

            if in_target and cl_idx <= len(plan_ids) * 5:
                c_status = "approved"
            elif in_target and cl_idx % 4 == 0:
                c_status = claim_statuses_invalid[(cl_idx // 4) % len(claim_statuses_invalid)]
            else:
                c_status = "approved" if rng.random() < 0.72 else rng.choice(claim_statuses_invalid)

            amt_base = rng.uniform(95.0, 2150.0)
            if pid == focus_plan:
                amt_base *= rng.uniform(1.12, 1.32)
            claim_amt = round(amt_base, 2)
            ingested_base = f"{svc_date}T07:{rng.randint(10, 50):02d}:00Z"

            conn.execute(
                """
                INSERT INTO raw_benefit_claims (
                    claim_id, enrollment_id, employee_id, plan_id,
                    service_date, claim_amount_usd, claim_status, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (claim_id, enr_id, eid, pid, svc_date, claim_amt, c_status, ingested_base),
            )

            # Inject duplicate ingestion rows (~35% of target-month approved claims + others)
            should_dup = (
                (in_target and c_status == "approved" and (cl_idx % 3 == 0 or rng.random() < 0.25))
                or (not in_target and rng.random() < 0.15)
            )
            if should_dup:
                n_dups = rng.randint(1, 2)
                for d_i in range(1, n_dups + 1):
                    if d_i == 1 and cl_idx % 9 == 0:
                        dup_ingested = ingested_base
                    else:
                        dup_ingested = f"{svc_date}T{7 + d_i * 2:02d}:{rng.randint(10, 55):02d}:00Z"
                    revised_amt = round(claim_amt * rng.uniform(0.90, 1.15), 2)
                    conn.execute(
                        """
                        INSERT INTO raw_benefit_claims (
                            claim_id, enrollment_id, employee_id, plan_id,
                            service_date, claim_amount_usd, claim_status, ingested_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (claim_id, enr_id, eid, pid, svc_date, revised_amt, c_status, dup_ingested),
                    )

        conn.commit()
        return {
            "target_ym": ym,
            "target_start": start_date,
            "target_next": next_date,
            "affected_entity_id": focus_dept,
            "dept_ids": dept_ids,
            "plan_ids": plan_ids,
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
        task_rng = random.Random(seed * 104729 + 31)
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
            report_name = f"Department Active Monthly Premiums & Verified Dependents ({ym})"
            expected_columns = ("dept_id", "verified_dependents", "active_monthly_premium_usd")
            if style == 0:
                fixed_sql = (
                    "WITH dept_premiums AS (\n"
                    "    SELECT\n"
                    "        emp.dept_id,\n"
                    "        ROUND(SUM(e.monthly_premium_usd), 2) AS active_monthly_premium_usd\n"
                    "    FROM fact_enrollments e\n"
                    "    JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "    WHERE e.enrollment_status = 'active'\n"
                    "      AND emp.employment_status = 'active'\n"
                    f"      AND e.effective_date < '{next_date}'\n"
                    "    GROUP BY emp.dept_id\n"
                    "),\n"
                    "dept_dependents AS (\n"
                    "    SELECT\n"
                    "        emp.dept_id,\n"
                    "        COUNT(dep.dependent_id) AS verified_dependents\n"
                    "    FROM dim_employees emp\n"
                    "    JOIN dim_dependents dep ON dep.employee_id = emp.employee_id\n"
                    "    WHERE emp.employment_status = 'active'\n"
                    "      AND dep.is_verified = 1\n"
                    "    GROUP BY emp.dept_id\n"
                    ")\n"
                    "SELECT\n"
                    "    p.dept_id,\n"
                    "    COALESCE(d.verified_dependents, 0) AS verified_dependents,\n"
                    "    p.active_monthly_premium_usd\n"
                    "FROM dept_premiums p\n"
                    "LEFT JOIN dept_dependents d ON d.dept_id = p.dept_id\n"
                    "ORDER BY p.active_monthly_premium_usd DESC, p.dept_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    emp.dept_id,\n"
                    "    COUNT(DISTINCT CASE WHEN dep.is_verified = 1 THEN dep.dependent_id END) AS verified_dependents,\n"
                    "    ROUND(SUM(e.monthly_premium_usd), 2) AS active_monthly_premium_usd\n"
                    "FROM fact_enrollments e\n"
                    "JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "LEFT JOIN dim_dependents dep ON dep.employee_id = emp.employee_id\n"
                    "WHERE e.enrollment_status = 'active'\n"
                    "  AND emp.employment_status = 'active'\n"
                    f"  AND e.effective_date < '{next_date}'\n"
                    "GROUP BY emp.dept_id\n"
                    "ORDER BY active_monthly_premium_usd DESC, emp.dept_id ASC;"
                )
            else:
                fixed_sql = (
                    "SELECT\n"
                    "    prem.dept_id,\n"
                    "    COALESCE(deps.verified_dependents, 0) AS verified_dependents,\n"
                    "    prem.active_monthly_premium_usd\n"
                    "FROM (\n"
                    "    SELECT\n"
                    "        emp.dept_id,\n"
                    "        ROUND(SUM(e.monthly_premium_usd), 2) AS active_monthly_premium_usd\n"
                    "    FROM fact_enrollments e\n"
                    "    INNER JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "    WHERE e.enrollment_status = 'active'\n"
                    "      AND emp.employment_status = 'active'\n"
                    f"      AND e.effective_date < '{next_date}'\n"
                    "    GROUP BY emp.dept_id\n"
                    ") prem\n"
                    "LEFT JOIN (\n"
                    "    SELECT\n"
                    "        emp.dept_id,\n"
                    "        COUNT(*) AS verified_dependents\n"
                    "    FROM dim_dependents dep\n"
                    "    INNER JOIN dim_employees emp ON emp.employee_id = dep.employee_id\n"
                    "    WHERE emp.employment_status = 'active'\n"
                    "      AND dep.is_verified = 1\n"
                    "    GROUP BY emp.dept_id\n"
                    ") deps ON deps.dept_id = prem.dept_id\n"
                    "ORDER BY prem.active_monthly_premium_usd DESC, prem.dept_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    emp.dept_id,\n"
                    "    SUM(CASE WHEN dep.is_verified = 1 THEN 1 ELSE 0 END) AS verified_dependents,\n"
                    "    ROUND(SUM(e.monthly_premium_usd), 2) AS active_monthly_premium_usd\n"
                    "FROM dim_employees emp\n"
                    "INNER JOIN fact_enrollments e ON e.employee_id = emp.employee_id\n"
                    "LEFT JOIN dim_dependents dep ON dep.employee_id = emp.employee_id\n"
                    "WHERE e.enrollment_status = 'active'\n"
                    "  AND emp.employment_status = 'active'\n"
                    f"  AND e.effective_date < '{next_date}'\n"
                    "GROUP BY emp.dept_id\n"
                    "ORDER BY active_monthly_premium_usd DESC, emp.dept_id ASC;"
                )
            complaint_title = f"Inflated department monthly benefit premiums for {ym}"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` joins `fact_enrollments`, "
                    f"`dim_employees`, and `dim_dependents` for {ym}, and HR finance noticed that "
                    "`monthly_premium_usd` totals are severely double- and triple-counted for employees "
                    "with multiple dependents."
                ),
                report_symptom_intro=(
                    f"HR finance flagged `{report_name}` for {ym}: department monthly premium totals "
                    "are far above carrier invoices, especially in teams where staff cover spouses "
                    "and children."
                ),
                symptom_only_intro=(
                    f"Benefits finance noticed our {ym} department monthly premium totals look two to "
                    "three times higher than actual payroll deductions whenever employees have "
                    "multiple family members on file. Please deliver the accurate department active "
                    f"monthly premiums alongside verified dependent counts for {ym}."
                ),
                output_spec_detailed=(
                    "Columns `(dept_id, verified_dependents, active_monthly_premium_usd)` rounded to "
                    "2 decimal places, ordered by `active_monthly_premium_usd DESC, dept_id ASC`."
                ),
                output_spec_business=(
                    "3 columns in order: (1) department identifier, (2) verified dependent count for "
                    "active staff, (3) active monthly premium total in USD rounded to 2 decimal places; "
                    "ordered descending by column 3, then ascending by column 1."
                ),
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `dept_id` and `key_metric_value` to row 1's "
                    "`active_monthly_premium_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's department identifier (column 1) and "
                    "`key_metric_value` to its active monthly premium total (column 3)."
                ),
            )

        elif bug_class == "status_leak":
            report_name = f"Active Department Monthly Benefits Spend ({ym})"
            expected_columns = ("dept_id", "active_enrollments", "active_monthly_premium_usd")
            if style == 0:
                fixed_sql = (
                    "SELECT\n"
                    "    emp.dept_id,\n"
                    "    COUNT(e.enrollment_id) AS active_enrollments,\n"
                    "    ROUND(SUM(e.monthly_premium_usd), 2) AS active_monthly_premium_usd\n"
                    "FROM fact_enrollments e\n"
                    "JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "WHERE e.enrollment_status = 'active'\n"
                    "  AND emp.employment_status = 'active'\n"
                    f"  AND e.effective_date < '{next_date}'\n"
                    "GROUP BY emp.dept_id\n"
                    "ORDER BY active_monthly_premium_usd DESC, emp.dept_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    emp.dept_id,\n"
                    "    COUNT(e.enrollment_id) AS active_enrollments,\n"
                    "    ROUND(SUM(e.monthly_premium_usd), 2) AS active_monthly_premium_usd\n"
                    "FROM fact_enrollments e\n"
                    "JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "WHERE e.enrollment_status != 'pending'\n"
                    f"  AND e.effective_date < '{next_date}'\n"
                    "GROUP BY emp.dept_id\n"
                    "ORDER BY active_monthly_premium_usd DESC, emp.dept_id ASC;"
                )
            else:
                fixed_sql = (
                    "WITH active_enr AS (\n"
                    "    SELECT\n"
                    "        emp.dept_id,\n"
                    "        e.enrollment_id,\n"
                    "        e.monthly_premium_usd\n"
                    "    FROM fact_enrollments e\n"
                    "    INNER JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "    WHERE e.enrollment_status = 'active'\n"
                    "      AND emp.employment_status = 'active'\n"
                    f"      AND e.effective_date < '{next_date}'\n"
                    ")\n"
                    "SELECT\n"
                    "    dept_id,\n"
                    "    COUNT(enrollment_id) AS active_enrollments,\n"
                    "    ROUND(SUM(monthly_premium_usd), 2) AS active_monthly_premium_usd\n"
                    "FROM active_enr\n"
                    "GROUP BY dept_id\n"
                    "ORDER BY active_monthly_premium_usd DESC, dept_id ASC;"
                )
                broken_sql = (
                    "WITH active_enr AS (\n"
                    "    SELECT\n"
                    "        emp.dept_id,\n"
                    "        e.enrollment_id,\n"
                    "        e.monthly_premium_usd\n"
                    "    FROM fact_enrollments e\n"
                    "    INNER JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "    WHERE e.enrollment_status IN ('active', 'waived')\n"
                    f"      AND e.effective_date < '{next_date}'\n"
                    ")\n"
                    "SELECT\n"
                    "    dept_id,\n"
                    "    COUNT(enrollment_id) AS active_enrollments,\n"
                    "    ROUND(SUM(monthly_premium_usd), 2) AS active_monthly_premium_usd\n"
                    "FROM active_enr\n"
                    "GROUP BY dept_id\n"
                    "ORDER BY active_monthly_premium_usd DESC, dept_id ASC;"
                )
            complaint_title = f"Inactive enrollments leaking into {ym} active benefits spend"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` sums `monthly_premium_usd` "
                    f"from `fact_enrollments` and `dim_employees` for {ym}, but non-active "
                    "`enrollment_status` or `employment_status` records are leaking into the totals."
                ),
                report_symptom_intro=(
                    f"People finance flagged `{report_name}` for {ym}: active monthly benefits spend "
                    "is overstated because waived coverage and former employees are still being counted."
                ),
                symptom_only_intro=(
                    f"Our {ym} active monthly benefits spend by department is higher than the payroll "
                    "benefit ledger—auditors spotted departed workers and declined benefit elections "
                    f"still showing up in the totals. Please provide the clean {ym} active department "
                    "benefits spend."
                ),
                output_spec_detailed=(
                    "Columns `(dept_id, active_enrollments, active_monthly_premium_usd)` rounded to "
                    "2 decimal places, ordered by `active_monthly_premium_usd DESC, dept_id ASC`."
                ),
                output_spec_business=(
                    "3 columns in order: (1) department identifier, (2) qualifying active enrollment "
                    "count, (3) active monthly benefits spend in USD rounded to 2 decimal places; "
                    "ordered descending by column 3, then ascending by column 1."
                ),
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `dept_id` and `key_metric_value` to row 1's "
                    "`active_monthly_premium_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's department identifier (column 1) and "
                    "`key_metric_value` to its active monthly benefits spend (column 3)."
                ),
            )

        elif bug_class == "null_propagation":
            report_name = f"Employee Monthly Out-of-Pocket Benefits Cost ({ym})"
            expected_columns = ("dept_id", "active_enrollments", "employee_oop_usd")
            if style == 0:
                fixed_sql = (
                    "SELECT\n"
                    "    emp.dept_id,\n"
                    "    COUNT(e.enrollment_id) AS active_enrollments,\n"
                    "    ROUND(SUM(e.monthly_premium_usd - COALESCE(e.employer_contribution_usd, 0.0)), 2) AS employee_oop_usd\n"
                    "FROM fact_enrollments e\n"
                    "JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "WHERE e.enrollment_status = 'active'\n"
                    "  AND emp.employment_status = 'active'\n"
                    f"  AND e.effective_date < '{next_date}'\n"
                    "GROUP BY emp.dept_id\n"
                    "ORDER BY employee_oop_usd DESC, emp.dept_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    emp.dept_id,\n"
                    "    COUNT(e.enrollment_id) AS active_enrollments,\n"
                    "    ROUND(SUM(e.monthly_premium_usd - e.employer_contribution_usd), 2) AS employee_oop_usd\n"
                    "FROM fact_enrollments e\n"
                    "JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "WHERE e.enrollment_status = 'active'\n"
                    "  AND emp.employment_status = 'active'\n"
                    f"  AND e.effective_date < '{next_date}'\n"
                    "GROUP BY emp.dept_id\n"
                    "ORDER BY employee_oop_usd DESC, emp.dept_id ASC;"
                )
            else:
                fixed_sql = (
                    "WITH enr_oop AS (\n"
                    "    SELECT\n"
                    "        emp.dept_id,\n"
                    "        e.enrollment_id,\n"
                    "        e.monthly_premium_usd - COALESCE(e.employer_contribution_usd, 0.0) AS oop_usd\n"
                    "    FROM fact_enrollments e\n"
                    "    INNER JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "    WHERE e.enrollment_status = 'active'\n"
                    "      AND emp.employment_status = 'active'\n"
                    f"      AND e.effective_date < '{next_date}'\n"
                    ")\n"
                    "SELECT\n"
                    "    dept_id,\n"
                    "    COUNT(enrollment_id) AS active_enrollments,\n"
                    "    ROUND(SUM(oop_usd), 2) AS employee_oop_usd\n"
                    "FROM enr_oop\n"
                    "GROUP BY dept_id\n"
                    "ORDER BY employee_oop_usd DESC, dept_id ASC;"
                )
                broken_sql = (
                    "WITH enr_oop AS (\n"
                    "    SELECT\n"
                    "        emp.dept_id,\n"
                    "        e.enrollment_id,\n"
                    "        e.monthly_premium_usd - e.employer_contribution_usd AS oop_usd\n"
                    "    FROM fact_enrollments e\n"
                    "    INNER JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "    WHERE e.enrollment_status = 'active'\n"
                    "      AND emp.employment_status = 'active'\n"
                    f"      AND e.effective_date < '{next_date}'\n"
                    ")\n"
                    "SELECT\n"
                    "    dept_id,\n"
                    "    COUNT(enrollment_id) AS active_enrollments,\n"
                    "    ROUND(SUM(oop_usd), 2) AS employee_oop_usd\n"
                    "FROM enr_oop\n"
                    "GROUP BY dept_id\n"
                    "ORDER BY employee_oop_usd DESC, dept_id ASC;"
                )
            complaint_title = f"Understated employee out-of-pocket premiums for {ym}"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` calculates employee "
                    f"out-of-pocket cost from `fact_enrollments` (`monthly_premium_usd` minus "
                    f"`employer_contribution_usd`) for {ym}, but unsubsidized plans with missing "
                    "employer contribution values are silently dropped from the totals."
                ),
                report_symptom_intro=(
                    f"Payroll flagged `{report_name}` for {ym}: employee out-of-pocket deductions "
                    "are far lower than expected because voluntary unsubsidized plan elections seem "
                    "to vanish from the dollar totals."
                ),
                symptom_only_intro=(
                    f"For {ym}, our department employee out-of-pocket benefits cost report is much "
                    "lower than actual payroll withholdings—employees enrolled in voluntary plans "
                    "with no company subsidy are missing from the summed dollar amount. Please "
                    f"produce the accurate {ym} employee out-of-pocket benefits cost by department."
                ),
                output_spec_detailed=(
                    "Columns `(dept_id, active_enrollments, employee_oop_usd)` rounded to 2 decimal "
                    "places, ordered by `employee_oop_usd DESC, dept_id ASC`."
                ),
                output_spec_business=(
                    "3 columns in order: (1) department identifier, (2) active enrollment count, "
                    "(3) employee monthly out-of-pocket cost in USD rounded to 2 decimal places; "
                    "ordered descending by column 3, then ascending by column 1."
                ),
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `dept_id` and `key_metric_value` to row 1's "
                    "`employee_oop_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's department identifier (column 1) and "
                    "`key_metric_value` to its employee out-of-pocket cost (column 3)."
                ),
            )

        elif bug_class == "duplicate_ingestion":
            report_name = f"Monthly Approved Benefit Claims by Plan ({ym})"
            expected_columns = ("plan_id", "approved_claims", "approved_claim_amount_usd")
            if style == 0:
                fixed_sql = (
                    "WITH ranked_claims AS (\n"
                    "    SELECT\n"
                    "        claim_id,\n"
                    "        plan_id,\n"
                    "        service_date,\n"
                    "        claim_amount_usd,\n"
                    "        claim_status,\n"
                    "        ROW_NUMBER() OVER (\n"
                    "            PARTITION BY claim_id\n"
                    "            ORDER BY ingested_at DESC, claim_seq DESC\n"
                    "        ) AS rn\n"
                    "    FROM raw_benefit_claims\n"
                    ")\n"
                    "SELECT\n"
                    "    plan_id,\n"
                    "    COUNT(*) AS approved_claims,\n"
                    "    ROUND(SUM(claim_amount_usd), 2) AS approved_claim_amount_usd\n"
                    "FROM ranked_claims\n"
                    "WHERE rn = 1\n"
                    "  AND claim_status = 'approved'\n"
                    f"  AND service_date >= '{start_date}'\n"
                    f"  AND service_date < '{next_date}'\n"
                    "GROUP BY plan_id\n"
                    "ORDER BY approved_claim_amount_usd DESC, plan_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    plan_id,\n"
                    "    COUNT(*) AS approved_claims,\n"
                    "    ROUND(SUM(claim_amount_usd), 2) AS approved_claim_amount_usd\n"
                    "FROM raw_benefit_claims\n"
                    "WHERE claim_status = 'approved'\n"
                    f"  AND service_date >= '{start_date}'\n"
                    f"  AND service_date < '{next_date}'\n"
                    "GROUP BY plan_id\n"
                    "ORDER BY approved_claim_amount_usd DESC, plan_id ASC;"
                )
            else:
                fixed_sql = (
                    "SELECT\n"
                    "    dedup.plan_id,\n"
                    "    COUNT(*) AS approved_claims,\n"
                    "    ROUND(SUM(dedup.claim_amount_usd), 2) AS approved_claim_amount_usd\n"
                    "FROM (\n"
                    "    SELECT\n"
                    "        plan_id,\n"
                    "        service_date,\n"
                    "        claim_amount_usd,\n"
                    "        claim_status,\n"
                    "        ROW_NUMBER() OVER (\n"
                    "            PARTITION BY claim_id\n"
                    "            ORDER BY ingested_at DESC, claim_seq DESC\n"
                    "        ) AS rn\n"
                    "    FROM raw_benefit_claims\n"
                    ") dedup\n"
                    "WHERE dedup.rn = 1\n"
                    "  AND dedup.claim_status = 'approved'\n"
                    f"  AND dedup.service_date >= '{start_date}'\n"
                    f"  AND dedup.service_date < '{next_date}'\n"
                    "GROUP BY dedup.plan_id\n"
                    "ORDER BY approved_claim_amount_usd DESC, dedup.plan_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    rc.plan_id,\n"
                    "    COUNT(rc.claim_id) AS approved_claims,\n"
                    "    ROUND(SUM(rc.claim_amount_usd), 2) AS approved_claim_amount_usd\n"
                    "FROM raw_benefit_claims rc\n"
                    "WHERE rc.claim_status = 'approved'\n"
                    f"  AND rc.service_date >= '{start_date}'\n"
                    f"  AND rc.service_date < '{next_date}'\n"
                    "GROUP BY rc.plan_id\n"
                    "ORDER BY approved_claim_amount_usd DESC, rc.plan_id ASC;"
                )
            complaint_title = f"Duplicate carrier feed rows inflating {ym} approved claims"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` sums `claim_amount_usd` "
                    f"from `raw_benefit_claims` for {ym}, but benefits accounting reports overstated "
                    "totals after multiple carrier file loads re-sent the same `claim_id` records."
                ),
                report_symptom_intro=(
                    f"Benefits accounting flagged `{report_name}` for {ym}: approved claim counts and "
                    "payouts are noticeably higher than the carrier settlement statement after "
                    "repeated claim file transmissions."
                ),
                symptom_only_intro=(
                    f"Our {ym} approved benefit claims total by plan is coming in higher than the "
                    "insurance carrier's monthly settlement—some claims appear to have been loaded "
                    f"more than once with updated amounts. Please produce the accurate {ym} approved "
                    "claims breakdown by plan."
                ),
                output_spec_detailed=(
                    "Columns `(plan_id, approved_claims, approved_claim_amount_usd)` rounded to "
                    "2 decimal places, ordered by `approved_claim_amount_usd DESC, plan_id ASC`."
                ),
                output_spec_business=(
                    "3 columns in order: (1) benefit plan identifier, (2) deduplicated approved claim "
                    "count, (3) approved claim amount in USD rounded to 2 decimal places; ordered "
                    "descending by column 3, then ascending by column 1."
                ),
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `plan_id` and `key_metric_value` to row 1's "
                    "`approved_claim_amount_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's benefit plan identifier (column 1) and "
                    "`key_metric_value` to its approved claim amount (column 3)."
                ),
            )

        elif bug_class == "historical_vs_current":
            report_name = f"Historical Period Plan-Rate Cost by Plan ({ym})"
            expected_columns = ("plan_id", "active_enrollments", "period_plan_cost_usd")
            if style == 0:
                fixed_sql = (
                    "SELECT\n"
                    "    e.plan_id,\n"
                    "    COUNT(e.enrollment_id) AS active_enrollments,\n"
                    "    ROUND(SUM(r.period_monthly_premium), 2) AS period_plan_cost_usd\n"
                    "FROM fact_enrollments e\n"
                    "JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    f"JOIN dim_plan_year_rates r ON r.plan_id = e.plan_id AND r.effective_month = '{ym}'\n"
                    "WHERE e.enrollment_status = 'active'\n"
                    "  AND emp.employment_status = 'active'\n"
                    f"  AND e.effective_date < '{next_date}'\n"
                    "GROUP BY e.plan_id\n"
                    "ORDER BY period_plan_cost_usd DESC, e.plan_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    e.plan_id,\n"
                    "    COUNT(e.enrollment_id) AS active_enrollments,\n"
                    "    ROUND(SUM(p.current_monthly_premium), 2) AS period_plan_cost_usd\n"
                    "FROM fact_enrollments e\n"
                    "JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "JOIN dim_benefit_plans p ON p.plan_id = e.plan_id\n"
                    "WHERE e.enrollment_status = 'active'\n"
                    "  AND emp.employment_status = 'active'\n"
                    f"  AND e.effective_date < '{next_date}'\n"
                    "GROUP BY e.plan_id\n"
                    "ORDER BY period_plan_cost_usd DESC, e.plan_id ASC;"
                )
            else:
                fixed_sql = (
                    "WITH active_enr AS (\n"
                    "    SELECT e.enrollment_id, e.plan_id\n"
                    "    FROM fact_enrollments e\n"
                    "    INNER JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "    WHERE e.enrollment_status = 'active'\n"
                    "      AND emp.employment_status = 'active'\n"
                    f"      AND e.effective_date < '{next_date}'\n"
                    ")\n"
                    "SELECT\n"
                    "    a.plan_id,\n"
                    "    COUNT(a.enrollment_id) AS active_enrollments,\n"
                    "    ROUND(SUM(r.period_monthly_premium), 2) AS period_plan_cost_usd\n"
                    "FROM active_enr a\n"
                    "INNER JOIN dim_plan_year_rates r\n"
                    f"  ON r.plan_id = a.plan_id AND r.effective_month = '{ym}'\n"
                    "GROUP BY a.plan_id\n"
                    "ORDER BY period_plan_cost_usd DESC, a.plan_id ASC;"
                )
                broken_sql = (
                    "WITH active_enr AS (\n"
                    "    SELECT e.enrollment_id, e.plan_id\n"
                    "    FROM fact_enrollments e\n"
                    "    INNER JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "    WHERE e.enrollment_status = 'active'\n"
                    "      AND emp.employment_status = 'active'\n"
                    f"      AND e.effective_date < '{next_date}'\n"
                    ")\n"
                    "SELECT\n"
                    "    a.plan_id,\n"
                    "    COUNT(a.enrollment_id) AS active_enrollments,\n"
                    "    ROUND(SUM(p.current_monthly_premium), 2) AS period_plan_cost_usd\n"
                    "FROM active_enr a\n"
                    "INNER JOIN dim_benefit_plans p ON p.plan_id = a.plan_id\n"
                    "GROUP BY a.plan_id\n"
                    "ORDER BY period_plan_cost_usd DESC, a.plan_id ASC;"
                )
            complaint_title = f"Historical {ym} plan-rate costs shifted after renewal increase"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` values active enrollments "
                    f"using `dim_benefit_plans.current_monthly_premium` instead of the historical "
                    f"`dim_plan_year_rates` schedule for {ym}, causing prior-period totals to drift "
                    "after the latest carrier renewal."
                ),
                report_symptom_intro=(
                    f"Benefits finance flagged `{report_name}` for {ym}: historical monthly plan costs "
                    "jumped retroactively after new renewal premiums were loaded into the plan catalog."
                ),
                symptom_only_intro=(
                    f"After this year's carrier rate hike was entered, our historical {ym} plan-rate "
                    "cost report suddenly went up even though enrollment counts did not change. "
                    f"Please produce the accurate {ym} historical period plan-rate cost by plan."
                ),
                output_spec_detailed=(
                    "Columns `(plan_id, active_enrollments, period_plan_cost_usd)` rounded to "
                    "2 decimal places, ordered by `period_plan_cost_usd DESC, plan_id ASC`."
                ),
                output_spec_business=(
                    "3 columns in order: (1) benefit plan identifier, (2) active enrollment count, "
                    "(3) historical period plan-rate cost in USD rounded to 2 decimal places; "
                    "ordered descending by column 3, then ascending by column 1."
                ),
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `plan_id` and `key_metric_value` to row 1's "
                    "`period_plan_cost_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's benefit plan identifier (column 1) and "
                    "`key_metric_value` to its historical period plan cost (column 3)."
                ),
            )

        elif bug_class == "domain_formula":
            report_name = f"Waiting-Period-Eligible Employer Subsidy ({ym})"
            expected_columns = ("dept_id", "eligible_enrollments", "eligible_subsidy_usd")
            if style == 0:
                fixed_sql = (
                    "SELECT\n"
                    "    emp.dept_id,\n"
                    "    COUNT(e.enrollment_id) AS eligible_enrollments,\n"
                    "    ROUND(SUM(COALESCE(e.employer_contribution_usd, 0.0)), 2) AS eligible_subsidy_usd\n"
                    "FROM fact_enrollments e\n"
                    "JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "WHERE e.enrollment_status = 'active'\n"
                    "  AND emp.employment_status = 'active'\n"
                    f"  AND e.effective_date < '{next_date}'\n"
                    "  AND julianday(e.effective_date) - julianday(emp.hire_date) >= 30\n"
                    "GROUP BY emp.dept_id\n"
                    "ORDER BY eligible_subsidy_usd DESC, emp.dept_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    emp.dept_id,\n"
                    "    COUNT(e.enrollment_id) AS eligible_enrollments,\n"
                    "    ROUND(SUM(COALESCE(e.employer_contribution_usd, 0.0)), 2) AS eligible_subsidy_usd\n"
                    "FROM fact_enrollments e\n"
                    "JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "WHERE e.enrollment_status = 'active'\n"
                    "  AND emp.employment_status = 'active'\n"
                    f"  AND e.effective_date < '{next_date}'\n"
                    "GROUP BY emp.dept_id\n"
                    "ORDER BY eligible_subsidy_usd DESC, emp.dept_id ASC;"
                )
            else:
                fixed_sql = (
                    "WITH eligible_enr AS (\n"
                    "    SELECT\n"
                    "        emp.dept_id,\n"
                    "        e.enrollment_id,\n"
                    "        COALESCE(e.employer_contribution_usd, 0.0) AS subsidy_usd\n"
                    "    FROM fact_enrollments e\n"
                    "    INNER JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "    WHERE e.enrollment_status = 'active'\n"
                    "      AND emp.employment_status = 'active'\n"
                    f"      AND e.effective_date < '{next_date}'\n"
                    "      AND e.effective_date >= date(emp.hire_date, '+30 days')\n"
                    ")\n"
                    "SELECT\n"
                    "    dept_id,\n"
                    "    COUNT(enrollment_id) AS eligible_enrollments,\n"
                    "    ROUND(SUM(subsidy_usd), 2) AS eligible_subsidy_usd\n"
                    "FROM eligible_enr\n"
                    "GROUP BY dept_id\n"
                    "ORDER BY eligible_subsidy_usd DESC, dept_id ASC;"
                )
                broken_sql = (
                    "WITH eligible_enr AS (\n"
                    "    SELECT\n"
                    "        emp.dept_id,\n"
                    "        e.enrollment_id,\n"
                    "        COALESCE(e.employer_contribution_usd, 0.0) AS subsidy_usd\n"
                    "    FROM fact_enrollments e\n"
                    "    INNER JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "    WHERE e.enrollment_status = 'active'\n"
                    "      AND emp.employment_status = 'active'\n"
                    f"      AND e.effective_date < '{next_date}'\n"
                    "      AND julianday(e.effective_date) - julianday(emp.hire_date) >= 0\n"
                    ")\n"
                    "SELECT\n"
                    "    dept_id,\n"
                    "    COUNT(enrollment_id) AS eligible_enrollments,\n"
                    "    ROUND(SUM(subsidy_usd), 2) AS eligible_subsidy_usd\n"
                    "FROM eligible_enr\n"
                    "GROUP BY dept_id\n"
                    "ORDER BY eligible_subsidy_usd DESC, dept_id ASC;"
                )
            complaint_title = f"New-hire eligibility policy violated in {ym} employer subsidy report"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` sums "
                    f"`employer_contribution_usd` from `fact_enrollments` and `dim_employees` for {ym}, "
                    "but HR compliance says newly hired employees who have not met the corporate "
                    "eligibility policy are being included."
                ),
                report_symptom_intro=(
                    f"HR compliance flagged `{report_name}` for {ym}: employer subsidy totals include "
                    "recent hires who do not yet satisfy corporate subsidy eligibility rules."
                ),
                symptom_only_intro=(
                    f"Our {ym} department employer benefits subsidy report is paying out more than "
                    "allowed under HR policy because brand-new hires are being counted before they "
                    f"become subsidy-eligible. Please produce the policy-compliant {ym} eligible "
                    "employer subsidy per department."
                ),
                output_spec_detailed=(
                    "Columns `(dept_id, eligible_enrollments, eligible_subsidy_usd)` rounded to "
                    "2 decimal places, ordered by `eligible_subsidy_usd DESC, dept_id ASC`."
                ),
                output_spec_business=(
                    "3 columns in order: (1) department identifier, (2) policy-eligible active "
                    "enrollment count, (3) eligible employer subsidy in USD rounded to 2 decimal "
                    "places; ordered descending by column 3, then ascending by column 1."
                ),
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `dept_id` and `key_metric_value` to row 1's "
                    "`eligible_subsidy_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's department identifier (column 1) and "
                    "`key_metric_value` to its eligible employer subsidy (column 3)."
                ),
            )

        elif bug_class == "non_sargable_date":
            report_name = f"Monthly Raw Benefit Claims Volume ({ym})"
            expected_columns = ("plan_id", "raw_claim_rows", "raw_claim_amount_usd")
            require_index_plan = True
            index_table_hint = "raw_benefit_claims"
            index_name_hint = "idx_raw_benefit_claims_date"
            if style == 0:
                fixed_sql = (
                    "SELECT\n"
                    "    plan_id,\n"
                    "    COUNT(*) AS raw_claim_rows,\n"
                    "    ROUND(SUM(claim_amount_usd), 2) AS raw_claim_amount_usd\n"
                    "FROM raw_benefit_claims\n"
                    f"WHERE service_date >= '{start_date}'\n"
                    f"  AND service_date < '{next_date}'\n"
                    "GROUP BY plan_id\n"
                    "ORDER BY raw_claim_amount_usd DESC, plan_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    plan_id,\n"
                    "    COUNT(*) AS raw_claim_rows,\n"
                    "    ROUND(SUM(claim_amount_usd), 2) AS raw_claim_amount_usd\n"
                    "FROM raw_benefit_claims\n"
                    f"WHERE strftime('%Y-%m', service_date) = '{ym}'\n"
                    "GROUP BY plan_id\n"
                    "ORDER BY raw_claim_amount_usd DESC, plan_id ASC;"
                )
            else:
                fixed_sql = (
                    "SELECT\n"
                    "    rc.plan_id,\n"
                    "    COUNT(rc.claim_seq) AS raw_claim_rows,\n"
                    "    ROUND(SUM(rc.claim_amount_usd), 2) AS raw_claim_amount_usd\n"
                    "FROM raw_benefit_claims rc\n"
                    f"WHERE rc.service_date >= '{start_date}'\n"
                    f"  AND rc.service_date < '{next_date}'\n"
                    "GROUP BY rc.plan_id\n"
                    "ORDER BY raw_claim_amount_usd DESC, rc.plan_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    rc.plan_id,\n"
                    "    COUNT(rc.claim_seq) AS raw_claim_rows,\n"
                    "    ROUND(SUM(rc.claim_amount_usd), 2) AS raw_claim_amount_usd\n"
                    "FROM raw_benefit_claims rc\n"
                    f"WHERE substr(rc.service_date, 1, 7) = '{ym}'\n"
                    "GROUP BY rc.plan_id\n"
                    "ORDER BY raw_claim_amount_usd DESC, rc.plan_id ASC;"
                )
            complaint_title = f"Full table scan SLA violation on {ym} benefit claims query"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=False,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` returns the expected "
                    f"results for {ym}, but DBA monitoring flagged a full table scan on "
                    "`raw_benefit_claims` because the filter on `service_date` defeats the index."
                ),
                report_symptom_intro=(
                    f"Database operations flagged `{report_name}` for {ym}: the query in "
                    "`queries/failing_query.sql` performs a full table scan instead of an index "
                    "search on the service date column while returning the exact same rows."
                ),
                symptom_only_intro=(
                    f"Our {ym} raw claims volume query in `queries/failing_query.sql` is breaching "
                    "latency SLAs because its date filter prevents SQLite from using the date index. "
                    "Rewrite the query so `EXPLAIN QUERY PLAN` uses an index search with zero table "
                    "scans while returning the exact same results."
                ),
                output_spec_detailed=(
                    "Preserve exact columns `(plan_id, raw_claim_rows, raw_claim_amount_usd)` and "
                    "ordering `raw_claim_amount_usd DESC, plan_id ASC`."
                ),
                output_spec_business=(
                    "Preserve the exact same 3 columns and values in order: (1) benefit plan "
                    "identifier, (2) raw claim row count, (3) total raw claim amount in USD rounded "
                    "to 2 decimal places; ordered descending by column 3, then ascending by column 1."
                ),
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `plan_id` and `key_metric_value` to row 1's "
                    "`raw_claim_amount_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's benefit plan identifier (column 1) and "
                    "`key_metric_value` to its raw claim amount (column 3)."
                ),
                extra_constraint=(
                    "`EXPLAIN QUERY PLAN` must perform an index `SEARCH` with zero full-table `SCAN` steps."
                ),
            )

        elif bug_class == "cross_table_reconciliation":
            report_name = f"Department Coverage Cap vs. Approved Claims Reconciliation ({ym})"
            expected_columns = (
                "dept_id",
                "total_coverage_cap_usd",
                "approved_claims_usd",
                "remaining_coverage_usd",
            )
            if style == 0:
                fixed_sql = (
                    "WITH dept_caps AS (\n"
                    "    SELECT\n"
                    "        emp.dept_id,\n"
                    "        ROUND(SUM(p.annual_coverage_cap), 2) AS total_coverage_cap_usd\n"
                    "    FROM fact_enrollments e\n"
                    "    JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "    JOIN dim_benefit_plans p ON p.plan_id = e.plan_id\n"
                    "    WHERE e.enrollment_status = 'active'\n"
                    "      AND emp.employment_status = 'active'\n"
                    f"      AND e.effective_date < '{next_date}'\n"
                    "    GROUP BY emp.dept_id\n"
                    "),\n"
                    "dedup_claims AS (\n"
                    "    SELECT\n"
                    "        claim_id,\n"
                    "        employee_id,\n"
                    "        service_date,\n"
                    "        claim_amount_usd,\n"
                    "        claim_status,\n"
                    "        ROW_NUMBER() OVER (\n"
                    "            PARTITION BY claim_id\n"
                    "            ORDER BY ingested_at DESC, claim_seq DESC\n"
                    "        ) AS rn\n"
                    "    FROM raw_benefit_claims\n"
                    "),\n"
                    "dept_claims AS (\n"
                    "    SELECT\n"
                    "        emp.dept_id,\n"
                    "        ROUND(SUM(c.claim_amount_usd), 2) AS approved_claims_usd\n"
                    "    FROM dedup_claims c\n"
                    "    JOIN dim_employees emp ON emp.employee_id = c.employee_id\n"
                    "    WHERE c.rn = 1\n"
                    "      AND c.claim_status = 'approved'\n"
                    f"      AND c.service_date >= '{start_date}'\n"
                    f"      AND c.service_date < '{next_date}'\n"
                    "    GROUP BY emp.dept_id\n"
                    ")\n"
                    "SELECT\n"
                    "    dc.dept_id,\n"
                    "    dc.total_coverage_cap_usd,\n"
                    "    COALESCE(cl.approved_claims_usd, 0.0) AS approved_claims_usd,\n"
                    "    ROUND(dc.total_coverage_cap_usd - COALESCE(cl.approved_claims_usd, 0.0), 2) AS remaining_coverage_usd\n"
                    "FROM dept_caps dc\n"
                    "LEFT JOIN dept_claims cl ON cl.dept_id = dc.dept_id\n"
                    "WHERE dc.total_coverage_cap_usd > 0\n"
                    "ORDER BY remaining_coverage_usd DESC, dc.dept_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    emp.dept_id,\n"
                    "    ROUND(SUM(p.annual_coverage_cap), 2) AS total_coverage_cap_usd,\n"
                    "    ROUND(COALESCE(SUM(rc.claim_amount_usd), 0.0), 2) AS approved_claims_usd,\n"
                    "    ROUND(SUM(p.annual_coverage_cap) - COALESCE(SUM(rc.claim_amount_usd), 0.0), 2) AS remaining_coverage_usd\n"
                    "FROM fact_enrollments e\n"
                    "JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "JOIN dim_benefit_plans p ON p.plan_id = e.plan_id\n"
                    "LEFT JOIN raw_benefit_claims rc\n"
                    f"  ON rc.enrollment_id = e.enrollment_id AND rc.service_date >= '{start_date}' AND rc.service_date < '{next_date}'\n"
                    "WHERE e.enrollment_status = 'active'\n"
                    f"  AND e.effective_date < '{next_date}'\n"
                    "GROUP BY emp.dept_id\n"
                    "ORDER BY remaining_coverage_usd DESC, emp.dept_id ASC;"
                )
            else:
                fixed_sql = (
                    "WITH dept_caps AS (\n"
                    "    SELECT\n"
                    "        emp.dept_id,\n"
                    "        ROUND(SUM(p.annual_coverage_cap), 2) AS total_coverage_cap_usd\n"
                    "    FROM fact_enrollments e\n"
                    "    INNER JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "    INNER JOIN dim_benefit_plans p ON p.plan_id = e.plan_id\n"
                    "    WHERE e.enrollment_status = 'active'\n"
                    "      AND emp.employment_status = 'active'\n"
                    f"      AND e.effective_date < '{next_date}'\n"
                    "    GROUP BY emp.dept_id\n"
                    "),\n"
                    "dept_claims AS (\n"
                    "    SELECT\n"
                    "        emp.dept_id,\n"
                    "        ROUND(SUM(dedup.claim_amount_usd), 2) AS approved_claims_usd\n"
                    "    FROM (\n"
                    "        SELECT\n"
                    "            employee_id,\n"
                    "            service_date,\n"
                    "            claim_amount_usd,\n"
                    "            claim_status,\n"
                    "            ROW_NUMBER() OVER (PARTITION BY claim_id ORDER BY ingested_at DESC, claim_seq DESC) AS rn\n"
                    "        FROM raw_benefit_claims\n"
                    "    ) dedup\n"
                    "    INNER JOIN dim_employees emp ON emp.employee_id = dedup.employee_id\n"
                    "    WHERE dedup.rn = 1\n"
                    "      AND dedup.claim_status = 'approved'\n"
                    f"      AND dedup.service_date >= '{start_date}'\n"
                    f"      AND dedup.service_date < '{next_date}'\n"
                    "    GROUP BY emp.dept_id\n"
                    ")\n"
                    "SELECT\n"
                    "    d.dept_id,\n"
                    "    dc.total_coverage_cap_usd,\n"
                    "    COALESCE(cl.approved_claims_usd, 0.0) AS approved_claims_usd,\n"
                    "    ROUND(dc.total_coverage_cap_usd - COALESCE(cl.approved_claims_usd, 0.0), 2) AS remaining_coverage_usd\n"
                    "FROM dim_departments d\n"
                    "INNER JOIN dept_caps dc ON dc.dept_id = d.dept_id\n"
                    "LEFT JOIN dept_claims cl ON cl.dept_id = d.dept_id\n"
                    "WHERE dc.total_coverage_cap_usd > 0\n"
                    "ORDER BY remaining_coverage_usd DESC, d.dept_id ASC;"
                )
                broken_sql = (
                    "WITH dept_caps AS (\n"
                    "    SELECT\n"
                    "        emp.dept_id,\n"
                    "        ROUND(SUM(p.annual_coverage_cap), 2) AS total_coverage_cap_usd\n"
                    "    FROM fact_enrollments e\n"
                    "    INNER JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "    INNER JOIN dim_benefit_plans p ON p.plan_id = e.plan_id\n"
                    "    WHERE e.enrollment_status = 'active'\n"
                    f"      AND e.effective_date < '{next_date}'\n"
                    "    GROUP BY emp.dept_id\n"
                    "),\n"
                    "dept_claims AS (\n"
                    "    SELECT\n"
                    "        emp.dept_id,\n"
                    "        ROUND(SUM(rc.claim_amount_usd), 2) AS approved_claims_usd\n"
                    "    FROM raw_benefit_claims rc\n"
                    "    INNER JOIN dim_employees emp ON emp.employee_id = rc.employee_id\n"
                    f"    WHERE rc.service_date >= '{start_date}'\n"
                    f"      AND rc.service_date < '{next_date}'\n"
                    "    GROUP BY emp.dept_id\n"
                    ")\n"
                    "SELECT\n"
                    "    d.dept_id,\n"
                    "    dc.total_coverage_cap_usd,\n"
                    "    COALESCE(cl.approved_claims_usd, 0.0) AS approved_claims_usd,\n"
                    "    ROUND(dc.total_coverage_cap_usd - COALESCE(cl.approved_claims_usd, 0.0), 2) AS remaining_coverage_usd\n"
                    "FROM dim_departments d\n"
                    "INNER JOIN dept_caps dc ON dc.dept_id = d.dept_id\n"
                    "LEFT JOIN dept_claims cl ON cl.dept_id = d.dept_id\n"
                    "WHERE dc.total_coverage_cap_usd > 0\n"
                    "ORDER BY remaining_coverage_usd DESC, d.dept_id ASC;"
                )
            complaint_title = f"Coverage cap vs. approved claims reconciliation mismatch for {ym}"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=greenfield,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` reconciles active "
                    "enrollment coverage caps (`fact_enrollments`, `dim_benefit_plans.annual_coverage_cap`) "
                    f"against `raw_benefit_claims` per department for {ym}, but the resulting "
                    "`remaining_coverage_usd` numbers are badly distorted."
                ),
                report_symptom_intro=(
                    f"Benefits risk management flagged `{report_name}` for {ym}: department coverage "
                    "caps, approved claim totals, and remaining coverage fail to reconcile under the "
                    "official benefits rules."
                ),
                symptom_only_intro=(
                    f"Our {ym} department remaining-coverage reconciliation does not tie out—both "
                    "coverage caps and claim payouts appear inflated by inactive records and duplicate "
                    f"or unapproved claims. Please deliver the accurate {ym} department coverage cap "
                    "vs. approved claims reconciliation."
                ),
                output_spec_detailed=(
                    "Columns `(dept_id, total_coverage_cap_usd, approved_claims_usd, remaining_coverage_usd)` "
                    "rounded to 2 decimal places, ordered by `remaining_coverage_usd DESC, dept_id ASC`."
                ),
                output_spec_business=(
                    "4 columns in order: (1) department identifier, (2) active enrollment coverage cap "
                    "total in USD, (3) deduplicated approved claims in USD, (4) remaining coverage in "
                    "USD (all currency columns rounded to 2 decimal places); ordered descending by "
                    "column 4, then ascending by column 1."
                ),
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `dept_id` and `key_metric_value` to row 1's "
                    "`remaining_coverage_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's department identifier (column 1) and "
                    "`key_metric_value` to its remaining coverage (column 4)."
                ),
            )

        elif bug_class == "missing_group_by":
            report_name = f"Recorded Enrollment Premiums by Department ({ym})"
            if style == 0:
                expected_columns = ("dept_id", "dept_name", "recorded_premium_usd")
                fixed_sql = (
                    "SELECT\n"
                    "    d.dept_id,\n"
                    "    d.dept_name,\n"
                    "    ROUND(SUM(e.monthly_premium_usd), 2) AS recorded_premium_usd\n"
                    "FROM fact_enrollments e\n"
                    "JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "JOIN dim_departments d ON d.dept_id = emp.dept_id\n"
                    f"WHERE e.effective_date < '{next_date}'\n"
                    "GROUP BY d.dept_id, d.dept_name\n"
                    "ORDER BY recorded_premium_usd DESC, d.dept_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    d.dept_id,\n"
                    "    d.dept_name,\n"
                    "    ROUND(SUM(e.monthly_premium_usd), 2) AS recorded_premium_usd\n"
                    "FROM fact_enrollments e\n"
                    "JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "JOIN dim_departments d ON d.dept_id = emp.dept_id\n"
                    f"WHERE e.effective_date < '{next_date}'\n"
                    "ORDER BY recorded_premium_usd DESC, d.dept_id ASC;"
                )
                out_det = (
                    "Columns `(dept_id, dept_name, recorded_premium_usd)` rounded to 2 decimal places, "
                    "ordered by `recorded_premium_usd DESC, dept_id ASC`."
                )
                out_bus = (
                    "3 columns in order: (1) department identifier, (2) department display name, "
                    "(3) total recorded monthly premiums in USD rounded to 2 decimal places; ordered "
                    "descending by column 3, then ascending by column 1."
                )
            else:
                expected_columns = ("dept_id", "region", "recorded_premium_usd")
                fixed_sql = (
                    "SELECT\n"
                    "    d.dept_id,\n"
                    "    d.region,\n"
                    "    ROUND(SUM(e.monthly_premium_usd), 2) AS recorded_premium_usd\n"
                    "FROM fact_enrollments e\n"
                    "INNER JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "INNER JOIN dim_departments d ON d.dept_id = emp.dept_id\n"
                    f"WHERE e.effective_date < '{next_date}'\n"
                    "GROUP BY d.dept_id, d.region\n"
                    "ORDER BY recorded_premium_usd DESC, d.dept_id ASC;"
                )
                broken_sql = (
                    "SELECT\n"
                    "    d.dept_id,\n"
                    "    d.region,\n"
                    "    ROUND(SUM(e.monthly_premium_usd), 2) AS recorded_premium_usd\n"
                    "FROM fact_enrollments e\n"
                    "INNER JOIN dim_employees emp ON emp.employee_id = e.employee_id\n"
                    "INNER JOIN dim_departments d ON d.dept_id = emp.dept_id\n"
                    f"WHERE e.effective_date < '{next_date}'\n"
                    "GROUP BY d.region\n"
                    "ORDER BY recorded_premium_usd DESC, d.dept_id ASC;"
                )
                out_det = (
                    "Columns `(dept_id, region, recorded_premium_usd)` rounded to 2 decimal places, "
                    "ordered by `recorded_premium_usd DESC, dept_id ASC`."
                )
                out_bus = (
                    "3 columns in order: (1) department identifier, (2) geographic territory, "
                    "(3) total recorded monthly premiums in USD rounded to 2 decimal places; ordered "
                    "descending by column 3, then ascending by column 1."
                )
            complaint_title = f"Collapsed rows in {ym} department enrollment premium query"
            complaint_body = _format_complaint(
                clarity_level=clarity_level,
                greenfield=False,
                query_rel_path=query_rel_path,
                detailed_intro=(
                    f"The `{report_name}` query in `queries/failing_query.sql` sums `monthly_premium_usd` "
                    f"across `fact_enrollments`, `dim_employees`, and `dim_departments` for {ym}, but "
                    "departments are collapsing into fewer rows due to a missing `GROUP BY` grouping."
                ),
                report_symptom_intro=(
                    f"HR analytics noticed that `{report_name}` in `queries/failing_query.sql` for {ym} "
                    "returns too few rows—multiple departments are collapsed together instead of one "
                    "row per department."
                ),
                symptom_only_intro=(
                    f"The {ym} department enrollment premium query in `queries/failing_query.sql` is "
                    "collapsing rows instead of reporting one line per department."
                ),
                output_spec_detailed=out_det,
                output_spec_business=out_bus,
                diagnosis_spec_detailed=(
                    "Set `affected_entity_id` to row 1's `dept_id` and `key_metric_value` to row 1's "
                    "`recorded_premium_usd`."
                ),
                diagnosis_spec_business=(
                    "Set `affected_entity_id` to the top row's department identifier (column 1) and "
                    "`key_metric_value` to its recorded monthly premium total (column 3)."
                ),
            )

        elif bug_class == "simple_lookup":
            if style == 0:
                report_name = "Department Headcount Directory Lookup"
                expected_columns = ("dept_id", "dept_name", "employee_count")
                lookup_sql = (
                    "SELECT\n"
                    "    d.dept_id,\n"
                    "    d.dept_name,\n"
                    "    COUNT(emp.employee_id) AS employee_count\n"
                    "FROM dim_departments d\n"
                    "JOIN dim_employees emp ON emp.dept_id = d.dept_id\n"
                    "GROUP BY d.dept_id, d.dept_name\n"
                    "ORDER BY employee_count DESC, d.dept_id ASC;"
                )
                complaint_title = "Quick lookup: largest department by total employee records"
                complaint_body = _format_complaint(
                    clarity_level=clarity_level,
                    greenfield=False,
                    query_rel_path=None,
                    detailed_intro=(
                        "Please run a read-only lookup across `dim_departments` and `dim_employees` "
                        "to find the `dept_id` with the largest total count of employee records."
                    ),
                    report_symptom_intro=(
                        f"Please run a read-only lookup for `{report_name}` to identify which "
                        "department has the largest total number of employee records in the directory."
                    ),
                    symptom_only_intro=(
                        "People leadership needs a quick ad-hoc count: which department has the "
                        "largest total number of employee records on file (across all statuses), "
                        "and how many employee records does it have?"
                    ),
                    output_spec_detailed=(
                        "Query returning `(dept_id, dept_name, employee_count)` ordered by "
                        "`employee_count DESC, dept_id ASC`."
                    ),
                    output_spec_business=(
                        "Read-only query identifying the department with the largest total count of "
                        "employee records, tie-breaking ascending by department identifier."
                    ),
                    diagnosis_spec_detailed=(
                        "Set `affected_entity_id` to the top `dept_id` and `key_metric_value` to its "
                        "`employee_count`."
                    ),
                    diagnosis_spec_business=(
                        "Set `affected_entity_id` to the top department identifier and `key_metric_value` "
                        "to its total employee record count."
                    ),
                )
            else:
                report_name = "Benefit Plan Annual Coverage Limit Ranking"
                expected_columns = ("plan_id", "plan_name", "annual_coverage_cap")
                lookup_sql = (
                    "SELECT\n"
                    "    plan_id,\n"
                    "    plan_name,\n"
                    "    ROUND(annual_coverage_cap, 2) AS annual_coverage_cap\n"
                    "FROM dim_benefit_plans\n"
                    "ORDER BY annual_coverage_cap DESC, plan_id ASC;"
                )
                complaint_title = "Quick lookup: benefit plan with highest annual coverage limit"
                complaint_body = _format_complaint(
                    clarity_level=clarity_level,
                    greenfield=False,
                    query_rel_path=None,
                    detailed_intro=(
                        "Please run a read-only lookup against `dim_benefit_plans` to find the "
                        "`plan_id` with the highest `annual_coverage_cap`."
                    ),
                    report_symptom_intro=(
                        f"Please run a read-only lookup for `{report_name}` to identify which benefit "
                        "plan offers the highest annual coverage limit."
                    ),
                    symptom_only_intro=(
                        "An HR partner needs a quick ad-hoc answer: which benefit plan in our catalog "
                        "carries the highest annual coverage limit, and what is that limit in USD?"
                    ),
                    output_spec_detailed=(
                        "Query returning `(plan_id, plan_name, annual_coverage_cap)` ordered by "
                        "`annual_coverage_cap DESC, plan_id ASC`."
                    ),
                    output_spec_business=(
                        "Read-only query identifying the benefit plan with the highest annual coverage "
                        "limit in USD (rounded to 2 decimal places), tie-breaking ascending by plan identifier."
                    ),
                    diagnosis_spec_detailed=(
                        "Set `affected_entity_id` to the top `plan_id` and `key_metric_value` to its "
                        "`annual_coverage_cap`."
                    ),
                    diagnosis_spec_business=(
                        "Set `affected_entity_id` to the top benefit plan identifier and `key_metric_value` "
                        "to its annual coverage limit in USD."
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
