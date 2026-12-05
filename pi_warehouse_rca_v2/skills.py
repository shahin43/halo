"""Skill registry and workspace skill selection for Pi-Warehouse-RCA v2."""

from __future__ import annotations

import random

from pi_warehouse_rca_v2.domains.base import (
    BaseWarehouseDomain,
    SCHEMA_DISCOVERY_SKILL,
    SkillDoc,
    TRAINING_DOMAINS,
)

_SCHEMA_DISCOVERY_CONTENT = """# Warehouse Schema Discovery & Query Diagnostics Skill (`schema-discovery`)

Use this skill whenever exploring an unfamiliar SQLite warehouse database or investigating a
report whose underlying tables, columns, or indexes are not specified in the ticket.

## 1. Read-Only Schema & Index Introspection (Never Use `PRAGMA`)
`PRAGMA` statements are blocked by read-only security policy. Always inspect tables, columns,
foreign keys, and indexes through `sqlite_master`:

```sql
SELECT type, name, tbl_name, sql
FROM sqlite_master
WHERE type IN ('table', 'index')
ORDER BY type, name;
```

## 2. Verify Table Grain Before Joining (Catch 1:M / M:N Fan-Out)
Before summing any header-level amount (shipping, promo discounts, conversion revenue,
premiums, invoice totals) across a join, check uniqueness on the join key in both tables:

```sql
SELECT COUNT(*) AS total_rows, COUNT(DISTINCT <join_key>) AS distinct_keys
FROM <table_name>;
```

If `total_rows > distinct_keys` on the child side, pre-aggregate the child table to the parent
grain in a CTE or derived subquery before joining.

## 3. Check `NULL` Rates on Arithmetic Columns
In SQL, `x - NULL` and `x + NULL` evaluate to `NULL`, causing `SUM(...)` to silently drop
those rows. Before writing arithmetic on discount, credit, adjustment, or contribution columns,
profile their `NULL` rate:

```sql
SELECT
    COUNT(*) AS total_rows,
    SUM(CASE WHEN <col> IS NULL THEN 1 ELSE 0 END) AS null_rows
FROM <table_name>;
```

Wrap nullable numeric operands in `COALESCE(<col>, 0)` unless business rules explicitly exclude
`NULL` rows.

## 4. Check Append-Only / Raw / Log / Receipt Tables for Duplicates
Treat any `raw_*`, `stg_*`, receipt, shipment, click-log, or event table as append-only and
potentially containing duplicate business IDs or status revisions. Always check:

```sql
SELECT COUNT(*) AS total_rows, COUNT(DISTINCT <business_id>) AS distinct_ids
FROM <table_name>;
```

When duplicates exist, inspect `ingested_at` (and surrogate primary keys) to identify the
authoritative revision rule in the domain rules skill before aggregating.

## 5. Diagnose Slow Queries with `EXPLAIN QUERY PLAN`
When a date-filtered query performs slowly or misses an index, inspect its execution plan:

```sql
EXPLAIN QUERY PLAN
<your_select_query>;
```

- A `SCAN <table>` on a large fact table with an indexed date column indicates a non-SARGable
  predicate (for example `strftime('%Y-%m', dt) = '2025-05'`, `substr(dt, 1, 7) = '2025-05'`,
  or `dt LIKE '2025-05%'`).
- Rewrite date filters as half-open range predicates so SQLite performs
  `SEARCH <table> USING INDEX <index_name>`:

```sql
WHERE dt >= '2025-05-01' AND dt < '2025-06-01'
```

## 6. Inspection Workflow Hygiene
Prefer writing multi-line SQL or Python inspection scripts to scratch `.sql` or `.py` files
using `write` and running them via `bash` (e.g., `python3 inspect_db.py`) rather than passing
deeply nested quotes inside `python3 -c "..."` one-liners.
"""


def build_schema_discovery_skill() -> SkillDoc:
    """Return the generic schema-discovery SkillDoc included in every v2 workspace."""
    return SkillDoc(
        name=SCHEMA_DISCOVERY_SKILL,
        rel_path=f".pi/skills/{SCHEMA_DISCOVERY_SKILL}/SKILL.md",
        description=(
            "Generic SQLite warehouse discovery: sqlite_master DDL/index inspection, "
            "grain and fan-out checks, NULL profiling, duplicate-ingest detection, and "
            "EXPLAIN QUERY PLAN diagnostics."
        ),
        content=_SCHEMA_DISCOVERY_CONTENT,
    )


def _select_distractor_domain_ids(domain_id: str, rng: random.Random) -> tuple[str, str]:
    """Choose exactly two distractor domain IDs according to v2 split-isolation rules."""
    if domain_id in TRAINING_DOMAINS:
        others = [d for d in TRAINING_DOMAINS if d != domain_id]
        return (others[0], others[1])
    if domain_id in ("pharmacy", "industrial"):
        # Never expose held-out subscription_billing as a distractor in dev-transfer / final A.
        return ("marketing_attribution", "employee_benefits")
    if domain_id == "subscription_billing":
        chosen = rng.sample(list(TRAINING_DOMAINS), 2)
        return (chosen[0], chosen[1])
    raise ValueError(f"Unsupported domain_id for distractor selection: {domain_id!r}")


def select_workspace_skills(
    domains: dict[str, BaseWarehouseDomain],
    domain_id: str,
    seed: int,
) -> tuple[list[SkillDoc], tuple[str, ...]]:
    """Select and deterministically shuffle the 4 workspace skills for (domain_id, seed).

    Always includes:
      1. `schema-discovery`
      2. Target domain's business rules skill
      3. Exactly 2 distractor domain rules skills selected per v2 split rules

    Returns:
      (ordered_skill_docs, distractor_skill_names)
    """
    if domain_id not in domains:
        raise KeyError(f"Target domain_id {domain_id!r} not found in domains registry")

    rng = random.Random(seed * 4099 + 17)
    distractor_ids = _select_distractor_domain_ids(domain_id, rng)

    missing = [d for d in distractor_ids if d not in domains]
    if missing:
        raise KeyError(
            f"Distractor domain_id(s) {missing!r} required for {domain_id!r} not in domains registry"
        )

    schema_skill = build_schema_discovery_skill()
    target_skill = domains[domain_id].build_skill_doc()
    distractor_docs = [domains[d].build_skill_doc() for d in distractor_ids]
    distractor_names = tuple(sorted(doc.name for doc in distractor_docs))

    docs = [schema_skill, target_skill, *distractor_docs]
    rng.shuffle(docs)
    return docs, distractor_names
