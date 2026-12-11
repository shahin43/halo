"""Shared domain contract, bug classes, and data models for Pi-Warehouse-RCA v2."""

from __future__ import annotations

import random
import sqlite3
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

# Domain-neutral canonical bug classes (1..10)
BUG_CLASSES: tuple[str, ...] = (
    "join_fanout",                 # 1: 1:M / M:N join inflates header-level sums
    "status_leak",                 # 2: Invalid/cancelled/bot/terminated rows leak into metrics
    "null_propagation",            # 3: Nullable column drops rows in arithmetic (missing COALESCE)
    "duplicate_ingestion",         # 4: Append-only raw table duplicated without latest-row dedup
    "historical_vs_current",       # 5: Mutable current rate/price used instead of historical value (HELD OUT)
    "domain_formula",              # 6: Domain business formula wrong (ATP / attribution / waiting period / grace)
    "non_sargable_date",           # 7: Date function defeats index on date column (NO domain skill)
    "cross_table_reconciliation",  # 8: Cross-table reconciliation across deduped facts (HELD OUT)
    "missing_group_by",            # 9: Missing GROUP BY column in SQL (NO domain skill, bug-fix only)
    "simple_lookup",               # 10: Read-only business lookup (NO domain skill, no SQL file fix)
)

SEEN_BUG_CLASSES: tuple[str, ...] = (
    "join_fanout",
    "status_leak",
    "null_propagation",
    "duplicate_ingestion",
    "domain_formula",
    "non_sargable_date",
    "missing_group_by",
    "simple_lookup",
)

HELD_OUT_BUG_CLASSES: tuple[str, ...] = (
    "historical_vs_current",
    "cross_table_reconciliation",
)

DOMAIN_SKILL_REQUIRED_CLASSES: frozenset[str] = frozenset({
    "join_fanout",
    "status_leak",
    "null_propagation",
    "duplicate_ingestion",
    "historical_vs_current",
    "domain_formula",
    "cross_table_reconciliation",
})

NO_DOMAIN_SKILL_CLASSES: frozenset[str] = frozenset({
    "non_sargable_date",
    "missing_group_by",
    "simple_lookup",
})

GREENFIELD_ELIGIBLE_CLASSES: frozenset[str] = frozenset({
    "join_fanout",
    "status_leak",
    "null_propagation",
    "duplicate_ingestion",
    "historical_vs_current",
    "domain_formula",
    "cross_table_reconciliation",
})

TRAINING_DOMAINS: tuple[str, ...] = (
    "retail",
    "marketing_attribution",
    "employee_benefits",
)

ALL_DOMAINS: tuple[str, ...] = (
    "retail",
    "pharmacy",
    "industrial",
    "marketing_attribution",
    "employee_benefits",
    "subscription_billing",
)

SCHEMA_DISCOVERY_SKILL = "schema-discovery"

HIDDEN_SEED_OFFSET = 999983


@dataclass(frozen=True)
class SkillDoc:
    name: str
    rel_path: str
    description: str
    content: str


@dataclass(frozen=True)
class DomainTaskContent:
    """Domain-specific task outputs produced for a given (domain, bug_class, seed, clarity)."""

    bug_class: str
    domain_id: str
    clarity_level: int  # 1=detailed, 2=report_symptom, 3=symptom_only
    greenfield: bool    # True => no failing_query.sql; agent authors queries/solution.sql
    requires_query_fix: bool
    query_rel_path: str | None  # "queries/failing_query.sql" or "queries/solution.sql" or None
    broken_sql: str | None      # None when greenfield or simple_lookup
    fixed_sql: str | None       # Reference solution SQL (None for simple_lookup)
    expected_columns: tuple[str, ...]
    expected_rows: list[tuple[Any, ...]]
    affected_entity_id: str
    key_metric_value: float | int
    evidence_sql: str
    complaint_title: str
    complaint_body: str
    report_name: str
    require_index_plan: bool = False
    index_table_hint: str | None = None
    index_name_hint: str | None = None
    ground_truth_meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScenarioSpecV2:
    """Complete immutable specification of a v2 workspace episode."""

    scenario_id: str
    seed: int
    domain_id: str
    bug_class: str
    clarity_level: int
    greenfield: bool
    requires_query_fix: bool
    query_rel_path: str | None
    required_skills: tuple[str, ...]
    workspace_skills: tuple[str, ...]
    distractor_skills: tuple[str, ...]
    domain_skill_name: str
    require_index_plan: bool
    index_table_hint: str | None
    index_name_hint: str | None
    expected_columns: tuple[str, ...]
    expected_rows: list[tuple[Any, ...]]
    broken_sql: str | None
    fixed_sql: str | None
    ground_truth: dict[str, Any]
    file_hashes: dict[str, str]


def choose_month(rng: random.Random) -> tuple[str, str, str]:
    """Return (ym, start_date, next_month_start_date) across 15 realistic reporting months."""
    months = [
        ("2025-01", "2025-01-01", "2025-02-01"),
        ("2025-02", "2025-02-01", "2025-03-01"),
        ("2025-03", "2025-03-01", "2025-04-01"),
        ("2025-04", "2025-04-01", "2025-05-01"),
        ("2025-05", "2025-05-01", "2025-06-01"),
        ("2025-06", "2025-06-01", "2025-07-01"),
        ("2025-07", "2025-07-01", "2025-08-01"),
        ("2025-08", "2025-08-01", "2025-09-01"),
        ("2025-09", "2025-09-01", "2025-10-01"),
        ("2025-10", "2025-10-01", "2025-11-01"),
        ("2025-11", "2025-11-01", "2025-12-01"),
        ("2025-12", "2025-12-01", "2026-01-01"),
        ("2026-01", "2026-01-01", "2026-02-01"),
        ("2026-02", "2026-02-01", "2026-03-01"),
        ("2026-03", "2026-03-01", "2026-04-01"),
    ]
    return rng.choice(months)


def resolve_clarity_and_greenfield(
    *,
    bug_class: str,
    seed: int,
    clarity_level: int | None = None,
    greenfield: bool | None = None,
) -> tuple[int, bool]:
    """Deterministically select (clarity_level, greenfield) from seed unless explicitly set."""
    rng = random.Random(seed * 7919 + 31337)
    if clarity_level is None:
        if bug_class == "missing_group_by":
            # Always patches an existing broken SQL query; never symptom-only schema discovery.
            clarity = rng.choice((1, 2))
        elif bug_class == "simple_lookup":
            # Either explicit table/column (1, pure restraint) or business question (3, schema-discovery only).
            clarity = rng.choice((1, 1, 3))
        else:
            clarity = rng.choice((1, 2, 3))
    else:
        clarity = int(clarity_level)
        if bug_class == "missing_group_by" and clarity == 3:
            clarity = 2

    if greenfield is None:
        is_greenfield = (
            clarity == 3
            and bug_class in GREENFIELD_ELIGIBLE_CLASSES
            and (rng.random() < 0.5)
        )
    else:
        is_greenfield = bool(greenfield) and (bug_class in GREENFIELD_ELIGIBLE_CLASSES)
        if is_greenfield:
            clarity = 3

    return clarity, is_greenfield


def compute_required_skills(
    *,
    domain_skill_name: str,
    bug_class: str,
    clarity_level: int,
    greenfield: bool = False,
) -> tuple[str, ...]:
    """Return exact sorted tuple of required skills for a task.

    - Domain rules skill is required iff bug_class is in DOMAIN_SKILL_REQUIRED_CLASSES.
    - `schema-discovery` is required iff no failing_query.sql exists AND COMPLAINT.md names
      no tables/columns (i.e., greenfield analytical tasks or Clarity-3 simple_lookup).
    """
    req: list[str] = []
    if greenfield or (clarity_level == 3 and bug_class == "simple_lookup"):
        req.append(SCHEMA_DISCOVERY_SKILL)
    if bug_class in DOMAIN_SKILL_REQUIRED_CLASSES:
        req.append(domain_skill_name)
    return tuple(sorted(set(req)))


class BaseWarehouseDomain(ABC):
    """Abstract interface implemented by each distinct v2 database domain."""

    domain_id: str
    vertical: str
    skill_name: str
    skill_description: str

    @abstractmethod
    def build_skill_doc(self) -> SkillDoc:
        """Return the domain rules SkillDoc containing business rules not guessable from DDL."""

    @abstractmethod
    def populate_db(
        self,
        conn: sqlite3.Connection,
        *,
        seed: int,
        bug_class: str,
        target_ym: str | None = None,
    ) -> dict[str, Any]:
        """Create schema, indexes, and deterministic synthetic data for (seed, bug_class).

        Returns a dictionary of fixture metadata (including `target_ym`, `target_start`,
        `target_next`, `affected_entity_id`, etc.) used by `build_task` and hidden-DB verification.
        """

    @abstractmethod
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
        """Build broken SQL (if applicable), reference fixed SQL, expected rows, and complaint text."""
