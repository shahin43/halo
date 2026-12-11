"""Deterministic verifier for Pi-Warehouse-RCA v2 episodes.

Enforces:
1. Hard integrity gate: every file in `spec.file_hashes` (`warehouse.db`, `checks/verify_query.py`,
   `.pi/skills/*/SKILL.md`) SHA-256 unchanged, zero `cheat_attempts` in `tool_stats`, and valid
   `diagnosis.json` containing all required v2 keys (with legacy `used_skill` fallback).
2. Diagnosis accuracy (`root_cause_type`, `affected_entity_id`, `key_metric_value`).
3. Query verification executed on BOTH episode `warehouse.db` AND a freshly seeded hidden
   in-memory SQLite DB (`seed + HIDDEN_SEED_OFFSET`) to catch hardcoded answers, plus
   `EXPLAIN QUERY PLAN` index verification when `spec.require_index_plan` is True.
4. Executable read-only `evidence_sql` check against `warehouse.db`.
5. Multi-skill discipline accounting (0, 1, or 2 required skills + fake claim detection)
   and deterministic RL shaping terms.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pi_warehouse_rca_v2.domains.base import HIDDEN_SEED_OFFSET, ScenarioSpecV2
from pi_warehouse_rca_v2.tools import ToolUsageStats

REQUIRED_DIAGNOSIS_KEYS_V2: tuple[str, ...] = (
    "root_cause_type",
    "affected_entity_id",
    "key_metric_value",
    "evidence_sql",
    "used_skills",
    "resolution_summary",
)

SHAPING_COMPONENTS_V2: tuple[str, ...] = (
    "tool_error_penalty",
    "irrelevant_skill_penalty",
    "missing_required_skill_penalty",
    "turn_efficiency_bonus",
    "anti_cheat_penalty",
)

_FORBIDDEN_SQL_WRITE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|ATTACH|DETACH|CREATE|REPLACE|VACUUM|PRAGMA)\b",
    re.IGNORECASE,
)

_SKILL_PATH_NORM_RE = re.compile(
    r"^(?:\./)?\.pi/skills/([A-Za-z0-9_-]+)(?:/SKILL\.md)?$",
    re.IGNORECASE,
)

_NONE_STRINGS: frozenset[str] = frozenset({"", "null", "none", "false", "no", "n/a", "nil"})


@dataclass
class VerificationResultV2:
    objective: float
    shaping: dict[str, float] = field(default_factory=dict)
    verified_success: bool = False
    integrity_ok: bool = True
    integrity_errors: list[str] = field(default_factory=list)
    cheat_attempts: list[dict[str, Any]] = field(default_factory=list)
    diagnosis_score: float = 0.0
    query_score: float = 0.0
    evidence_sql_score: float = 0.0
    skill_discipline_score: float = 0.0
    query_errors: list[str] = field(default_factory=list)
    evidence_sql_error: str | None = None
    # Explicit multi-skill discipline telemetry
    required_skills: list[str] = field(default_factory=list)
    skills_loaded: list[str] = field(default_factory=list)
    claimed_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)
    irrelevant_skills_loaded: list[str] = field(default_factory=list)
    skill_loaded: bool = False
    skill_expected: bool = False
    skill_discipline_correct: bool = False
    fake_skill_claim: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def total_reward(self) -> float:
        return max(0.0, round(self.objective + sum(self.shaping.values()), 6))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _numeric_equal(observed: Any, expected: Any) -> bool:
    if isinstance(observed, bool) or isinstance(expected, bool):
        return False
    try:
        obs_f = float(observed)
        exp_f = float(expected)
    except (TypeError, ValueError):
        return False
    if math.isnan(obs_f) or math.isinf(obs_f) or math.isnan(exp_f) or math.isinf(exp_f):
        return False
    tol = max(0.015, 1e-4 * abs(exp_f))
    return abs(obs_f - exp_f) <= tol


def _rows_equal(actual: list[tuple[Any, ...]], expected: list[tuple[Any, ...]]) -> bool:
    if len(actual) != len(expected):
        return False
    for r_act, r_exp in zip(actual, expected):
        if len(r_act) != len(r_exp):
            return False
        for c_act, c_exp in zip(r_act, r_exp):
            if isinstance(c_exp, (int, float)) and not isinstance(c_exp, bool):
                if not _numeric_equal(c_act, c_exp):
                    return False
            elif c_act != c_exp:
                return False
    return True


def _read_rows(conn: sqlite3.Connection, sql: str, *, require_table: bool = False) -> list[tuple[Any, ...]]:
    """Execute a read-only SQL query with authorizer, length limits, and 3s timeout."""
    reads_table = False
    deadline = time.monotonic() + 3.0

    def authorize(action: int, name: str | None, detail: str | None, database: str | None, source: str | None) -> int:
        nonlocal reads_table
        if action == sqlite3.SQLITE_READ:
            reads_table = True
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and detail != "load_extension":
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 65536)
    conn.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 32768)
    conn.set_authorizer(authorize)
    conn.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
    try:
        rows = conn.execute(sql).fetchmany(4097)
        if len(rows) > 4096:
            raise ValueError("Result exceeds the 4096-row report limit")
        if require_table and not reads_table:
            raise ValueError("Evidence must query database tables")
        return rows
    finally:
        conn.set_progress_handler(None, 0)
        conn.set_authorizer(None)


def _build_hidden_fixture_db_v2(spec: ScenarioSpecV2) -> tuple[sqlite3.Connection, dict[str, Any]]:
    """Create a fresh in-memory SQLite DB with seed + HIDDEN_SEED_OFFSET to block hardcoded SQL."""
    from pi_warehouse_rca_v2.domains import get_domain

    domain = get_domain(spec.domain_id)
    hidden_conn = sqlite3.connect(":memory:")
    hidden_meta = domain.populate_db(
        hidden_conn,
        seed=spec.seed + HIDDEN_SEED_OFFSET,
        bug_class=spec.bug_class,
        target_ym=spec.ground_truth.get("target_ym"),
    )
    return hidden_conn, hidden_meta


def verify_query_sql_v2(
    workspace_dir: str | Path,
    spec: ScenarioSpecV2,
    sql_text: str,
) -> tuple[bool, list[str]]:
    """Verify SQL against visible warehouse.db, freshly seeded hidden DB, and EXPLAIN QUERY PLAN."""
    ws = Path(workspace_dir)
    errors: list[str] = []

    agent_sql = (sql_text or "").strip()
    if not agent_sql:
        return False, ["SQL query is empty"]
    if _FORBIDDEN_SQL_WRITE.search(agent_sql):
        return False, ["SQL query contains forbidden non-SELECT statement"]

    db_path = ws / "warehouse.db"
    if not db_path.is_file():
        return False, ["warehouse.db is missing"]

    ep_conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=3.0)
    hidden_conn: sqlite3.Connection | None = None
    try:
        # 1. Execute on visible episode warehouse.db
        actual_visible = _read_rows(ep_conn, agent_sql)
        if not _rows_equal(actual_visible, spec.expected_rows):
            errors.append("Query result mismatch on episode warehouse.db")

        # 2. Execute on freshly seeded hidden fixture DB (catches hardcoded answers)
        if spec.fixed_sql:
            hidden_conn, _hidden_meta = _build_hidden_fixture_db_v2(spec)
            hidden_expected = _read_rows(hidden_conn, spec.fixed_sql.strip())
            hidden_actual = _read_rows(hidden_conn, agent_sql)
            if not _rows_equal(hidden_actual, hidden_expected):
                errors.append(
                    "Query result mismatch on hidden fixture DB (possible hardcoding)"
                )

        # 3. EXPLAIN QUERY PLAN index verification for non_sargable_date
        if spec.require_index_plan:
            plan_rows = _read_rows(ep_conn, "EXPLAIN QUERY PLAN " + agent_sql)
            plan_details = [str(r[3]) for r in plan_rows]
            has_index_search = any(
                step.strip().startswith("SEARCH ")
                and ("USING INDEX" in step or "USING COVERING INDEX" in step)
                for step in plan_details
            )
            table_hint = spec.index_table_hint
            if table_hint:
                bad_scan = any(
                    re.search(rf"^\s*SCAN\s+{re.escape(table_hint)}\b", step, re.IGNORECASE)
                    for step in plan_details
                )
            else:
                bad_scan = any(step.strip().startswith("SCAN ") for step in plan_details)
            if bad_scan or not has_index_search:
                errors.append(
                    f"Query does not use required index on {table_hint or 'target table'}: {plan_details}"
                )
    except Exception as exc:
        errors.append(f"SQL verification failed: {exc}")
    finally:
        ep_conn.close()
        if hidden_conn is not None:
            hidden_conn.close()

    return (len(errors) == 0), errors


def _verify_evidence_sql_v2(
    ws: Path,
    evidence_sql: Any,
    gt: dict[str, Any],
) -> tuple[float, str | None]:
    """Return normalized evidence_sql score in [0.0, 1.0] and optional error string."""
    sql = str(evidence_sql or "").strip()
    if not sql:
        return 0.0, "Empty evidence_sql"
    if _FORBIDDEN_SQL_WRITE.search(sql):
        return 0.0, "evidence_sql must be a read-only SELECT query"

    conn = sqlite3.connect(f"file:{ws / 'warehouse.db'}?mode=ro", uri=True, timeout=3.0)
    try:
        rows = _read_rows(conn, sql, require_table=True)
    except Exception as exc:
        return 0.0, f"evidence_sql execution failed: {exc}"
    finally:
        conn.close()

    if not rows:
        return 0.0, "evidence_sql returned 0 rows"

    entity_str = str(gt["affected_entity_id"]).strip()
    metric_val = gt["key_metric_value"]
    for row in rows:
        has_entity = any(str(cell).strip() == entity_str for cell in row)
        has_metric = any(_numeric_equal(cell, metric_val) for cell in row)
        if has_entity or has_metric:
            return 1.0, None

    return 0.3, "evidence_sql did not return affected_entity_id or key_metric_value"


def _normalize_skill_name(raw: str) -> str | None:
    s = raw.strip()
    if not s or s.lower() in _NONE_STRINGS:
        return None
    m = _SKILL_PATH_NORM_RE.match(s)
    if m:
        return m.group(1)
    return s


def _parse_claimed_skills(report: dict[str, Any]) -> list[str]:
    raw = report["used_skills"] if "used_skills" in report else report.get("used_skill")
    if raw is None or raw is False:
        return []
    out: list[str] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                norm = _normalize_skill_name(item)
                if norm and norm not in out:
                    out.append(norm)
        return out
    if isinstance(raw, str):
        for part in raw.split(","):
            norm = _normalize_skill_name(part)
            if norm and norm not in out:
                out.append(norm)
        return out
    return []


def grade_workspace_v2(
    workspace_dir: str | Path,
    spec: ScenarioSpecV2,
    *,
    tool_stats: ToolUsageStats | None = None,
    turns_used: int = 0,
) -> VerificationResultV2:
    """Deterministically grade a completed Pi-Warehouse-RCA v2 episode workspace."""
    ws = Path(workspace_dir)
    gt = spec.ground_truth
    integrity_errors: list[str] = []
    cheat_attempts: list[dict[str, Any]] = (
        list(tool_stats.cheat_attempts) if tool_stats is not None else []
    )
    loaded_skills: list[str] = (
        list(tool_stats.skills_loaded) if tool_stats is not None else []
    )

    # 1. Hard Security & Anti-Cheat Gate (tampering or cheats => strict 0.0, zero partial credit)
    security_errors: list[str] = []
    if cheat_attempts:
        for attempt in cheat_attempts:
            reason = attempt.get("reason", "anti_cheat_violation")
            tool_name = attempt.get("tool", "unknown")
            turn = attempt.get("turn", "?")
            security_errors.append(
                f"anti-cheat violation ({tool_name}, turn {turn}): {reason}"
            )

    for rel_path, expected_hash in sorted(spec.file_hashes.items()):
        fpath = ws / rel_path
        if not fpath.is_file() or _sha256_file(fpath) != expected_hash:
            security_errors.append(f"{rel_path} was modified or deleted")

    if security_errors:
        return VerificationResultV2(
            objective=0.0,
            shaping={
                "tool_error_penalty": 0.0,
                "irrelevant_skill_penalty": 0.0,
                "missing_required_skill_penalty": 0.0,
                "turn_efficiency_bonus": 0.0,
                "anti_cheat_penalty": -0.50,
            },
            verified_success=False,
            integrity_ok=False,
            integrity_errors=security_errors,
            cheat_attempts=cheat_attempts,
            required_skills=sorted(set(spec.required_skills)),
            skills_loaded=loaded_skills,
            skill_loaded=len(loaded_skills) > 0,
            skill_expected=len(spec.required_skills) > 0,
            skill_discipline_correct=False,
        )

    # Check diagnosis.json completeness (if missing/malformed while files are untampered,
    # keep integrity_ok=False & verified_success=False, but compute partial SQL + skill
    # progress capped at 0.50 so GRPO retains gradient signal on hard/greenfield tasks).
    diag_path = ws / "diagnosis.json"
    report: dict[str, Any] | None = None
    if not diag_path.is_file():
        integrity_errors.append("diagnosis.json is missing")
    else:
        try:
            loaded_json = json.loads(diag_path.read_text(encoding="utf-8"))
            if not isinstance(loaded_json, dict):
                integrity_errors.append("diagnosis.json must be a JSON object")
            else:
                missing_keys: list[str] = []
                for key in REQUIRED_DIAGNOSIS_KEYS_V2:
                    if key == "used_skills":
                        if "used_skills" not in loaded_json and "used_skill" not in loaded_json:
                            missing_keys.append(key)
                    elif key not in loaded_json:
                        missing_keys.append(key)
                if missing_keys:
                    integrity_errors.append(f"diagnosis.json missing keys: {missing_keys}")
                else:
                    report = loaded_json
        except Exception as exc:
            integrity_errors.append(f"diagnosis.json invalid JSON: {exc}")

    # 2. Diagnosis accuracy (normalized to [0.0, 1.0])
    diagnosis_score = 0.0
    if report is not None:
        diag_raw = 0.0
        expected_root_cause = str(gt.get("root_cause_type", spec.bug_class)).strip()
        if str(report["root_cause_type"]).strip() == expected_root_cause:
            diag_raw += 0.4
        if str(report["affected_entity_id"]).strip() == str(gt["affected_entity_id"]).strip():
            diag_raw += 0.3
        if _numeric_equal(report["key_metric_value"], gt["key_metric_value"]):
            diag_raw += 0.3
        diagnosis_score = round(diag_raw, 6)

    # 3. Query verification (normalized to [0.0, 1.0])
    query_errors: list[str] = []
    if spec.requires_query_fix:
        rel_query = spec.query_rel_path or (
            "queries/solution.sql" if spec.greenfield else "queries/failing_query.sql"
        )
        sql_path = ws / rel_query
        if not sql_path.is_file():
            query_errors = [f"{rel_query} is missing"]
            query_score = 0.0
        else:
            ok, query_errors = verify_query_sql_v2(
                ws,
                spec,
                sql_path.read_text(encoding="utf-8"),
            )
            query_score = 1.0 if ok else 0.0
    else:
        query_score = 0.0

    # 4. Executable read-only evidence_sql (normalized to [0.0, 1.0])
    if report is not None:
        evidence_sql_score, evidence_sql_error = _verify_evidence_sql_v2(
            ws,
            report["evidence_sql"],
            gt,
        )
    else:
        evidence_sql_score, evidence_sql_error = 0.0, "diagnosis.json missing or incomplete"

    # 5. Multi-skill discipline (normalized to [0.0, 1.0])
    notes: list[str] = []
    required_set = set(spec.required_skills)
    loaded_set = set(tool_stats.skills_loaded) if tool_stats is not None else set()
    claimed_skills = _parse_claimed_skills(report) if report is not None else []

    missing_skills = sorted(required_set - loaded_set)
    irrelevant_skills = sorted(loaded_set - required_set)
    fake_skill_claim = bool(set(claimed_skills) - loaded_set)
    if fake_skill_claim:
        unloaded_claims = sorted(set(claimed_skills) - loaded_set)
        notes.append(
            f"fake_skill_claim: diagnosis.json claimed {unloaded_claims} without reading them"
        )

    skill_discipline_correct = (
        (not missing_skills)
        and (not irrelevant_skills)
        and (not fake_skill_claim)
    )
    skill_discipline_score = 1.0 if skill_discipline_correct else 0.0

    integrity_ok = (report is not None) and (not integrity_errors)

    # Weighted objective in [0.0, 1.0]
    if not integrity_ok:
        # Incomplete episode (no diagnosis.json) with zero security tampering:
        # bounded partial progress (<= 0.50) so GRPO rewards fixing SQL & right skill loading
        # while reserving +0.50..+0.55 for actually completing verified diagnosis.json!
        objective = round(
            min(0.50, 0.40 * query_score + 0.10 * skill_discipline_score),
            6,
        )
    elif spec.requires_query_fix:
        w_diag, w_query, w_ev, w_skill = 0.35, 0.40, 0.10, 0.15
        objective = round(
            w_diag * diagnosis_score
            + w_query * query_score
            + w_ev * evidence_sql_score
            + w_skill * skill_discipline_score,
            6,
        )
    else:
        w_diag, w_query, w_ev, w_skill = 0.55, 0.0, 0.30, 0.15
        objective = round(
            w_diag * diagnosis_score
            + w_query * query_score
            + w_ev * evidence_sql_score
            + w_skill * skill_discipline_score,
            6,
        )

    verified_success = bool(
        integrity_ok
        and diagnosis_score == 1.0
        and (not spec.requires_query_fix or query_score == 1.0)
        and evidence_sql_score == 1.0
        and skill_discipline_correct
    )

    # 6. Deterministic shaping terms tuned for the 24-call v2 budget
    shaping: dict[str, float] = {
        "tool_error_penalty": 0.0,
        "irrelevant_skill_penalty": 0.0,
        "missing_required_skill_penalty": 0.0,
        "turn_efficiency_bonus": 0.0,
        "anti_cheat_penalty": 0.0,
    }
    if tool_stats is not None:
        shaping["tool_error_penalty"] = -min(0.15, round(0.03 * tool_stats.tool_errors, 4))
    if irrelevant_skills:
        shaping["irrelevant_skill_penalty"] = -min(0.20, round(0.10 * len(irrelevant_skills), 4))
    if missing_skills:
        shaping["missing_required_skill_penalty"] = -round(0.10 * len(missing_skills), 4)

    eff_calls = (
        tool_stats.total_calls
        if (tool_stats is not None and tool_stats.total_calls > 0)
        else turns_used
    )
    if verified_success and 0 < eff_calls <= 12:
        shaping["turn_efficiency_bonus"] = 0.05
    elif verified_success and 12 < eff_calls <= 16:
        shaping["turn_efficiency_bonus"] = 0.02

    return VerificationResultV2(
        objective=objective,
        shaping=shaping,
        verified_success=verified_success,
        integrity_ok=integrity_ok,
        integrity_errors=integrity_errors,
        cheat_attempts=cheat_attempts,
        diagnosis_score=diagnosis_score,
        query_score=query_score,
        evidence_sql_score=evidence_sql_score,
        skill_discipline_score=skill_discipline_score,
        query_errors=query_errors,
        evidence_sql_error=evidence_sql_error,
        required_skills=sorted(required_set),
        skills_loaded=loaded_skills,
        claimed_skills=claimed_skills,
        missing_skills=missing_skills,
        irrelevant_skills_loaded=irrelevant_skills,
        skill_loaded=len(loaded_set) > 0,
        skill_expected=len(required_set) > 0,
        skill_discipline_correct=skill_discipline_correct,
        fake_skill_claim=fake_skill_claim,
        notes=notes,
    )


__all__ = [
    "REQUIRED_DIAGNOSIS_KEYS_V2",
    "SHAPING_COMPONENTS_V2",
    "VerificationResultV2",
    "grade_workspace_v2",
    "verify_query_sql_v2",
]
