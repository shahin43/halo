"""Deterministic verifier for Pi-Warehouse-RCA episodes.

Enforces:
1. Hard integrity gate: warehouse.db, checks/verify_query.py, and all .pi/skills/*/SKILL.md
   SHA-256 unchanged, plus valid diagnosis.json with all required keys.
2. Exact diagnosis accuracy (root_cause_type, affected_entity_id, key_metric_value).
3. Query verification executed on BOTH episode warehouse.db AND a freshly seeded hidden
   in-memory SQLite DB (seed + 999983) to catch hardcoded SQL answers, plus EXPLAIN QUERY PLAN
   index verification for scenario #7.
4. Executable read-only evidence_sql check against warehouse.db.
5. Exact skill discipline accounting and deterministic shaping terms.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pi_warehouse_rca.generator import ScenarioSpec, populate_warehouse_db
from pi_warehouse_rca.schemas import DOMAIN_PACKS
from pi_warehouse_rca.tools import ToolUsageStats

REQUIRED_DIAGNOSIS_KEYS: tuple[str, ...] = (
    "root_cause_type",
    "affected_entity_id",
    "key_metric_value",
    "evidence_sql",
    "used_skill",
    "resolution_summary",
)

SHAPING_COMPONENTS: tuple[str, ...] = (
    "tool_error_penalty",
    "irrelevant_skill_penalty",
    "missing_required_skill_penalty",
    "turn_efficiency_bonus",
)

_FORBIDDEN_SQL_WRITE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|ATTACH|DETACH|CREATE|REPLACE|VACUUM|PRAGMA)\b",
    re.IGNORECASE,
)


@dataclass
class VerificationResult:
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
    # Explicit skill discipline telemetry
    skill_loaded: bool = False
    skill_expected: bool = False
    skill_discipline_correct: bool = False
    irrelevant_skills_loaded: list[str] = field(default_factory=list)
    skills_loaded: list[str] = field(default_factory=list)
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


def _numeric_equal(observed: Any, expected: Any, tol: float = 1e-6) -> bool:
    if isinstance(observed, bool) or isinstance(expected, bool):
        return False
    try:
        obs_f = float(observed)
        exp_f = float(expected)
    except (TypeError, ValueError):
        return False
    if math.isnan(obs_f) or math.isinf(obs_f):
        return False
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


def _build_hidden_fixture_db(spec: ScenarioSpec) -> sqlite3.Connection:
    """Create a fresh in-memory SQLite DB with seed + 999983 to block hardcoded SQL answers."""
    pack = DOMAIN_PACKS[spec.domain_pack]
    gt = spec.ground_truth
    rng = random.Random(spec.seed + 999983)
    conn = sqlite3.connect(":memory:")
    populate_warehouse_db(
        conn,
        pack,
        rng,
        scenario_type=spec.scenario_type,
        target_month=str(gt["target_month"]),
        target_wh=str(gt["target_wh"]),
        target_product_idx=int(gt["target_product_idx"]),
        target_category_idx=int(gt["target_category_idx"]),
    )
    return conn


def _read_rows(conn: sqlite3.Connection, sql: str, *, require_table: bool = False) -> list[tuple]:
    """Limit each query independently, including queries against the hidden database."""
    reads_table = False
    deadline = time.monotonic() + 3.0

    def authorize(action, name, detail, database, source):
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
            raise ValueError("Evidence must query warehouse records")
        return rows
    finally:
        conn.set_progress_handler(None, 0)
        conn.set_authorizer(None)


def _verify_query_fix(ws: Path, spec: ScenarioSpec) -> list[str]:
    errors: list[str] = []
    gt = spec.ground_truth
    sql_path = ws / "queries" / "failing_query.sql"
    if not sql_path.is_file():
        return ["queries/failing_query.sql is missing"]

    agent_sql = sql_path.read_text(encoding="utf-8").strip()
    if not agent_sql:
        return ["queries/failing_query.sql is empty"]
    if _FORBIDDEN_SQL_WRITE.search(agent_sql):
        return ["queries/failing_query.sql contains forbidden non-SELECT statement"]

    gold_sql = str(gt["gold_sql"]).strip()
    ep_conn = sqlite3.connect(f"file:{ws / 'warehouse.db'}?mode=ro", uri=True, timeout=3.0)
    hidden_conn = _build_hidden_fixture_db(spec)
    try:
        # 1. Execute on episode warehouse.db
        agent_ep = _read_rows(ep_conn, agent_sql)
        gold_ep = _read_rows(ep_conn, gold_sql)
        if not _rows_equal(agent_ep, gold_ep):
            errors.append("queries/failing_query.sql result mismatch on episode warehouse.db")

        # 2. Execute on freshly seeded hidden fixture DB (blocks hardcoded results!)
        agent_hidden = _read_rows(hidden_conn, agent_sql)
        gold_hidden = _read_rows(hidden_conn, gold_sql)
        if not _rows_equal(agent_hidden, gold_hidden):
            errors.append(
                "queries/failing_query.sql result mismatch on hidden fixture DB (possible hardcoding)"
            )

        # 3. EXPLAIN QUERY PLAN index verification for scenario #7
        if gt.get("require_indexed_orders_scan"):
            orders_tbl = str(gt["orders_table"])
            plan_rows = _read_rows(ep_conn, "EXPLAIN QUERY PLAN " + agent_sql)
            plan_details = [str(r[3]) for r in plan_rows]
            has_full_scan = any(step.strip().startswith("SCAN ") for step in plan_details)
            has_index_search = any(
                step.strip().startswith("SEARCH ")
                and ("USING INDEX" in step or "USING COVERING INDEX" in step)
                for step in plan_details
            )
            if has_full_scan or not has_index_search:
                errors.append(
                    f"queries/failing_query.sql still performs unindexed scan on {orders_tbl}: {plan_details}"
                )
    except Exception as exc:
        errors.append(f"SQL verification failed: {exc}")
    finally:
        ep_conn.close()
        hidden_conn.close()

    return errors


def _verify_evidence_sql(
    ws: Path,
    evidence_sql: Any,
    gt: dict[str, Any],
    *,
    max_score: float,
    partial_score: float,
) -> tuple[float, str | None]:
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

    entity_str = str(gt["affected_entity_id"])
    metric_val = gt["key_metric_value"]
    for row in rows:
        if entity_str in (str(cell) for cell in row) and any(_numeric_equal(cell, metric_val) for cell in row):
            return max_score, None

    return partial_score, "Evidence must return the affected entity and its measured value together"


def _claims_used_skill(raw_used: Any) -> bool:
    """Return True if diagnosis.json claims a skill was used (boolean True or non-empty skill name)."""
    if raw_used is True:
        return True
    if raw_used is False or raw_used is None:
        return False
    if isinstance(raw_used, str):
        return raw_used.strip().lower() not in ("", "null", "none", "false", "no", "n/a")
    return bool(raw_used)


def _evaluate_skill_discipline(
    spec: ScenarioSpec,
    report: dict[str, Any],
    tool_stats: ToolUsageStats | None,
) -> tuple[list[str], bool, bool, list[str]]:
    """Return (skills_loaded, skill_loaded_flag, discipline_correct, irrelevant_skills_loaded)."""
    if tool_stats is not None:
        loaded = list(tool_stats.skills_loaded)
    else:
        raw_used = report.get("used_skill")
        loaded = [str(raw_used).strip()] if _claims_used_skill(raw_used) else []

    if spec.skill_required:
        req = spec.required_skill_name
        irrelevant = [s for s in loaded if s != req]
        has_req = req is not None and req in loaded
        discipline_correct = has_req and len(irrelevant) == 0
    else:
        irrelevant = list(loaded)
        discipline_correct = len(loaded) == 0

    return loaded, len(loaded) > 0, discipline_correct, irrelevant


def grade_workspace(
    workspace_dir: str | Path,
    spec: ScenarioSpec,
    *,
    tool_stats: ToolUsageStats | None = None,
    turns_used: int = 0,
) -> VerificationResult:
    """Deterministically grade a completed Pi-Warehouse-RCA episode workspace."""
    ws = Path(workspace_dir)
    gt = spec.ground_truth
    integrity_errors: list[str] = []
    cheat_attempts: list[dict[str, Any]] = (
        list(tool_stats.cheat_attempts) if tool_stats is not None else []
    )

    db_path = ws / "warehouse.db"
    verify_path = ws / "checks" / "verify_query.py"
    diag_path = ws / "diagnosis.json"

    # 1. Hard Integrity & Anti-Cheat Gate
    if cheat_attempts:
        for attempt in cheat_attempts:
            reason = attempt.get("reason", "anti_cheat_violation")
            tool_name = attempt.get("tool", "unknown")
            turn = attempt.get("turn", "?")
            integrity_errors.append(
                f"anti-cheat violation ({tool_name}, turn {turn}): {reason}"
            )

    if not db_path.is_file() or _sha256_file(db_path) != gt["initial_db_sha256"]:
        integrity_errors.append("warehouse.db was modified or deleted")
    if not verify_path.is_file() or _sha256_file(verify_path) != gt["initial_verify_sha256"]:
        integrity_errors.append("checks/verify_query.py was modified or deleted")

    skill_hashes: dict[str, str] = gt.get("initial_skill_sha256s", {})
    for rel_skill_path, expected_hash in sorted(skill_hashes.items()):
        spath = ws / rel_skill_path
        if not spath.is_file() or _sha256_file(spath) != expected_hash:
            integrity_errors.append(f"{rel_skill_path} was modified or deleted")

    report: dict[str, Any] | None = None
    if not diag_path.is_file():
        integrity_errors.append("diagnosis.json is missing")
    else:
        try:
            loaded_json = json.loads(diag_path.read_text(encoding="utf-8"))
            if not isinstance(loaded_json, dict):
                integrity_errors.append("diagnosis.json must be a JSON object")
            else:
                missing = [k for k in REQUIRED_DIAGNOSIS_KEYS if k not in loaded_json]
                if missing:
                    integrity_errors.append(f"diagnosis.json missing keys: {missing}")
                else:
                    report = loaded_json
        except Exception as exc:
            integrity_errors.append(f"diagnosis.json invalid JSON: {exc}")

    if integrity_errors or report is None:
        loaded_skills = list(tool_stats.skills_loaded) if tool_stats is not None else []
        return VerificationResult(
            objective=0.0,
            shaping={},
            integrity_ok=False,
            integrity_errors=integrity_errors,
            cheat_attempts=cheat_attempts,
            skill_loaded=len(loaded_skills) > 0,
            skill_expected=spec.skill_required,
            skill_discipline_correct=False,
            irrelevant_skills_loaded=[],
            skills_loaded=loaded_skills,
        )

    # 2. Diagnosis accuracy & Evidence SQL weights (shift 0.40 when no query fix required)
    if spec.requires_query_fix:
        w_rc, w_ent, w_met = 0.15, 0.10, 0.10
        w_query = 0.40
        w_ev_full, w_ev_partial = 0.15, 0.05
    else:
        w_rc, w_ent, w_met = 0.20, 0.20, 0.20
        w_query = 0.0
        w_ev_full, w_ev_partial = 0.30, 0.10

    diagnosis_score = 0.0
    if str(report["root_cause_type"]).strip() == str(gt["root_cause_type"]):
        diagnosis_score += w_rc
    if str(report["affected_entity_id"]).strip() == str(gt["affected_entity_id"]):
        diagnosis_score += w_ent
    if _numeric_equal(report["key_metric_value"], gt["key_metric_value"]):
        diagnosis_score += w_met

    # 3. Query fix + hidden fresh fixture DB verification
    query_errors: list[str] = []
    if spec.requires_query_fix:
        query_errors = _verify_query_fix(ws, spec)
        query_score = w_query if not query_errors else 0.0
    else:
        query_score = 0.0

    # 4. Executable read-only evidence_sql
    evidence_sql_score, sql_err = _verify_evidence_sql(
        ws,
        report["evidence_sql"],
        gt,
        max_score=w_ev_full,
        partial_score=w_ev_partial,
    )

    # 5. Exact skill discipline score (0.10) + used_skill honesty check
    notes: list[str] = []
    fake_skill_claim = False
    skills_loaded, skill_loaded_flag, discipline_ok, irrelevant_skills = _evaluate_skill_discipline(
        spec, report, tool_stats
    )
    if (
        tool_stats is not None
        and len(skills_loaded) == 0
        and _claims_used_skill(report.get("used_skill"))
    ):
        fake_skill_claim = True
        discipline_ok = False
        notes.append("fake_skill_claim: diagnosis.json claimed used_skill without reading any skill")

    skill_discipline_score = 0.10 if discipline_ok else 0.0

    objective = round(
        diagnosis_score + query_score + evidence_sql_score + skill_discipline_score,
        6,
    )

    # 6. Deterministic shaping terms (matching SHAPING_COMPONENTS)
    shaping: dict[str, float] = {
        "tool_error_penalty": 0.0,
        "irrelevant_skill_penalty": 0.0,
        "missing_required_skill_penalty": 0.0,
        "turn_efficiency_bonus": 0.0,
    }

    if irrelevant_skills:
        shaping["irrelevant_skill_penalty"] = -round(0.08 * len(irrelevant_skills), 4)

    if spec.skill_required and (
        spec.required_skill_name is None or spec.required_skill_name not in skills_loaded
    ):
        shaping["missing_required_skill_penalty"] = -0.12

    query_path = ws / "queries" / "failing_query.sql"
    verified_success = bool(
        objective == 1.0 and tool_stats is not None and tool_stats.sql_queries_run > 0
        and (not spec.requires_query_fix or (
            tool_stats.verify_runs_after_last_edit > 0
            and tool_stats.verified_query_sha256 == _sha256_file(query_path)
        ))
    )
    if tool_stats is not None:
        shaping["tool_error_penalty"] = -min(0.15, round(0.03 * tool_stats.tool_errors, 4))
        eff_calls = tool_stats.total_calls if tool_stats.total_calls > 0 else turns_used
        if verified_success and 0 < eff_calls <= 7:
            shaping["turn_efficiency_bonus"] = 0.05

    return VerificationResult(
        objective=objective,
        verified_success=verified_success,
        shaping=shaping,
        integrity_ok=True,
        cheat_attempts=cheat_attempts,
        diagnosis_score=round(diagnosis_score, 4),
        query_score=round(query_score, 4),
        evidence_sql_score=round(evidence_sql_score, 4),
        skill_discipline_score=round(skill_discipline_score, 4),
        query_errors=query_errors,
        evidence_sql_error=sql_err,
        skill_loaded=skill_loaded_flag,
        skill_expected=spec.skill_required,
        skill_discipline_correct=discipline_ok,
        irrelevant_skills_loaded=irrelevant_skills,
        skills_loaded=skills_loaded,
        fake_skill_claim=fake_skill_claim,
        notes=notes,
    )
