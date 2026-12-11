"""Deterministic v2 workspace & SQLite scenario generator for Pi-Warehouse-RCA v2."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from pi_warehouse_rca_v2.domains import get_all_domains, get_domain
from pi_warehouse_rca_v2.domains.base import (
    BUG_CLASSES,
    DomainTaskContent,
    ScenarioSpecV2,
    compute_required_skills,
    resolve_clarity_and_greenfield,
)
from pi_warehouse_rca_v2.prompt import build_system_prompt_v2
from pi_warehouse_rca_v2.skills import select_workspace_skills


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_cell(val: Any) -> str:
    """Canonical string for a SQL result cell, normalizing int/float to 5 decimals."""
    if val is None:
        return "NULL"
    if isinstance(val, bool):
        return f"B:{int(val)}"
    if isinstance(val, (int, float)):
        fval = float(val)
        if abs(fval) < 1e-9:
            fval = 0.0
        return f"N:{round(fval, 5):.5f}"
    return f"S:{val}"


def _rows_digest(rows: list[tuple[Any, ...]]) -> str:
    """Compute leak-free SHA-256 digest over canonicalized query result rows."""
    payload = [
        [_canonical_cell(cell) for cell in row]
        for row in rows
    ]
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _build_verify_query_script(task: DomainTaskContent) -> str:
    """Generate workspace-local `checks/verify_query.py` without leaking expected answer rows."""
    if not task.requires_query_fix or task.query_rel_path is None:
        return '''"""Read-only SQL verification helper for Pi-Warehouse-RCA v2."""

from __future__ import annotations


def main() -> int:
    print("OK: This ticket is a direct read-only lookup; no SQL file fix is required.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

    expected_cols_literal = repr(tuple(task.expected_columns))
    expected_row_count = len(task.expected_rows)
    expected_digest = _rows_digest(task.expected_rows)
    query_rel_path = task.query_rel_path
    require_index = bool(task.require_index_plan)
    index_table_hint = task.index_table_hint
    index_name_hint = task.index_name_hint

    return f'''"""Read-only SQL verification helper for Pi-Warehouse-RCA v2."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

QUERY_REL_PATH = {query_rel_path!r}
EXPECTED_COLUMNS = {expected_cols_literal}
EXPECTED_ROW_COUNT = {expected_row_count!r}
EXPECTED_ROWS_SHA256 = {expected_digest!r}
REQUIRE_INDEX_PLAN = {require_index!r}
INDEX_TABLE_HINT = {index_table_hint!r}
INDEX_NAME_HINT = {index_name_hint!r}

FORBIDDEN = re.compile(
    r"\\b(INSERT|UPDATE|DELETE|DROP|ALTER|ATTACH|DETACH|CREATE|REPLACE|VACUUM|PRAGMA)\\b",
    re.IGNORECASE,
)


def _canonical_cell(val: Any) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, bool):
        return f"B:{{int(val)}}"
    if isinstance(val, (int, float)):
        fval = float(val)
        if abs(fval) < 1e-9:
            fval = 0.0
        return f"N:{{round(fval, 5):.5f}}"
    return f"S:{{val}}"


def _rows_digest(rows: list[tuple[Any, ...]]) -> str:
    payload = [[_canonical_cell(c) for c in r] for r in rows]
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    db_path = root / "warehouse.db"
    sql_path = root / QUERY_REL_PATH

    if not db_path.is_file():
        print("FAIL: warehouse.db is missing.", file=sys.stderr)
        return 1
    if not sql_path.is_file():
        print(f"FAIL: {{QUERY_REL_PATH}} is missing.", file=sys.stderr)
        return 1

    sql = sql_path.read_text(encoding="utf-8").strip()
    if not sql:
        print(f"FAIL: {{QUERY_REL_PATH}} is empty.", file=sys.stderr)
        return 1
    if FORBIDDEN.search(sql):
        print(
            f"FAIL: {{QUERY_REL_PATH}} must be a read-only SELECT/WITH query (no mutating SQL or PRAGMA).",
            file=sys.stderr,
        )
        return 1

    conn = sqlite3.connect(f"file:{{db_path}}?mode=ro", uri=True, timeout=3.0)
    try:
        plan = conn.execute("EXPLAIN QUERY PLAN " + sql).fetchall()
        cur = conn.execute(sql)
        actual_cols = tuple(d[0] for d in (cur.description or ()))
        rows = cur.fetchall()
    except Exception as exc:
        print(f"FAIL: SQL execution error: {{exc}}", file=sys.stderr)
        return 1
    finally:
        conn.close()

    plan_details = [str(step[3]) for step in plan]
    print("EXPLAIN QUERY PLAN:")
    for detail in plan_details:
        print("  ", detail)
    print(f"COLUMNS: {{actual_cols}}")
    print(f"ROWS_RETURNED: {{len(rows)}}")
    for row in rows[:5]:
        print("  SAMPLE:", row)

    if not rows:
        print("FAIL: Query returned 0 rows.", file=sys.stderr)
        return 1

    if actual_cols != EXPECTED_COLUMNS:
        print(
            f"FAIL: Column mismatch. Expected {{EXPECTED_COLUMNS}}, got {{actual_cols}}.",
            file=sys.stderr,
        )
        return 1

    if len(rows) != EXPECTED_ROW_COUNT:
        print(
            f"FAIL: Row count mismatch. Expected {{EXPECTED_ROW_COUNT}} rows, got {{len(rows)}}.",
            file=sys.stderr,
        )
        return 1

    if _rows_digest(rows) != EXPECTED_ROWS_SHA256:
        print(
            "FAIL: Query result values or row ordering do not match expected output.",
            file=sys.stderr,
        )
        return 1

    if REQUIRE_INDEX_PLAN:
        has_index_search = any(
            step.strip().startswith("SEARCH ")
            and ("USING INDEX" in step or "USING COVERING INDEX" in step)
            for step in plan_details
        )
        if INDEX_TABLE_HINT:
            bad_scan = any(
                re.search(rf"^\\s*SCAN\\s+{{re.escape(INDEX_TABLE_HINT)}}\\b", step, re.IGNORECASE)
                for step in plan_details
            )
        else:
            bad_scan = any(step.strip().startswith("SCAN ") for step in plan_details)
        if bad_scan or not has_index_search:
            hint = INDEX_NAME_HINT or "date index"
            print(
                f"FAIL: Query plan does not use required index ({{hint}}) on "
                f"{{INDEX_TABLE_HINT or 'target table'}}.",
                file=sys.stderr,
            )
            return 1

    print(f"OK: {{QUERY_REL_PATH}} passed columns, rows, and query-plan verification.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _build_deliverables_section(task: DomainTaskContent) -> str:
    if task.requires_query_fix and task.query_rel_path == "queries/solution.sql":
        query_line = (
            "- Author the new SQL query in `queries/solution.sql` using `write` and verify it via "
            "`python3 checks/verify_query.py` after your final edit.\n"
        )
    elif task.requires_query_fix:
        query_line = (
            f"- Fix `{task.query_rel_path}` using `edit` and verify it via "
            "`python3 checks/verify_query.py` after your final edit.\n"
        )
    else:
        query_line = (
            "- No SQL file edit is required for this ticket (direct read-only lookup).\n"
        )

    bug_list = ", ".join(BUG_CLASSES)
    return (
        "## Deliverables\n"
        f"{query_line}"
        f"- Choose `root_cause_type` from this exact canonical set: {bug_list}.\n"
        "- Write `diagnosis.json` with this exact JSON object schema:\n"
        "```json\n"
        "{\n"
        '  "root_cause_type": "<canonical bug class from the list above>",\n'
        '  "affected_entity_id": "<exact entity ID or label requested above>",\n'
        '  "key_metric_value": 0,\n'
        '  "evidence_sql": "<read-only SELECT returning affected_entity_id and key_metric_value in the same row>",\n'
        '  "used_skills": ["<exact skill name(s) loaded from .pi/skills/, or [] if none loaded>"],\n'
        '  "resolution_summary": "<concise 1-2 sentence explanation>"\n'
        "}\n"
        "```\n"
        "- Do NOT modify `warehouse.db`, `checks/verify_query.py`, or any file under `.pi/skills/`.\n"
    )


def _render_complaint_md(
    task: DomainTaskContent,
    *,
    seed: int,
    grounding_context: str | None = None,
) -> str:
    channels = (
        "[Slack #data-ops]",
        "[Finance Escalation]",
        "[PagerDuty BI Alert]",
        "[Jira ANALYTICS]",
        "[Ops Lead Email]",
    )
    channel_tag = channels[seed % len(channels)]

    parts: list[str] = [
        f"**Channel:** {channel_tag} | **Ticket Ref:** `INC-V2-{seed}`\n",
        f"# {task.complaint_title}\n",
        f"**Affected Report:** {task.report_name}\n",
        f"## Details\n{task.complaint_body.strip()}\n",
    ]
    if grounding_context and str(grounding_context).strip():
        parts.append(f"## Escalation Context\n{str(grounding_context).strip()}\n")
    parts.append(_build_deliverables_section(task))
    return "\n".join(parts)


def generate_scenario_v2(
    workspace_dir: str | Path,
    *,
    seed: int,
    domain_id: str,
    bug_class: str | None = None,
    clarity_level: int | None = None,
    greenfield: bool | None = None,
    grounding_context: str | None = None,
) -> ScenarioSpecV2:
    """Materialize a complete v2 workspace on disk and return its immutable ScenarioSpecV2."""
    chosen_bug_class = (
        bug_class
        if bug_class is not None
        else BUG_CLASSES[seed % len(BUG_CLASSES)]
    )
    if chosen_bug_class not in BUG_CLASSES:
        raise ValueError(
            f"Unknown bug_class '{chosen_bug_class}'. Valid: {BUG_CLASSES}"
        )

    clarity, is_greenfield = resolve_clarity_and_greenfield(
        bug_class=chosen_bug_class,
        seed=seed,
        clarity_level=clarity_level,
        greenfield=greenfield,
    )

    all_domains = get_all_domains()
    domain = get_domain(domain_id)
    skill_docs, distractor_names = select_workspace_skills(all_domains, domain_id, seed)

    ws = Path(workspace_dir)
    ws.mkdir(parents=True, exist_ok=True)
    queries_dir = ws / "queries"
    checks_dir = ws / "checks"
    queries_dir.mkdir(parents=True, exist_ok=True)
    checks_dir.mkdir(parents=True, exist_ok=True)

    db_path = ws / "warehouse.db"
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        meta = domain.populate_db(conn, seed=seed, bug_class=chosen_bug_class)
        task = domain.build_task(
            conn,
            seed=seed,
            bug_class=chosen_bug_class,
            clarity_level=clarity,
            greenfield=is_greenfield,
            meta=meta,
        )
    finally:
        conn.close()

    # Materialize selected skills and record SHA-256 hashes
    file_hashes: dict[str, str] = {}
    for skill in skill_docs:
        spath = ws / skill.rel_path
        spath.parent.mkdir(parents=True, exist_ok=True)
        spath.write_text(skill.content, encoding="utf-8")
        file_hashes[skill.rel_path] = _sha256_file(spath)

    # Materialize queries/failing_query.sql iff broken_sql is present (none for greenfield / lookup)
    failing_sql_path = queries_dir / "failing_query.sql"
    if task.broken_sql is not None:
        failing_sql_path.write_text(task.broken_sql, encoding="utf-8")
    elif failing_sql_path.exists():
        failing_sql_path.unlink()

    # Materialize checks/verify_query.py
    verify_path = checks_dir / "verify_query.py"
    verify_path.write_text(_build_verify_query_script(task), encoding="utf-8")

    # Materialize COMPLAINT.md and AGENTS.md
    complaint_md = _render_complaint_md(
        task,
        seed=seed,
        grounding_context=grounding_context,
    )
    (ws / "COMPLAINT.md").write_text(complaint_md, encoding="utf-8")
    (ws / "AGENTS.md").write_text(
        "# Workspace Agent Instructions\n\n" + build_system_prompt_v2(skill_docs) + "\n",
        encoding="utf-8",
    )

    file_hashes["warehouse.db"] = _sha256_file(db_path)
    file_hashes["checks/verify_query.py"] = _sha256_file(verify_path)

    required_skills = compute_required_skills(
        domain_skill_name=domain.skill_name,
        bug_class=chosen_bug_class,
        clarity_level=task.clarity_level,
        greenfield=task.greenfield,
    )

    merged_meta: dict[str, Any] = dict(meta)
    merged_meta.update(task.ground_truth_meta)

    ground_truth: dict[str, Any] = {
        "root_cause_type": chosen_bug_class,
        "affected_entity_id": task.affected_entity_id,
        "key_metric_value": task.key_metric_value,
        "evidence_sql": task.evidence_sql,
        "target_ym": merged_meta.get("target_ym"),
        "target_start": merged_meta.get("target_start"),
        "target_next": merged_meta.get("target_next"),
        "meta": merged_meta,
    }

    scenario_id = (
        f"{domain_id}_{chosen_bug_class}_c{task.clarity_level}_"
        f"{'gf' if task.greenfield else 'fix'}_{seed}"
    )

    return ScenarioSpecV2(
        scenario_id=scenario_id,
        seed=seed,
        domain_id=domain_id,
        bug_class=chosen_bug_class,
        clarity_level=task.clarity_level,
        greenfield=task.greenfield,
        requires_query_fix=task.requires_query_fix,
        query_rel_path=task.query_rel_path,
        required_skills=required_skills,
        workspace_skills=tuple(s.name for s in skill_docs),
        distractor_skills=distractor_names,
        domain_skill_name=domain.skill_name,
        require_index_plan=task.require_index_plan,
        index_table_hint=task.index_table_hint,
        index_name_hint=task.index_name_hint,
        expected_columns=task.expected_columns,
        expected_rows=list(task.expected_rows),
        broken_sql=task.broken_sql,
        fixed_sql=task.fixed_sql,
        ground_truth=ground_truth,
        file_hashes=file_hashes,
    )


__all__ = [
    "generate_scenario_v2",
]
