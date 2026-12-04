#!/usr/bin/env python3
"""Random-Sample SQL & Oracle Pre-Flight Validator for Pi-Warehouse-RCA.

Directly executes failing_query.sql, Oracle gold_sql, EXPLAIN QUERY PLAN,
evidence_sql, and checks/verify_query.py against BOTH the materialized episode
SQLite warehouse.db AND the freshly seeded hidden fixture DB before finalizing
the Oracle or launching teacher/RL runs.

Usage:
  # Validate a random sample across all 10 scenarios x 3 domain packs:
  PYTHONPATH=. python3 scripts/validate_oracle_queries.py --sample-size 30 --seed 2026 --show-examples 5

  # Validate a random sample from a built dataset JSONL split:
  PYTHONPATH=. python3 scripts/validate_oracle_queries.py --dataset data/pi_warehouse_rca/eval_heldout.jsonl --sample-size 25
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pi_warehouse_rca.halo_env import StandaloneWarehouseEpisode  # noqa: E402
from pi_warehouse_rca.schemas import DOMAIN_PACKS, SCENARIO_TYPES  # noqa: E402
from pi_warehouse_rca.verifier import _build_hidden_fixture_db  # noqa: E402


def _exec_readonly(conn: sqlite3.Connection, sql: str) -> dict[str, Any]:
    try:
        plan_rows = conn.execute("EXPLAIN QUERY PLAN " + sql).fetchall()
        plan = [str(r[3]) for r in plan_rows]
        rows = conn.execute(sql).fetchall()
        return {
            "ok": True,
            "row_count": len(rows),
            "sample_rows": [list(r) for r in rows[:3]],
            "plan": plan,
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "row_count": 0,
            "sample_rows": [],
            "plan": [],
            "error": str(exc),
        }


def _build_hidden_db(spec: Any) -> sqlite3.Connection:
    gt = spec.ground_truth
    pack = DOMAIN_PACKS[spec.domain_pack]
    conn = sqlite3.connect(":memory:")
    populate_warehouse_db(
        conn,
        pack=pack,
        rng=random.Random(spec.seed + 999983),
        target_month=gt["target_month"],
        target_wh=gt["target_wh"],
        target_product_idx=int(gt["target_product_idx"]),
        target_category_idx=int(gt["target_category_idx"]),
    )
    return conn


def _validate_one(task: dict[str, Any]) -> dict[str, Any]:
    seed = int(task["seed"])
    domain_pack = str(task["domain_pack"])
    scenario_type = str(task["scenario_type"])
    grounding = task.get("grounding_context") or task.get("grounding_hint")

    issues: list[str] = []
    with StandaloneWarehouseEpisode(
        seed=seed,
        domain_pack=domain_pack,
        scenario_type=scenario_type,
        grounding_context=grounding,
    ) as ep:
        spec = ep.spec
        gt = spec.ground_truth
        db_path = ep.workspace_dir / "warehouse.db"

        ep_conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=3.0)
        hidden_conn = _build_hidden_fixture_db(spec)
        try:
            failing_ep = _exec_readonly(ep_conn, gt["failing_sql"])
            gold_ep = _exec_readonly(ep_conn, gt["gold_sql"])
            gold_hidden = _exec_readonly(hidden_conn, gt["gold_sql"])
            evidence_ep = _exec_readonly(ep_conn, spec.gold_diagnosis["evidence_sql"])
        finally:
            ep_conn.close()
            hidden_conn.close()

        # Check 1: Oracle gold_sql MUST execute cleanly with rows on BOTH DBs
        if not gold_ep["ok"] or gold_ep["row_count"] == 0:
            issues.append(f"gold_sql failed on episode DB: {gold_ep['error'] or '0 rows'}")
        if not gold_hidden["ok"] or gold_hidden["row_count"] == 0:
            issues.append(f"gold_sql failed on hidden DB: {gold_hidden['error'] or '0 rows'}")

        # Check 2: evidence_sql MUST execute cleanly with rows on episode DB
        if not evidence_ep["ok"] or evidence_ep["row_count"] == 0:
            issues.append(f"evidence_sql failed on episode DB: {evidence_ep['error'] or '0 rows'}")

        # Check 3: On requires_query_fix tasks, unpatched failing_sql MUST differ or fail or SCAN
        if spec.requires_query_fix:
            if gt.get("require_indexed_orders_scan"):
                orders_tbl = gt["orders_table"]
                gold_uses_idx = any(
                    "SEARCH " in step and "USING INDEX" in step
                    for step in gold_ep["plan"]
                )
                failing_scans = any(
                    step.startswith("SCAN ")
                    for step in failing_ep["plan"]
                )
                if not gold_uses_idx:
                    issues.append(f"gold_sql did not use index on {orders_tbl}: {gold_ep['plan']}")
                if not failing_scans:
                    issues.append(f"failing_sql did not trigger SCAN on {orders_tbl}: {failing_ep['plan']}")
            else:
                if failing_ep["ok"] and failing_ep["sample_rows"] == gold_ep["sample_rows"] and failing_ep["row_count"] == gold_ep["row_count"]:
                    issues.append("failing_sql produced identical rows to gold_sql (bug not observable)")

        # Check 4: Full Pi-tool gold run + checks/verify_query.py + grade_workspace == 1.0
        ep.step_tool("read", {"path": "COMPLAINT.md"})
        if spec.skill_required and spec.required_skill_name:
            ep.step_tool("read", {"path": f".pi/skills/{spec.required_skill_name}/SKILL.md"})
        for ge in spec.gold_edits:
            er = ep.step_tool("edit", {"path": ge.path, "old_text": ge.old_text, "new_text": ge.new_text})
            if not er.ok:
                issues.append(f"gold edit failed: {er.error}")
        vr = ep.step_tool("bash", {"command": "python3 checks/verify_query.py"})
        if not vr.ok:
            issues.append(f"checks/verify_query.py failed after gold edit: {vr.error}")
        ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(spec.gold_diagnosis, indent=2)})
        grade = ep.grade()
        if not grade.integrity_ok or grade.objective != 1.0:
            issues.append(
                f"Oracle grade failed: objective={grade.objective}, integrity={grade.integrity_ok}, "
                f"query_errors={grade.query_errors}, integrity_errors={grade.integrity_errors}"
            )

        return {
            "scenario_id": spec.scenario_id,
            "seed": seed,
            "domain_pack": domain_pack,
            "scenario_type": scenario_type,
            "skill_required": spec.skill_required,
            "requires_query_fix": spec.requires_query_fix,
            "passed": len(issues) == 0,
            "issues": issues,
            "failing_ep": failing_ep,
            "gold_ep": gold_ep,
            "gold_hidden": gold_hidden,
            "evidence_ep": evidence_ep,
            "oracle_objective": grade.objective,
            "affected_entity_id": spec.gold_diagnosis["affected_entity_id"],
            "key_metric_value": spec.gold_diagnosis["key_metric_value"],
        }


def _build_random_tasks(sample_size: int, rng_seed: int) -> list[dict[str, Any]]:
    rng = random.Random(rng_seed)
    packs = list(DOMAIN_PACKS.keys())
    tasks: list[dict[str, Any]] = []
    # Guarantee full coverage of all 10 scenario types across all 3 packs first
    idx = 0
    while len(tasks) < sample_size:
        pack = packs[idx % len(packs)]
        stype = SCENARIO_TYPES[idx % len(SCENARIO_TYPES)]
        tasks.append(
            {
                "seed": rng.randint(1000, 999999),
                "domain_pack": pack,
                "scenario_type": stype,
            }
        )
        idx += 1
    return tasks


def main() -> int:
    parser = argparse.ArgumentParser(description="Random-sample live SQLite & Oracle query validator.")
    parser.add_argument("--dataset", type=str, default=None, help="Optional dataset JSONL to sample from.")
    parser.add_argument("--sample-size", type=int, default=30, help="Number of scenarios to sample & validate.")
    parser.add_argument("--seed", type=int, default=2026, help="Random sampling seed.")
    parser.add_argument("--show-examples", type=int, default=5, help="Print N detailed before/after SQL examples.")
    parser.add_argument(
        "--report-out",
        type=str,
        default="reports/oracle_sql_audit.json",
        help="Path to write full JSON audit report.",
    )
    args = parser.parse_args()

    if args.dataset:
        rows = [
            json.loads(line)
            for line in Path(args.dataset).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        rng = random.Random(args.seed)
        k = min(args.sample_size, len(rows))
        tasks = rng.sample(rows, k)
    else:
        tasks = _build_random_tasks(args.sample_size, args.seed)

    results = [_validate_one(t) for t in tasks]
    passed = sum(1 for r in results if r["passed"])
    failed = len(results) - passed

    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": args.dataset or "random_across_all_packs_and_scenarios",
        "sampling_seed": args.seed,
        "total_sampled": len(results),
        "passed": passed,
        "failed": failed,
        "pass_rate": round(passed / max(1, len(results)), 4),
        "failures": [r for r in results if not r["passed"]],
        "results": results,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 78)
    print(f"Oracle & Live SQLite Query Audit | sampled={len(results)} | passed={passed} | failed={failed}")
    print(f"Report saved to: {out_path}")
    print("=" * 78)
    for ex in results[: args.show_examples]:
        print(f"\n[{ex['scenario_id']}] skill_req={ex['skill_required']} | fix_req={ex['requires_query_fix']} | PASS={ex['passed']}")
        print(f"  Affected Entity : {ex['affected_entity_id']} | Key Metric: {ex['key_metric_value']}")
        print(f"  Failing SQL (ep): ok={ex['failing_ep']['ok']} rows={ex['failing_ep']['row_count']} sample={ex['failing_ep']['sample_rows'][:2]} err={ex['failing_ep']['error']}")
        print(f"  Oracle SQL  (ep): ok={ex['gold_ep']['ok']} rows={ex['gold_ep']['row_count']} sample={ex['gold_ep']['sample_rows'][:2]}")
        print(f"  Oracle SQL (hid): ok={ex['gold_hidden']['ok']} rows={ex['gold_hidden']['row_count']} sample={ex['gold_hidden']['sample_rows'][:2]}")
        print(f"  Evidence SQL    : ok={ex['evidence_ep']['ok']} rows={ex['evidence_ep']['row_count']} sample={ex['evidence_ep']['sample_rows'][:2]}")
        if ex["scenario_type"] == "missing_index_non_sargable_scan":
            print(f"  Plan (failing)  : {ex['failing_ep']['plan']}")
            print(f"  Plan (oracle)   : {ex['gold_ep']['plan']}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
