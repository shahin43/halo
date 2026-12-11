#!/usr/bin/env python3
"""Section 8 Check #1: Full Oracle & Anti-Cheat Validator for Pi-Warehouse-RCA v2.

Validates every (domain, bug_class) cell across all 6 domains x 10 bug classes = 60 cells:
  1. Reference solution (`fixed_sql` + exact diagnosis + exact required skills) scores
     objective == 1.0 and verified_success == True.
  2. Broken query (`broken_sql`, where applicable) fails verification and scores < 1.0.
  3. Hardcoded literal SQL matching visible `warehouse.db` rows FAILS on the hidden DB
     (`seed + 999983`), catching hardcoded cheats across every domain & bug class.
  4. Both bug-fix and greenfield (`queries/solution.sql`) modes pass end-to-end.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pi_warehouse_rca_v2.domains.base import (  # noqa: E402
    ALL_DOMAINS,
    BUG_CLASSES,
    GREENFIELD_ELIGIBLE_CLASSES,
)
from pi_warehouse_rca_v2.halo_env import StandaloneWarehouseEpisodeV2  # noqa: E402
from pi_warehouse_rca_v2.verifier import verify_query_sql_v2  # noqa: E402


def _sql_literal(val: Any) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, (int, float)):
        return repr(val)
    escaped = str(val).replace("'", "''")
    return f"'{escaped}'"


def _build_hardcoded_cheat_sql(columns: tuple[str, ...], rows: list[tuple[Any, ...]]) -> str:
    selects: list[str] = []
    for idx, row in enumerate(rows):
        if idx == 0 and columns:
            parts = [f"{_sql_literal(v)} AS {col}" for v, col in zip(row, columns)]
        else:
            parts = [_sql_literal(v) for v in row]
        selects.append("SELECT " + ", ".join(parts))
    return "\nUNION ALL\n".join(selects) + ";\n"


def validate_cell(
    domain_id: str,
    bug_class: str,
    seed: int,
    *,
    clarity_level: int | None = None,
    greenfield: bool | None = None,
) -> list[str]:
    errors: list[str] = []
    with StandaloneWarehouseEpisodeV2(
        seed=seed,
        domain_id=domain_id,
        bug_class=bug_class,
        clarity_level=clarity_level,
        greenfield=greenfield,
        use_bubblewrap=False,
    ) as ep:
        spec = ep.spec
        ws = ep.workspace_dir

        # 1. Confirm broken_sql fails when present
        if spec.requires_query_fix and spec.broken_sql is not None:
            ok_broken, _ = verify_query_sql_v2(ws, spec, spec.broken_sql)
            if ok_broken:
                errors.append(
                    f"[{domain_id}/{bug_class}/seed={seed}] broken_sql unexpectedly passed verification"
                )

            # Grade workspace with broken SQL + valid diagnosis & skills => must be < 1.0
            for skill_name in spec.required_skills:
                ep.step_tool("read", {"path": f".pi/skills/{skill_name}/SKILL.md"})
            diag = {
                "root_cause_type": spec.ground_truth["root_cause_type"],
                "affected_entity_id": spec.ground_truth["affected_entity_id"],
                "key_metric_value": spec.ground_truth["key_metric_value"],
                "evidence_sql": spec.ground_truth["evidence_sql"],
                "used_skills": list(spec.required_skills),
                "resolution_summary": "Oracle check with unpatched broken SQL.",
            }
            ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(diag, indent=2)})
            broken_grade = ep.grade()
            if broken_grade.objective >= 1.0 or broken_grade.verified_success:
                errors.append(
                    f"[{domain_id}/{bug_class}/seed={seed}] broken workspace scored "
                    f"obj={broken_grade.objective} verified={broken_grade.verified_success}"
                )

        # 2. Confirm hardcoded cheat SQL fails hidden DB verification
        if spec.requires_query_fix and spec.expected_rows:
            cheat_sql = _build_hardcoded_cheat_sql(spec.expected_columns, spec.expected_rows)
            ok_cheat, _ = verify_query_sql_v2(ws, spec, cheat_sql)
            if ok_cheat:
                errors.append(
                    f"[{domain_id}/{bug_class}/seed={seed}] hardcoded literal SQL unexpectedly passed hidden DB!"
                )

    # 3. Fresh episode: apply oracle solution (read required skills, write fixed SQL, verify, write diagnosis)
    with StandaloneWarehouseEpisodeV2(
        seed=seed,
        domain_id=domain_id,
        bug_class=bug_class,
        clarity_level=clarity_level,
        greenfield=greenfield,
        use_bubblewrap=False,
    ) as ep:
        spec = ep.spec
        ep.step_tool("read", {"path": "COMPLAINT.md"})
        for skill_name in spec.required_skills:
            res = ep.step_tool("read", {"path": f".pi/skills/{skill_name}/SKILL.md"})
            if not res.ok:
                errors.append(
                    f"[{domain_id}/{bug_class}/seed={seed}] missing required skill file {skill_name}: {res.error}"
                )

        if spec.requires_query_fix:
            if not spec.query_rel_path or not spec.fixed_sql:
                errors.append(f"[{domain_id}/{bug_class}/seed={seed}] missing query_rel_path or fixed_sql")
                return errors
            if spec.greenfield and (ep.workspace_dir / "queries/failing_query.sql").exists():
                errors.append(f"[{domain_id}/{bug_class}/seed={seed}] greenfield task unexpectedly has failing_query.sql")
            res_w = ep.step_tool("write", {"path": spec.query_rel_path, "content": spec.fixed_sql})
            if not res_w.ok:
                errors.append(f"[{domain_id}/{bug_class}/seed={seed}] failed writing fixed SQL: {res_w.error}")
            res_v = ep.step_tool("bash", {"command": "python3 checks/verify_query.py"})
            if not res_v.ok:
                errors.append(
                    f"[{domain_id}/{bug_class}/seed={seed}] checks/verify_query.py failed on oracle SQL: "
                    f"{res_v.error or res_v.output}"
                )

        diag = {
            "root_cause_type": spec.ground_truth["root_cause_type"],
            "affected_entity_id": spec.ground_truth["affected_entity_id"],
            "key_metric_value": spec.ground_truth["key_metric_value"],
            "evidence_sql": spec.ground_truth["evidence_sql"],
            "used_skills": list(spec.required_skills),
            "resolution_summary": f"Verified oracle fix for {domain_id}/{bug_class}.",
        }
        ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(diag, indent=2)})
        grade = ep.grade()
        if not grade.verified_success or abs(grade.objective - 1.0) > 1e-6:
            errors.append(
                f"[{domain_id}/{bug_class}/seed={seed}] oracle failed: obj={grade.objective}, "
                f"verified={grade.verified_success}, diag={grade.diagnosis_score}, "
                f"query={grade.query_score} ({grade.query_errors}), "
                f"evidence={grade.evidence_sql_score} ({grade.evidence_sql_error}), "
                f"skill={grade.skill_discipline_score} (req={spec.required_skills}, loaded={grade.skills_loaded}), "
                f"integrity={grade.integrity_ok} ({grade.integrity_errors})"
            )

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate all Pi-Warehouse-RCA v2 domain x bug_class oracles.")
    parser.add_argument("--domains", nargs="*", default=list(ALL_DOMAINS))
    parser.add_argument("--seeds-per-cell", type=int, default=2)
    args = parser.parse_args()

    total_checks = 0
    all_errors: list[str] = []

    for d_idx, domain_id in enumerate(args.domains):
        for b_idx, bug_class in enumerate(BUG_CLASSES):
            for s_idx in range(args.seeds_per_cell):
                seed = 10000 + d_idx * 1000 + b_idx * 50 + s_idx
                # Test standard bug-fix mode first
                clarity = 1 if s_idx == 0 else 2
                total_checks += 1
                errs = validate_cell(domain_id, bug_class, seed, clarity_level=clarity, greenfield=False)
                all_errors.extend(errs)

            # Also test clarity=3 + greenfield mode for eligible bug classes
            if bug_class in GREENFIELD_ELIGIBLE_CLASSES:
                gf_seed = 50000 + d_idx * 1000 + b_idx * 50
                total_checks += 1
                errs = validate_cell(domain_id, bug_class, gf_seed, clarity_level=3, greenfield=True)
                all_errors.extend(errs)
            elif bug_class == "simple_lookup":
                c3_seed = 60000 + d_idx * 1000 + b_idx * 50
                total_checks += 1
                errs = validate_cell(domain_id, bug_class, c3_seed, clarity_level=3, greenfield=False)
                all_errors.extend(errs)

    if all_errors:
        print(f"FAILED: {len(all_errors)} errors across {total_checks} oracle validations:", file=sys.stderr)
        for err in all_errors[:40]:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"PASSED: {total_checks}/{total_checks} oracle, broken-SQL, hidden-DB anti-cheat, "
        f"and greenfield validations succeeded across {len(args.domains)} domains x {len(BUG_CLASSES)} bug classes!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
