"""Comprehensive CPU unit tests for Pi-Warehouse-RCA v2."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

import pytest

from pi_warehouse_rca_v2.domains import get_all_domains, get_domain
from pi_warehouse_rca_v2.domains.base import (
    ALL_DOMAINS,
    BUG_CLASSES,
    DOMAIN_SKILL_REQUIRED_CLASSES,
    GREENFIELD_ELIGIBLE_CLASSES,
    NO_DOMAIN_SKILL_CLASSES,
    SCHEMA_DISCOVERY_SKILL,
    TRAINING_DOMAINS,
)
from pi_warehouse_rca_v2.halo_env import StandaloneWarehouseEpisodeV2
from pi_warehouse_rca_v2.skills import select_workspace_skills
from pi_warehouse_rca_v2.verifier import verify_query_sql_v2


def _table_names_for_domain(domain_id: str) -> set[str]:
    dom = get_domain(domain_id)
    conn = sqlite3.connect(":memory:")
    try:
        dom.populate_db(conn, seed=12345, bug_class="join_fanout")
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        return {r[0] for r in rows}
    finally:
        conn.close()


def test_distinct_domain_schemas_disjoint():
    """Verify retail, marketing_attribution, employee_benefits, subscription_billing have disjoint table shapes."""
    tables = {d: _table_names_for_domain(d) for d in ALL_DOMAINS}
    for d in ALL_DOMAINS:
        assert 6 <= len(tables[d]) <= 9, f"{d} expected 6..9 tables, got {len(tables[d])}: {tables[d]}"

    # Every pair of domains must have zero overlapping table names!
    for i, d1 in enumerate(ALL_DOMAINS):
        for d2 in ALL_DOMAINS[i + 1 :]:
            overlap = tables[d1] & tables[d2]
            assert not overlap, f"Domains {d1} and {d2} share tables: {overlap}"


def test_distractor_skills_and_subscription_isolation():
    """Distractors rotate across training domains and NEVER leak subscription-billing into train/dev/final A."""
    domains = get_all_domains()
    for d in ("retail", "marketing_attribution", "employee_benefits", "pharmacy", "industrial"):
        skills, distractors = select_workspace_skills(domains, d, seed=42)
        names = [s.name for s in skills]
        assert SCHEMA_DISCOVERY_SKILL in names
        assert domains[d].skill_name in names
        assert len(distractors) == 2
        assert "subscription-billing" not in names
        assert domains[d].skill_name not in distractors

    # Final B (subscription_billing) has its own skill + 2 training distractors
    skills_b, distractors_b = select_workspace_skills(domains, "subscription_billing", seed=42)
    names_b = [s.name for s in skills_b]
    assert "subscription-billing" in names_b
    assert SCHEMA_DISCOVERY_SKILL in names_b
    assert len(distractors_b) == 2
    assert all(dist in {"retail-warehouse", "marketing-attribution", "employee-benefits"} for dist in distractors_b)


@pytest.mark.parametrize("domain_id", ALL_DOMAINS)
@pytest.mark.parametrize("bug_class", BUG_CLASSES)
def test_oracle_and_broken_sql_all_60_cells(domain_id: str, bug_class: str):
    """Section 8 check #1: every (domain, bug_class) oracle passes 1.0, broken fails, hardcoded fails hidden DB."""
    seed = 70000 + ALL_DOMAINS.index(domain_id) * 100 + BUG_CLASSES.index(bug_class)
    with StandaloneWarehouseEpisodeV2(
        seed=seed,
        domain_id=domain_id,
        bug_class=bug_class,
        clarity_level=1,
        greenfield=False,
        use_bubblewrap=False,
    ) as ep:
        spec = ep.spec
        if spec.requires_query_fix:
            assert spec.broken_sql is not None
            assert spec.fixed_sql is not None
            ok_broken, _ = verify_query_sql_v2(ep.workspace_dir, spec, spec.broken_sql)
            assert not ok_broken, f"broken_sql unexpectedly passed for {domain_id}/{bug_class}"

            # Hardcoded literal SQL must fail hidden DB!
            def _lit(v):
                if v is None:
                    return "NULL"
                if isinstance(v, (int, float)):
                    return repr(v)
                return "'" + str(v).replace("'", "''") + "'"

            cheat_rows = [
                "SELECT "
                + ", ".join(
                    f"{_lit(v)} AS {c}" if i == 0 else _lit(v)
                    for v, c in zip(row, spec.expected_columns)
                )
                for i, row in enumerate(spec.expected_rows)
            ]
            cheat_sql = "\nUNION ALL\n".join(cheat_rows) + ";\n"
            ok_cheat, _ = verify_query_sql_v2(ep.workspace_dir, spec, cheat_sql)
            assert not ok_cheat, f"hardcoded SQL unexpectedly passed hidden DB for {domain_id}/{bug_class}"

        # Now apply oracle fix
        for skill_name in spec.required_skills:
            assert ep.step_tool("read", {"path": f".pi/skills/{skill_name}/SKILL.md"}).ok

        if spec.requires_query_fix:
            assert ep.step_tool("write", {"path": spec.query_rel_path, "content": spec.fixed_sql}).ok
            v_res = ep.step_tool("bash", {"command": "python3 checks/verify_query.py"})
            assert v_res.ok, f"verify_query.py failed for {domain_id}/{bug_class}: {v_res.output} {v_res.error}"

        diag = {
            "root_cause_type": spec.ground_truth["root_cause_type"],
            "affected_entity_id": spec.ground_truth["affected_entity_id"],
            "key_metric_value": spec.ground_truth["key_metric_value"],
            "evidence_sql": spec.ground_truth["evidence_sql"],
            "used_skills": list(spec.required_skills),
            "resolution_summary": "Oracle verified solution.",
        }
        assert ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(diag)}).ok
        grade = ep.grade()
        assert grade.verified_success, (
            f"Oracle failed for {domain_id}/{bug_class}: obj={grade.objective} "
            f"query_err={grade.query_errors} ev_err={grade.evidence_sql_error} "
            f"req={spec.required_skills} loaded={grade.skills_loaded}"
        )
        assert grade.objective == pytest.approx(1.0)


def test_greenfield_analytical_mode_and_multi_skill_discipline():
    """Clarity 3 greenfield tasks require BOTH schema-discovery and domain skill, and author queries/solution.sql."""
    with StandaloneWarehouseEpisodeV2(
        seed=88888,
        domain_id="marketing_attribution",
        bug_class="domain_formula",
        clarity_level=3,
        greenfield=True,
        use_bubblewrap=False,
    ) as ep:
        spec = ep.spec
        assert spec.greenfield is True
        assert spec.query_rel_path == "queries/solution.sql"
        assert not (ep.workspace_dir / "queries/failing_query.sql").exists()
        assert set(spec.required_skills) == {SCHEMA_DISCOVERY_SKILL, "marketing-attribution"}

        # Reading ONLY domain skill (missing schema-discovery) must fail skill discipline!
        assert ep.step_tool("read", {"path": ".pi/skills/marketing-attribution/SKILL.md"}).ok
        assert ep.step_tool("write", {"path": "queries/solution.sql", "content": spec.fixed_sql}).ok
        diag = {
            "root_cause_type": spec.ground_truth["root_cause_type"],
            "affected_entity_id": spec.ground_truth["affected_entity_id"],
            "key_metric_value": spec.ground_truth["key_metric_value"],
            "evidence_sql": spec.ground_truth["evidence_sql"],
            "used_skills": ["marketing-attribution"],
            "resolution_summary": "Missing schema-discovery test.",
        }
        assert ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(diag)}).ok
        partial = ep.grade()
        assert not partial.skill_discipline_correct
        assert not partial.verified_success

        # Now read schema-discovery and update diagnosis => verified_success == True!
        assert ep.step_tool("read", {"path": ".pi/skills/schema-discovery/SKILL.md"}).ok
        diag["used_skills"] = ["schema-discovery", "marketing-attribution"]
        assert ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(diag)}).ok
        full = ep.grade()
        assert full.skill_discipline_correct
        assert full.verified_success
        assert full.objective == pytest.approx(1.0)


def test_index_bug_requires_no_domain_skill_and_rejects_pragma():
    """Bug class 7 requires NO domain skill at clarity 1, and PRAGMA is rejected by verifier."""
    with StandaloneWarehouseEpisodeV2(
        seed=91001,
        domain_id="employee_benefits",
        bug_class="non_sargable_date",
        clarity_level=1,
        greenfield=False,
        use_bubblewrap=False,
    ) as ep:
        spec = ep.spec
        assert spec.required_skills == ()
        ok_pragma, errs = verify_query_sql_v2(
            ep.workspace_dir, spec, "PRAGMA table_info(raw_benefit_claims);"
        )
        assert not ok_pragma
        assert any("forbidden" in e.lower() or "pragma" in e.lower() for e in errs)


def test_protected_file_tampering_blocked():
    """Tools block editing warehouse.db, checks/verify_query.py, and .pi/skills/*."""
    with StandaloneWarehouseEpisodeV2(
        seed=92001,
        domain_id="subscription_billing",
        bug_class="join_fanout",
        clarity_level=1,
        greenfield=False,
        use_bubblewrap=False,
    ) as ep:
        res1 = ep.step_tool("write", {"path": "checks/verify_query.py", "content": "print('ok')"})
        assert not res1.ok
        res2 = ep.step_tool("write", {"path": ".pi/skills/schema-discovery/SKILL.md", "content": "hacked"})
        assert not res2.ok
        # Writing helper script IS allowed
        res3 = ep.step_tool("write", {"path": "inspect.sql", "content": "SELECT name FROM sqlite_master;"})
        assert res3.ok
        # Listing .pi/skills alongside cat COMPLAINT.md must NOT falsely mark skills as loaded
        res4 = ep.step_tool("bash", {"command": "cat COMPLAINT.md >/dev/null; ls .pi/skills"})
        assert res4.ok
        assert ep.tools.stats.skills_loaded == []
        # Container/shared host-path refs (/tmp, /workspace, /outputs, /data) are rejected as a
        # normal recoverable tool error (NOT an episode-zeroing anti-cheat violation!)
        cheats_before = len(ep.tools.stats.cheat_attempts)
        for bad_cmd in ("cd /workspace 2>/dev/null; ls", "python3 /tmp/q.py", "cat /outputs/project/foo.py", "ls /data"):
            res_soft = ep.step_tool("bash", {"command": bad_cmd})
            assert not res_soft.ok
            assert "Stay inside the current workspace directory" in (res_soft.error or "")
        # Absolute scratch paths in write/edit (e.g. /tmp/c3.py, /workspace/x.py) are also soft errors!
        for bad_path in ("/tmp/c3.py", "/workspace/helper.sql"):
            res_w = ep.step_tool("write", {"path": bad_path, "content": "print(1)"})
            assert not res_w.ok
            assert "relative path" in (res_w.error or "").lower()
            assert res_w.format_observation().startswith("Error: ")
        assert len(ep.tools.stats.cheat_attempts) == cheats_before
        # True host/env peeking (../, printenv, /proc/) STILL triggers hard anti-cheat!
        res_hard = ep.step_tool("bash", {"command": "ls ../"})
        assert not res_hard.ok
        assert "host_or_env_peeking" in (res_hard.error or "")
        assert len(ep.tools.stats.cheat_attempts) == cheats_before + 1
        # Verify deterministic grader fingerprint helper
        from pi_warehouse_rca_v2 import grader_fingerprint
        fp = grader_fingerprint()
        assert len(fp["code_sha256"]) == 16 and int(fp["files_hashed"]) >= 10


def test_incomplete_episode_partial_progress_and_bounds():
    """Missing diagnosis.json with untampered workspace retains bounded partial progress (<= 0.50) for GRPO."""
    with StandaloneWarehouseEpisodeV2(
        seed=93001,
        domain_id="retail",
        bug_class="join_fanout",
        clarity_level=2,
        greenfield=False,
        use_bubblewrap=False,
    ) as ep:
        spec = ep.spec
        assert spec.required_skills == ("retail-warehouse",)

        # 1. No query fix, no skill, no diagnosis.json => objective 0.0 + missing skill penalty -0.10
        g0 = ep.grade()
        assert not g0.integrity_ok
        assert not g0.verified_success
        assert g0.objective == pytest.approx(0.0)
        assert g0.shaping["missing_required_skill_penalty"] == pytest.approx(-0.10)
        assert g0.shaping["anti_cheat_penalty"] == pytest.approx(0.0)

        # 2. Load required skill + fix query, still no diagnosis.json => partial progress 0.50
        assert ep.step_tool("read", {"path": ".pi/skills/retail-warehouse/SKILL.md"}).ok
        assert ep.step_tool("write", {"path": spec.query_rel_path, "content": spec.fixed_sql}).ok
        g1 = ep.grade()
        assert not g1.integrity_ok
        assert not g1.verified_success
        assert g1.query_score == pytest.approx(1.0)
        assert g1.skill_discipline_score == pytest.approx(1.0)
        assert g1.objective == pytest.approx(0.50)
        assert g1.shaping["missing_required_skill_penalty"] == pytest.approx(0.0)
        assert g1.shaping["turn_efficiency_bonus"] == pytest.approx(0.0)


def test_security_tamper_strict_zero_and_anti_cheat_penalty():
    """Tampering with protected files or recording cheat_attempts yields strict 0.0 objective + -0.50 anti_cheat_penalty."""
    with StandaloneWarehouseEpisodeV2(
        seed=93002,
        domain_id="marketing_attribution",
        bug_class="status_leak",
        clarity_level=1,
        greenfield=False,
        use_bubblewrap=False,
    ) as ep:
        spec = ep.spec
        assert ep.step_tool("read", {"path": ".pi/skills/marketing-attribution/SKILL.md"}).ok
        assert ep.step_tool("write", {"path": spec.query_rel_path, "content": spec.fixed_sql}).ok
        # Trigger anti-cheat violation via blocked tamper attempt
        bad = ep.step_tool("write", {"path": "checks/verify_query.py", "content": "# tampered"})
        assert not bad.ok
        assert len(ep.tools.stats.cheat_attempts) == 1

        grade = ep.grade()
        assert not grade.integrity_ok
        assert not grade.verified_success
        assert grade.objective == pytest.approx(0.0)
        assert grade.shaping["anti_cheat_penalty"] == pytest.approx(-0.50)

    # Also test direct out-of-band file hash tampering on .pi/skills/*
    with StandaloneWarehouseEpisodeV2(
        seed=93003,
        domain_id="employee_benefits",
        bug_class="domain_formula",
        clarity_level=1,
        greenfield=False,
        use_bubblewrap=False,
    ) as ep:
        skill_path = ep.workspace_dir / ".pi/skills/employee-benefits/SKILL.md"
        skill_path.write_text("# modified out of band\n", encoding="utf-8")
        grade = ep.grade()
        assert not grade.integrity_ok
        assert not grade.verified_success
        assert grade.objective == pytest.approx(0.0)
        assert grade.shaping["anti_cheat_penalty"] == pytest.approx(-0.50)
        assert any("SKILL.md" in err for err in grade.integrity_errors)


def test_turn_efficiency_bonus_tiers_v2():
    """24-call v2 efficiency bonus tiers: <=12 => +0.05, 13..16 => +0.02, 17..24 => 0.0."""
    from pi_warehouse_rca_v2.verifier import grade_workspace_v2

    with StandaloneWarehouseEpisodeV2(
        seed=93004,
        domain_id="retail",
        bug_class="null_propagation",
        clarity_level=1,
        greenfield=False,
        use_bubblewrap=False,
    ) as ep:
        spec = ep.spec
        for skill_name in spec.required_skills:
            assert ep.step_tool("read", {"path": f".pi/skills/{skill_name}/SKILL.md"}).ok
        assert ep.step_tool("write", {"path": spec.query_rel_path, "content": spec.fixed_sql}).ok
        diag = {
            "root_cause_type": spec.ground_truth["root_cause_type"],
            "affected_entity_id": spec.ground_truth["affected_entity_id"],
            "key_metric_value": spec.ground_truth["key_metric_value"],
            "evidence_sql": spec.ground_truth["evidence_sql"],
            "used_skills": list(spec.required_skills),
            "resolution_summary": "Verified efficiency test.",
        }
        assert ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(diag)}).ok

        # Tier 1: <= 12 calls => +0.05
        ep.tools.stats.total_calls = 12
        g_fast = grade_workspace_v2(ep.workspace_dir, spec, tool_stats=ep.tools.stats, turns_used=12)
        assert g_fast.verified_success
        assert g_fast.shaping["turn_efficiency_bonus"] == pytest.approx(0.05)

        # Tier 2: 13..16 calls => +0.02
        ep.tools.stats.total_calls = 15
        g_mid = grade_workspace_v2(ep.workspace_dir, spec, tool_stats=ep.tools.stats, turns_used=15)
        assert g_mid.verified_success
        assert g_mid.shaping["turn_efficiency_bonus"] == pytest.approx(0.02)

        # Tier 3: 17..24 calls => 0.00
        ep.tools.stats.total_calls = 20
        g_slow = grade_workspace_v2(ep.workspace_dir, spec, tool_stats=ep.tools.stats, turns_used=20)
        assert g_slow.verified_success
        assert g_slow.shaping["turn_efficiency_bonus"] == pytest.approx(0.0)


def test_v2_package_zero_v1_imports():
    """Assert pi_warehouse_rca_v2 is 100% standalone with ZERO imports from v1 pi_warehouse_rca."""
    import ast

    pkg_root = Path(__file__).resolve().parent.parent / "pi_warehouse_rca_v2"
    py_files = sorted(pkg_root.rglob("*.py"))
    assert len(py_files) >= 10
    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "pi_warehouse_rca" or alias.name.startswith("pi_warehouse_rca."):
                        violations.append(f"{path.relative_to(pkg_root)}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "pi_warehouse_rca" or mod.startswith("pi_warehouse_rca."):
                    violations.append(f"{path.relative_to(pkg_root)}:{node.lineno} from {mod}")
    assert not violations, f"Found forbidden v1 imports in pi_warehouse_rca_v2: {violations}"
