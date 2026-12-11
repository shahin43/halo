"""Comprehensive CPU tests for training-only v3 8-table domains (`logistics_fleet`, `cloud_metering`)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys

import pytest

from pi_warehouse_rca_v2 import grader_fingerprint
from pi_warehouse_rca_v2.domains import get_all_domains, get_domain
from pi_warehouse_rca_v2.domains.base import (
    ALL_DOMAINS,
    BUG_CLASSES,
    GREENFIELD_ELIGIBLE_CLASSES,
    HIDDEN_SEED_OFFSET,
    SCHEMA_DISCOVERY_SKILL,
    SEEN_BUG_CLASSES,
)
from pi_warehouse_rca_v2.halo_env import StandaloneWarehouseEpisodeV2
from pi_warehouse_rca_v2.skills import select_workspace_skills
from pi_warehouse_rca_v2.verifier import verify_query_sql_v2
from pi_warehouse_rca_v3_domains import (
    V3_EXTRA_TRAINING_DOMAINS,
    register_v3_training_domains,
)

EXPECTED_FROZEN_V2_SHA256 = "87816166bfea0523"

EXPECTED_LOGISTICS_TABLES = frozenset({
    "dim_hubs",
    "dim_carriers",
    "dim_lane_rate_history",
    "fact_vehicles",
    "fact_shipments",
    "fact_shipment_legs",
    "raw_gps_pings",
    "fact_claims",
})

EXPECTED_CLOUD_TABLES = frozenset({
    "dim_orgs",
    "dim_regions",
    "dim_sku_price_history",
    "fact_clusters",
    "fact_usage_batches",
    "fact_usage_items",
    "raw_meter_events",
    "fact_spot_credits",
})


@pytest.fixture(scope="module", autouse=True)
def _register_domains():
    reg1 = register_v3_training_domains()
    reg2 = register_v3_training_domains()  # idempotency check
    assert set(reg1.keys()) == set(reg2.keys())
    for d in V3_EXTRA_TRAINING_DOMAINS:
        assert d in reg2


def _table_names_for_domain(domain_id: str) -> set[str]:
    dom = get_domain(domain_id)
    conn = sqlite3.connect(":memory:")
    try:
        dom.populate_db(conn, seed=24680, bug_class="join_fanout")
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        return {r[0] for r in rows}
    finally:
        conn.close()


def _literal_cheat_sql(expected_columns: tuple[str, ...], expected_rows: list[tuple]) -> str:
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
            for v, c in zip(row, expected_columns)
        )
        for i, row in enumerate(expected_rows)
    ]
    return "\nUNION ALL\n".join(cheat_rows) + ";\n"


def test_frozen_v2_grader_fingerprint_untouched():
    """Confirm pi_warehouse_rca_v2/ is 100% untouched (frozen code_sha256)."""
    fp = grader_fingerprint()
    assert fp["code_sha256"] == EXPECTED_FROZEN_V2_SHA256, f"Unexpected v2 fingerprint: {fp}"


def test_v3_domains_8_tables_and_100_percent_disjoint():
    """Both v3 domains have exact 8-table schemas completely disjoint from all v2 domains and each other."""
    v3_tables = {d: _table_names_for_domain(d) for d in V3_EXTRA_TRAINING_DOMAINS}
    assert v3_tables["logistics_fleet"] == EXPECTED_LOGISTICS_TABLES
    assert v3_tables["cloud_metering"] == EXPECTED_CLOUD_TABLES
    assert len(v3_tables["logistics_fleet"]) == 8
    assert len(v3_tables["cloud_metering"]) == 8
    assert not (v3_tables["logistics_fleet"] & v3_tables["cloud_metering"])

    v2_tables = {d: _table_names_for_domain(d) for d in ALL_DOMAINS}
    for v3_d, t_v3 in v3_tables.items():
        for v2_d, t_v2 in v2_tables.items():
            overlap = t_v3 & t_v2
            assert not overlap, f"{v3_d} shares tables with v2 domain {v2_d}: {overlap}"


def test_v3_skill_distractor_isolation():
    """V3 training domains never expose held-out skills as distractors; v2 domains stay unaffected."""
    domains = get_all_domains()
    forbidden_for_training = {"subscription-billing", "pharmacy-warehouse", "industrial-warehouse"}

    for d in V3_EXTRA_TRAINING_DOMAINS:
        for seed in (11, 22, 33, 44, 55):
            skills, distractors = select_workspace_skills(domains, d, seed=seed)
            names = [s.name for s in skills]
            assert len(skills) == 4
            assert SCHEMA_DISCOVERY_SKILL in names
            assert domains[d].skill_name in names
            assert len(distractors) == 2
            assert domains[d].skill_name not in distractors
            assert not (set(names) & forbidden_for_training), (
                f"Held-out skill leaked into v3 training domain {d}: {names}"
            )

    # Confirm subscription_billing still only draws distractors from original v2 training domains
    skills_b, distractors_b = select_workspace_skills(domains, "subscription_billing", seed=42)
    assert "subscription-billing" in [s.name for s in skills_b]
    assert all(
        dist in {"retail-warehouse", "marketing-attribution", "employee-benefits"}
        for dist in distractors_b
    )


@pytest.mark.parametrize("domain_id", V3_EXTRA_TRAINING_DOMAINS)
@pytest.mark.parametrize("bug_class", SEEN_BUG_CLASSES)
@pytest.mark.parametrize("seed_offset", (0, 1, 2))
def test_v3_seen_bug_classes_fix_mode_all_variants(
    domain_id: str,
    bug_class: str,
    seed_offset: int,
):
    """Verify broken_sql fails visible & hidden DB and oracle passes grade_workspace_v2 == 1.0."""
    dom_idx = V3_EXTRA_TRAINING_DOMAINS.index(domain_id)
    bug_idx = SEEN_BUG_CLASSES.index(bug_class)
    # Choose seeds spanning all 3 broken_sql variants (seed % 3 == 0, 1, 2) and clarity levels
    seed = 31000 + dom_idx * 300 + bug_idx * 15 + seed_offset
    clarity = 1 if bug_class == "missing_group_by" else (seed_offset + 1)
    if bug_class == "simple_lookup":
        clarity = 1 if seed_offset == 0 else 3

    with StandaloneWarehouseEpisodeV2(
        seed=seed,
        domain_id=domain_id,
        bug_class=bug_class,
        clarity_level=clarity,
        greenfield=False,
        use_bubblewrap=False,
    ) as ep:
        spec = ep.spec
        assert spec.greenfield is False

        if spec.requires_query_fix:
            assert spec.broken_sql is not None
            assert spec.fixed_sql is not None
            assert spec.query_rel_path == "queries/failing_query.sql"

            # 1. broken_sql MUST fail checks/verify_query.py on visible DB
            proc_broken = subprocess.run(
                [sys.executable, "checks/verify_query.py"],
                cwd=ep.workspace_dir,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            assert proc_broken.returncode != 0, (
                f"broken_sql unexpectedly passed verify_query.py for {domain_id}/{bug_class} seed={seed}:\n"
                f"{proc_broken.stdout}\n{proc_broken.stderr}"
            )

            # 2. broken_sql MUST fail verify_query_sql_v2 (visible + hidden DB + EXPLAIN QUERY PLAN)
            ok_broken, _ = verify_query_sql_v2(ep.workspace_dir, spec, spec.broken_sql)
            assert not ok_broken, f"broken_sql passed verify_query_sql_v2 for {domain_id}/{bug_class} seed={seed}"

            # 3. Also explicitly check broken_sql fails on hidden DB (seed + 999983)
            dom = get_domain(domain_id)
            h_conn = sqlite3.connect(":memory:")
            try:
                dom.populate_db(
                    h_conn,
                    seed=seed + HIDDEN_SEED_OFFSET,
                    bug_class=bug_class,
                    target_ym=spec.ground_truth.get("target_ym"),
                )
                h_exp = h_conn.execute(spec.fixed_sql).fetchall()
                h_brk = h_conn.execute(spec.broken_sql).fetchall()
                if spec.require_index_plan:
                    plan_brk = [str(r[3]) for r in h_conn.execute("EXPLAIN QUERY PLAN " + spec.broken_sql).fetchall()]
                    plan_fix = [str(r[3]) for r in h_conn.execute("EXPLAIN QUERY PLAN " + spec.fixed_sql).fetchall()]
                    assert any("SCAN" in p for p in plan_brk), f"Expected SCAN for broken_sql: {plan_brk}"
                    assert any("SEARCH" in p and "INDEX" in p for p in plan_fix), (
                        f"Expected INDEX SEARCH for fixed_sql: {plan_fix}"
                    )
                else:
                    assert h_brk != h_exp, (
                        f"broken_sql matched fixed_sql on hidden DB for {domain_id}/{bug_class} seed={seed}"
                    )
            finally:
                h_conn.close()

            # 4. Hardcoded literal SQL MUST fail hidden DB!
            cheat_sql = _literal_cheat_sql(spec.expected_columns, spec.expected_rows)
            ok_cheat, _ = verify_query_sql_v2(ep.workspace_dir, spec, cheat_sql)
            assert not ok_cheat, f"Hardcoded SQL passed hidden DB for {domain_id}/{bug_class} seed={seed}"

        # 5. Apply oracle solution (skills + fixed_sql + diagnosis.json)
        for skill_name in spec.required_skills:
            assert ep.step_tool("read", {"path": f".pi/skills/{skill_name}/SKILL.md"}).ok

        if spec.requires_query_fix:
            assert ep.step_tool("write", {"path": spec.query_rel_path, "content": spec.fixed_sql}).ok
            v_res = ep.step_tool("bash", {"command": "python3 checks/verify_query.py"})
            assert v_res.ok, f"Oracle verify_query.py failed for {domain_id}/{bug_class}: {v_res.output} {v_res.error}"
            if spec.require_index_plan:
                assert "USING INDEX" in v_res.output or "USING COVERING INDEX" in v_res.output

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
            f"Oracle failed for {domain_id}/{bug_class} seed={seed} c={clarity}: "
            f"obj={grade.objective} q_err={grade.query_errors} ev_err={grade.evidence_sql_error} "
            f"req={spec.required_skills} loaded={grade.skills_loaded}"
        )
        assert grade.objective == pytest.approx(1.0)


@pytest.mark.parametrize("domain_id", V3_EXTRA_TRAINING_DOMAINS)
@pytest.mark.parametrize(
    "bug_class",
    tuple(b for b in SEEN_BUG_CLASSES if b in GREENFIELD_ELIGIBLE_CLASSES),
)
@pytest.mark.parametrize("seed_offset", (0, 1))
def test_v3_seen_bug_classes_greenfield_mode(
    domain_id: str,
    bug_class: str,
    seed_offset: int,
):
    """Verify greenfield=True requires both schema-discovery + domain skill and passes grade == 1.0."""
    dom_idx = V3_EXTRA_TRAINING_DOMAINS.index(domain_id)
    bug_idx = SEEN_BUG_CLASSES.index(bug_class)
    seed = 42000 + dom_idx * 300 + bug_idx * 15 + seed_offset

    with StandaloneWarehouseEpisodeV2(
        seed=seed,
        domain_id=domain_id,
        bug_class=bug_class,
        clarity_level=3,
        greenfield=True,
        use_bubblewrap=False,
    ) as ep:
        spec = ep.spec
        assert spec.greenfield is True
        assert spec.clarity_level == 3
        assert spec.query_rel_path == "queries/solution.sql"
        assert spec.broken_sql is None
        assert not (ep.workspace_dir / "queries/failing_query.sql").exists()
        assert set(spec.required_skills) == {SCHEMA_DISCOVERY_SKILL, spec.domain_skill_name}

        for skill_name in spec.required_skills:
            assert ep.step_tool("read", {"path": f".pi/skills/{skill_name}/SKILL.md"}).ok

        assert ep.step_tool("write", {"path": "queries/solution.sql", "content": spec.fixed_sql}).ok
        v_res = ep.step_tool("bash", {"command": "python3 checks/verify_query.py"})
        assert v_res.ok, f"Greenfield verify_query.py failed for {domain_id}/{bug_class}: {v_res.output} {v_res.error}"

        diag = {
            "root_cause_type": spec.ground_truth["root_cause_type"],
            "affected_entity_id": spec.ground_truth["affected_entity_id"],
            "key_metric_value": spec.ground_truth["key_metric_value"],
            "evidence_sql": spec.ground_truth["evidence_sql"],
            "used_skills": list(spec.required_skills),
            "resolution_summary": "Oracle greenfield verified solution.",
        }
        assert ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(diag)}).ok
        grade = ep.grade()
        assert grade.verified_success, (
            f"Greenfield oracle failed for {domain_id}/{bug_class} seed={seed}: "
            f"obj={grade.objective} q_err={grade.query_errors} ev_err={grade.evidence_sql_error}"
        )
        assert grade.objective == pytest.approx(1.0)


@pytest.mark.parametrize("domain_id", V3_EXTRA_TRAINING_DOMAINS)
@pytest.mark.parametrize("bug_class", ("historical_vs_current", "cross_table_reconciliation"))
def test_v3_held_out_bug_classes_also_valid(domain_id: str, bug_class: str):
    """Sanity-check that optional held-out bug classes also pass oracle end-to-end."""
    seed = 55000 + V3_EXTRA_TRAINING_DOMAINS.index(domain_id) * 100 + BUG_CLASSES.index(bug_class)
    with StandaloneWarehouseEpisodeV2(
        seed=seed,
        domain_id=domain_id,
        bug_class=bug_class,
        clarity_level=1,
        greenfield=False,
        use_bubblewrap=False,
    ) as ep:
        spec = ep.spec
        ok_broken, _ = verify_query_sql_v2(ep.workspace_dir, spec, spec.broken_sql)
        assert not ok_broken

        for skill_name in spec.required_skills:
            assert ep.step_tool("read", {"path": f".pi/skills/{skill_name}/SKILL.md"}).ok
        assert ep.step_tool("write", {"path": spec.query_rel_path, "content": spec.fixed_sql}).ok
        assert ep.step_tool("bash", {"command": "python3 checks/verify_query.py"}).ok
        diag = {
            "root_cause_type": spec.ground_truth["root_cause_type"],
            "affected_entity_id": spec.ground_truth["affected_entity_id"],
            "key_metric_value": spec.ground_truth["key_metric_value"],
            "evidence_sql": spec.ground_truth["evidence_sql"],
            "used_skills": list(spec.required_skills),
            "resolution_summary": "Oracle verified held-out class.",
        }
        assert ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(diag)}).ok
        grade = ep.grade()
        assert grade.verified_success
        assert grade.objective == pytest.approx(1.0)
