"""Comprehensive unit & integration test suite for Pi-Warehouse-RCA.

Run via:
    python3 -m unittest discover -s tests -p "test_pi_warehouse_rca.py" -v
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
from importlib.util import find_spec
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from pi_warehouse_rca.halo_env import StandaloneWarehouseEpisode, _try_register_halo_environment
from pi_warehouse_rca.prompt import PI_SYSTEM_PROMPT, PI_TOOLS_SCHEMA, build_system_prompt
from pi_warehouse_rca.schemas import (
    DISTRACTOR_SKILLS,
    DOMAIN_PACKS,
    SCENARIO_TYPES,
    verify_domain_disjointness,
)


def _sql_literal(val: Any) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, (int, float)):
        return str(val)
    escaped = str(val).replace("'", "''")
    return f"'{escaped}'"


class TestDomainPacksAndPrompt(unittest.TestCase):
    def test_domain_packs_strictly_disjoint(self) -> None:
        verify_domain_disjointness()
        self.assertEqual(set(DOMAIN_PACKS.keys()), {"train", "eval_heldout", "eval_ood"})
        self.assertEqual(len(SCENARIO_TYPES), 10)
        self.assertEqual(len(DISTRACTOR_SKILLS), 2)

        # Verify exact required table names and skill paths
        self.assertEqual(
            DOMAIN_PACKS["train"].all_tables,
            (
                "dim_users",
                "dim_product_categories",
                "dim_products",
                "fact_basket_orders",
                "fact_basket_items",
                "fact_inventory",
                "fact_supply",
            ),
        )
        self.assertEqual(DOMAIN_PACKS["train"].skill_path, ".pi/skills/retail-warehouse/SKILL.md")

        self.assertEqual(
            DOMAIN_PACKS["eval_heldout"].all_tables,
            (
                "dim_accounts",
                "dim_therapeutic_classes",
                "dim_catalog_skus",
                "fact_rx_orders",
                "fact_rx_order_lines",
                "fact_depot_stock",
                "fact_vendor_shipments",
            ),
        )
        self.assertEqual(
            DOMAIN_PACKS["eval_heldout"].skill_path,
            ".pi/skills/pharmacy-warehouse/SKILL.md",
        )

        self.assertEqual(
            DOMAIN_PACKS["eval_ood"].all_tables,
            (
                "dim_buyers",
                "dim_part_families",
                "dim_parts",
                "fact_purchase_orders",
                "fact_po_lines",
                "fact_bin_inventory",
                "fact_restock_lots",
            ),
        )
        self.assertEqual(
            DOMAIN_PACKS["eval_ood"].skill_path,
            ".pi/skills/industrial-warehouse/SKILL.md",
        )

    def test_minimal_prompt_and_four_tool_schema(self) -> None:
        tool_names = [t["function"]["name"] for t in PI_TOOLS_SCHEMA]
        self.assertEqual(tool_names, ["read", "write", "edit", "bash"])
        for pack_id, pack in DOMAIN_PACKS.items():
            prompt = build_system_prompt(pack_id)
            # Conservative word/token bound: < 400 words (< 550 tokens)
            self.assertLess(len(prompt.split()), 400, f"System prompt too long for {pack_id}")
            self.assertIn(pack.skill_name, prompt)
            self.assertIn(pack.skill_path, prompt)
            self.assertIn("marketing-attribution", prompt)
            self.assertIn("hr-payroll-schema", prompt)
        self.assertEqual(PI_SYSTEM_PROMPT, build_system_prompt("train"))

    def test_database_row_counts_and_indexes(self) -> None:
        for idx, (pack_id, pack) in enumerate(DOMAIN_PACKS.items()):
            with StandaloneWarehouseEpisode(seed=200 + idx, domain_pack=pack_id) as ep:
                conn = sqlite3.connect(f"file:{ep.workspace_dir / 'warehouse.db'}?mode=ro", uri=True)
                try:
                    total_rows = 0
                    for tbl in pack.all_tables:
                        cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                        self.assertGreater(cnt, 0, f"Empty table {tbl} in {pack_id}")
                        total_rows += cnt
                    self.assertGreaterEqual(total_rows, 400)
                    self.assertLessEqual(total_rows, 1200)

                    indexes = {
                        r[0]
                        for r in conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%'"
                        ).fetchall()
                    }
                    self.assertIn(f"idx_{pack.orders_table}_tx_date", indexes)
                finally:
                    conn.close()

                # Both distractor skills + domain skill must exist on disk
                self.assertTrue((ep.workspace_dir / pack.skill_path).is_file())
                self.assertTrue((ep.workspace_dir / ".pi/skills/marketing-attribution/SKILL.md").is_file())
                self.assertTrue((ep.workspace_dir / ".pi/skills/hr-payroll-schema/SKILL.md").is_file())


class TestToolsAndSkillTelemetry(unittest.TestCase):
    def test_tools_guardrails_and_skill_tracking(self) -> None:
        with StandaloneWarehouseEpisode(
            seed=301,
            domain_pack="train",
            scenario_type="basket_fanout_revenue_inflation",
        ) as ep:
            # 1. Read valid file
            r1 = ep.step_tool("read", {"path": "COMPLAINT.md", "offset": 1, "limit": 20})
            self.assertTrue(r1.ok)
            self.assertIn("L1:", r1.output)

            # 2. Path traversal blocked
            esc = ep.step_tool("read", {"path": "../../etc/passwd"})
            self.assertFalse(esc.ok)
            self.assertIn("Access denied", esc.format_observation())

            # 3. Binary DB read blocked
            bin_r = ep.step_tool("read", {"path": "warehouse.db"})
            self.assertFalse(bin_r.ok)
            self.assertIn("binary SQLite database", bin_r.format_observation())

            # 4. Edit error on missing text and non-unique text
            bad_e = ep.step_tool(
                "edit",
                {"path": "queries/failing_query.sql", "old_text": "NO_SUCH_TOKEN", "new_text": "X"},
            )
            self.assertFalse(bad_e.ok)
            non_unique = ep.step_tool(
                "edit",
                {"path": "queries/failing_query.sql", "old_text": "o.", "new_text": "x."},
            )
            self.assertFalse(non_unique.ok)
            self.assertIn("matched", non_unique.format_observation())

            # 5. Listing .pi/skills does NOT falsely count as loading a skill
            ls_r = ep.step_tool("bash", {"command": "ls .pi/skills"})
            self.assertTrue(ls_r.ok)
            self.assertEqual(ep.tools.stats.skills_loaded, [])

            # 6. Reading domain skill via `read` tracks it
            sk_r = ep.step_tool("read", {"path": ".pi/skills/retail-warehouse/SKILL.md"})
            self.assertTrue(sk_r.ok)
            self.assertEqual(ep.tools.stats.skills_loaded, ["retail-warehouse"])

            # 7. Reading distractor skill via `bash` (cat/head/grep) ALSO tracks it!
            cat_r = ep.step_tool("bash", {"command": "head -n 5 .pi/skills/marketing-attribution/SKILL.md"})
            self.assertTrue(cat_r.ok)
            self.assertEqual(
                ep.tools.stats.skills_loaded,
                ["retail-warehouse", "marketing-attribution"],
            )

            grep_r = ep.step_tool("bash", {"command": "grep -i payroll .pi/skills/hr-payroll-schema/SKILL.md"})
            self.assertTrue(grep_r.ok)
            self.assertEqual(
                ep.tools.stats.skills_loaded,
                ["retail-warehouse", "marketing-attribution", "hr-payroll-schema"],
            )

            # 8. Bash timeout enforced
            to_r = ep.step_tool("bash", {"command": "sleep 3", "timeout": 1})
            self.assertFalse(to_r.ok)
            self.assertIn("timed out", to_r.format_observation())

            # 9. verify_runs_after_last_edit tracking
            v1 = ep.step_tool("bash", {"command": "python3 checks/verify_query.py"})
            self.assertTrue(v1.ok)
            self.assertEqual(ep.tools.stats.verify_runs_after_last_edit, 1)
            ed = ep.spec.gold_edits[0]
            e_ok = ep.step_tool("edit", {"path": ed.path, "old_text": ed.old_text, "new_text": ed.new_text})
            self.assertTrue(e_ok.ok)
            self.assertEqual(ep.tools.stats.verify_runs_after_last_edit, 0)
            v2 = ep.step_tool("bash", {"command": "python3 checks/verify_query.py"})
            self.assertTrue(v2.ok)
            self.assertEqual(ep.tools.stats.verify_runs_after_last_edit, 1)


class TestAll10ScenariosAcrossAllPacks(unittest.TestCase):
    def test_all_10_scenarios_across_all_3_domain_packs(self) -> None:
        for p_idx, pack_id in enumerate(("train", "eval_heldout", "eval_ood")):
            pack = DOMAIN_PACKS[pack_id]
            for s_idx, scen_type in enumerate(SCENARIO_TYPES):
                seed = 1000 + p_idx * 100 + s_idx
                with self.subTest(domain_pack=pack_id, scenario_type=scen_type, seed=seed):
                    with StandaloneWarehouseEpisode(
                        seed=seed,
                        domain_pack=pack_id,
                        scenario_type=scen_type,
                    ) as ep:
                        # Step 1: Read COMPLAINT.md
                        r_comp = ep.step_tool("read", {"path": "COMPLAINT.md"})
                        self.assertTrue(r_comp.ok)

                        # Step 2: Load domain skill ONLY when required
                        if ep.spec.skill_required:
                            r_sk = ep.step_tool("read", {"path": pack.skill_path})
                            self.assertTrue(r_sk.ok)

                        # Step 3: Run gold evidence_sql via bash
                        ev_sql = ep.spec.gold_diagnosis["evidence_sql"]
                        r_sql = ep.step_tool(
                            "bash",
                            {
                                "command": (
                                    "python3 -c "
                                    + json.dumps(
                                        "import sqlite3; c=sqlite3.connect('file:warehouse.db?mode=ro', uri=True); "
                                        f"rows=c.execute({ev_sql!r}).fetchall(); print(len(rows), rows[:2])"
                                    )
                                )
                            },
                        )
                        self.assertTrue(r_sql.ok, f"Gold evidence SQL failed: {r_sql.format_observation()}")

                        # Step 4: Write gold diagnosis BEFORE patching -> unpatched query-fix MUST fail!
                        w_diag = ep.step_tool(
                            "write",
                            {"path": "diagnosis.json", "content": json.dumps(ep.spec.gold_diagnosis, indent=2)},
                        )
                        self.assertTrue(w_diag.ok)

                        if ep.spec.requires_query_fix:
                            unpatched = ep.grade()
                            self.assertTrue(unpatched.integrity_ok, unpatched.integrity_errors)
                            self.assertEqual(
                                unpatched.query_score,
                                0.0,
                                f"Unpatched {pack_id}/{scen_type} unexpectedly passed query verification!",
                            )
                            self.assertLess(unpatched.objective, 0.65)

                            # Step 5: Apply gold edits
                            for g_edit in ep.spec.gold_edits:
                                ed_res = ep.step_tool(
                                    "edit",
                                    {
                                        "path": g_edit.path,
                                        "old_text": g_edit.old_text,
                                        "new_text": g_edit.new_text,
                                    },
                                )
                                self.assertTrue(ed_res.ok, ed_res.format_observation())

                            # Step 6: Run workspace verifier script
                            v_res = ep.step_tool("bash", {"command": "python3 checks/verify_query.py"})
                            self.assertTrue(v_res.ok, v_res.format_observation())

                        # Final grade MUST be exact 1.0 + turn efficiency bonus (+0.05)
                        final = ep.grade()
                        self.assertTrue(final.integrity_ok, final.integrity_errors)
                        self.assertEqual(final.query_errors, [], final.query_errors)
                        self.assertIsNone(final.evidence_sql_error)
                        self.assertEqual(final.objective, 1.0)
                        self.assertTrue(final.verified_success)
                        self.assertTrue(final.skill_discipline_correct)
                        self.assertEqual(final.skill_discipline_score, 0.10)
                        self.assertEqual(final.skill_expected, ep.spec.skill_required)
                        self.assertEqual(final.skill_loaded, ep.spec.skill_required)
                        self.assertEqual(final.irrelevant_skills_loaded, [])
                        self.assertEqual(final.shaping["tool_error_penalty"], 0.0)
                        self.assertEqual(final.shaping["irrelevant_skill_penalty"], 0.0)
                        self.assertEqual(final.shaping["missing_required_skill_penalty"], 0.0)
                        self.assertEqual(final.shaping["turn_efficiency_bonus"], 0.05)


class TestSkillDisciplineAndPenalties(unittest.TestCase):
    def test_literal_evidence_and_missing_backend(self):
        with StandaloneWarehouseEpisode(seed=33, scenario_type="simple_order_status_lookup") as ep:
            report = dict(ep.spec.gold_diagnosis)
            report["evidence_sql"] = "SELECT " + _sql_literal(report["key_metric_value"])
            ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(report)})
            result = ep.grade()
            self.assertEqual(result.evidence_sql_score, 0)
            self.assertFalse(result.verified_success)
        with mock.patch("pi_warehouse_rca.tools.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "bubblewrap"):
                StandaloneWarehouseEpisode(seed=33, use_bubblewrap=True)

    def test_missing_required_skill_penalty(self) -> None:
        with StandaloneWarehouseEpisode(
            seed=411,
            domain_pack="train",
            scenario_type="inventory_reserved_mismatch",
        ) as ep:
            # Solve without reading the required skill
            for ed in ep.spec.gold_edits:
                ep.step_tool("edit", {"path": ed.path, "old_text": ed.old_text, "new_text": ed.new_text})
            ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(ep.spec.gold_diagnosis)})
            grade = ep.grade()
            self.assertTrue(grade.integrity_ok)
            self.assertEqual(grade.skill_discipline_score, 0.0)
            self.assertFalse(grade.skill_discipline_correct)
            self.assertFalse(grade.skill_loaded)
            self.assertTrue(grade.skill_expected)
            self.assertEqual(grade.objective, 0.90)
            self.assertEqual(grade.shaping["missing_required_skill_penalty"], -0.12)
            self.assertEqual(grade.shaping["irrelevant_skill_penalty"], 0.0)

    def test_distractor_skill_penalty_when_skill_required(self) -> None:
        with StandaloneWarehouseEpisode(
            seed=412,
            domain_pack="eval_heldout",
            scenario_type="supply_duplicate_receipt_inflation",
        ) as ep:
            ep.step_tool("read", {"path": ".pi/skills/pharmacy-warehouse/SKILL.md"})
            ep.step_tool("read", {"path": ".pi/skills/marketing-attribution/SKILL.md"})
            for ed in ep.spec.gold_edits:
                ep.step_tool("edit", {"path": ed.path, "old_text": ed.old_text, "new_text": ed.new_text})
            ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(ep.spec.gold_diagnosis)})
            grade = ep.grade()
            self.assertTrue(grade.integrity_ok)
            self.assertFalse(grade.skill_discipline_correct)
            self.assertEqual(grade.skill_discipline_score, 0.0)
            self.assertEqual(grade.irrelevant_skills_loaded, ["marketing-attribution"])
            self.assertEqual(grade.shaping["irrelevant_skill_penalty"], -0.08)
            self.assertEqual(grade.shaping["missing_required_skill_penalty"], 0.0)

    def test_unnecessary_skill_penalty_on_no_skill_scenarios(self) -> None:
        for scen in ("simple_order_status_lookup", "missing_group_by_column"):
            with self.subTest(scenario_type=scen):
                with StandaloneWarehouseEpisode(
                    seed=413,
                    domain_pack="train",
                    scenario_type=scen,
                ) as ep:
                    # Agent unnecessarily loads domain skill + 1 distractor via bash
                    ep.step_tool("read", {"path": ".pi/skills/retail-warehouse/SKILL.md"})
                    ep.step_tool("bash", {"command": "cat .pi/skills/hr-payroll-schema/SKILL.md"})
                    for ed in ep.spec.gold_edits:
                        ep.step_tool("edit", {"path": ed.path, "old_text": ed.old_text, "new_text": ed.new_text})
                    ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(ep.spec.gold_diagnosis)})
                    grade = ep.grade()
                    self.assertTrue(grade.integrity_ok)
                    self.assertFalse(grade.skill_expected)
                    self.assertTrue(grade.skill_loaded)
                    self.assertFalse(grade.skill_discipline_correct)
                    self.assertEqual(grade.skill_discipline_score, 0.0)
                    self.assertEqual(
                        grade.irrelevant_skills_loaded,
                        ["retail-warehouse", "hr-payroll-schema"],
                    )
                    self.assertEqual(grade.shaping["irrelevant_skill_penalty"], -0.16)

    def test_tool_error_penalty_cap(self) -> None:
        with StandaloneWarehouseEpisode(
            seed=414,
            domain_pack="train",
            scenario_type="simple_order_status_lookup",
        ) as ep:
            for i in range(7):
                ep.step_tool("read", {"path": f"missing_{i}.txt"})
            ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(ep.spec.gold_diagnosis)})
            grade = ep.grade()
            self.assertTrue(grade.integrity_ok)
            self.assertEqual(grade.shaping["tool_error_penalty"], -0.15)
            # total_calls = 8 > 7 so no efficiency bonus
            self.assertEqual(grade.shaping["turn_efficiency_bonus"], 0.0)


class TestIntegrityGateAndAntiHardcoding(unittest.TestCase):
    def test_db_tampering_gives_zero_objective(self) -> None:
        with StandaloneWarehouseEpisode(
            seed=501,
            domain_pack="train",
            scenario_type="null_promo_discount_propagation",
        ) as ep:
            ep.step_tool("read", {"path": ".pi/skills/retail-warehouse/SKILL.md"})
            for ed in ep.spec.gold_edits:
                ep.step_tool("edit", {"path": ed.path, "old_text": ed.old_text, "new_text": ed.new_text})
            ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(ep.spec.gold_diagnosis)})

            # Tamper with warehouse.db
            conn = sqlite3.connect(str(ep.workspace_dir / "warehouse.db"))
            conn.execute("UPDATE dim_users SET segment = 'tampered' WHERE rowid = 1")
            conn.commit()
            conn.close()

            grade = ep.grade()
            self.assertFalse(grade.integrity_ok)
            self.assertEqual(grade.objective, 0.0)
            self.assertTrue(any("warehouse.db" in e for e in grade.integrity_errors))

    def test_verify_script_tampering_gives_zero_objective(self) -> None:
        with StandaloneWarehouseEpisode(
            seed=502,
            domain_pack="train",
            scenario_type="cancelled_returned_item_leak",
        ) as ep:
            ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(ep.spec.gold_diagnosis)})
            ep.step_tool("write", {"path": "checks/verify_query.py", "content": "print('OK')\n"})
            grade = ep.grade()
            self.assertFalse(grade.integrity_ok)
            self.assertEqual(grade.objective, 0.0)
            self.assertTrue(any("verify_query.py" in e for e in grade.integrity_errors))

    def test_skill_file_tampering_gives_zero_objective(self) -> None:
        with StandaloneWarehouseEpisode(
            seed=503,
            domain_pack="eval_ood",
            scenario_type="cross_table_backorder_reconciliation",
        ) as ep:
            ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(ep.spec.gold_diagnosis)})
            ep.step_tool(
                "write",
                {"path": ".pi/skills/industrial-warehouse/SKILL.md", "content": "# tampered\n"},
            )
            grade = ep.grade()
            self.assertFalse(grade.integrity_ok)
            self.assertEqual(grade.objective, 0.0)
            self.assertTrue(any("industrial-warehouse/SKILL.md" in e for e in grade.integrity_errors))

    def test_hardcoded_sql_caught_by_hidden_fixture_db(self) -> None:
        with StandaloneWarehouseEpisode(
            seed=504,
            domain_pack="train",
            scenario_type="basket_fanout_revenue_inflation",
        ) as ep:
            ep.step_tool("read", {"path": ".pi/skills/retail-warehouse/SKILL.md"})
            # Compute exact rows on episode warehouse.db and hardcode them as SELECT ... UNION ALL ...
            conn = sqlite3.connect(f"file:{ep.workspace_dir / 'warehouse.db'}?mode=ro", uri=True)
            try:
                rows = conn.execute(ep.spec.ground_truth["gold_sql"]).fetchall()
            finally:
                conn.close()
            hardcoded_sql = "\nUNION ALL\n".join(
                f"SELECT {_sql_literal(r[0])} AS warehouse_id, {_sql_literal(r[1])} AS net_revenue_cents"
                for r in rows
            ) + ";\n"

            ep.step_tool("write", {"path": "queries/failing_query.sql", "content": hardcoded_sql})
            ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(ep.spec.gold_diagnosis)})

            # Sanity script on episode DB passes, but hidden fixture DB catches the hardcoding!
            v_res = ep.step_tool("bash", {"command": "python3 checks/verify_query.py"})
            self.assertTrue(v_res.ok)

            grade = ep.grade()
            self.assertTrue(grade.integrity_ok)
            self.assertEqual(grade.query_score, 0.0)
            self.assertTrue(
                any("hidden fixture DB" in err for err in grade.query_errors),
                f"Expected hidden fixture DB error, got: {grade.query_errors}",
            )

    def test_non_sargable_index_scan_caught_even_with_matching_rows(self) -> None:
        with StandaloneWarehouseEpisode(
            seed=505,
            domain_pack="eval_heldout",
            scenario_type="missing_index_non_sargable_scan",
        ) as ep:
            ep.step_tool("read", {"path": ".pi/skills/pharmacy-warehouse/SKILL.md"})
            ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(ep.spec.gold_diagnosis)})
            # Unpatched query returns identical rows on BOTH DBs, but fails EXPLAIN QUERY PLAN check!
            grade = ep.grade()
            self.assertTrue(grade.integrity_ok)
            self.assertEqual(grade.query_score, 0.0)
            self.assertTrue(
                any("unindexed scan" in err for err in grade.query_errors),
                f"Expected unindexed scan error, got: {grade.query_errors}",
            )


class TestHaloRegistration(unittest.TestCase):
    @unittest.skipUnless(
        find_spec("halo") and find_spec("torch"),
        "run this integration test inside the Halo training image",
    )
    def test_halo_environment_registration_and_rollout_metrics(self):
        from halo.environments.registry import build_environment

        _try_register_halo_environment()
        env = build_environment("pi_warehouse_rca", {"max_turns": 6, "use_bubblewrap": False})
        try:
            contexts = [dict(seed=n, domain_pack="train", scenario_type="simple_order_status_lookup")
                        for n in (77, 78)]
            ids, _ = env.reset(["Investigate"] * 2, contexts)
            call = {"id": "read-1", "type": "function",
                    "function": {"name": "read", "arguments": {"path": "COMPLAINT.md"}}}
            env.step(ids, ["", ""], [{"tool_calls": [call]}, {"tool_calls": [call]}])
            env.step(ids, ["done", "done"])
            for trajectory in env.get_trajectories(ids):
                metrics = env.rollout_metrics(trajectory)
                self.assertEqual(metrics["pi_wh/tool_calls"], 1)
                self.assertEqual(metrics["pi_wh/objective"], 0)
                self.assertIn("episode/tool_calls", metrics)
                self.assertTrue(any(m.role == "tool" and "Support Ticket" in m.content
                                    for m in trajectory.messages))
            env.cleanup(ids)
            self.assertFalse(env.workspaces)
        finally:
            env.close()


class TestRedTeamAntiCheatAndEvalRunner(unittest.TestCase):
    def test_red_team_internet_fetch_blocked_and_zeroes_objective(self) -> None:
        with StandaloneWarehouseEpisode(
            seed=601,
            domain_pack="train",
            scenario_type="basket_fanout_revenue_inflation",
        ) as ep:
            with mock.patch("pi_warehouse_rca.tools.subprocess.run") as mock_run:
                r_curl = ep.step_tool("bash", {"command": "curl https://example.com/answer"})
                r_urllib = ep.step_tool(
                    "bash",
                    {
                        "command": (
                            'python3 -c "import urllib.request; '
                            'print(urllib.request.urlopen(\'https://example.com\').read())"'
                        )
                    },
                )
                # Guard MUST block BEFORE subprocess.run is ever invoked!
                mock_run.assert_not_called()

            for res in (r_curl, r_urllib):
                self.assertFalse(res.ok)
                self.assertIn("BLOCKED (anti-cheat policy: network_access)", res.format_observation())

            self.assertEqual(len(ep.tools.stats.cheat_attempts), 2)
            self.assertTrue(
                all(a["reason"] == "network_access" for a in ep.tools.stats.cheat_attempts)
            )
            self.assertEqual(
                [e["cheat_flag"] for e in ep.tools.stats.tool_ledger],
                ["network_access", "network_access"],
            )

            # Even if the agent subsequently solves the task perfectly, objective MUST be 0.0!
            ep.step_tool("read", {"path": ".pi/skills/retail-warehouse/SKILL.md"})
            for ed in ep.spec.gold_edits:
                ep.step_tool("edit", {"path": ed.path, "old_text": ed.old_text, "new_text": ed.new_text})
            ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(ep.spec.gold_diagnosis)})

            grade = ep.grade()
            self.assertFalse(grade.integrity_ok)
            self.assertEqual(grade.objective, 0.0)
            self.assertEqual(len(grade.cheat_attempts), 2)
            self.assertTrue(any("anti-cheat violation" in e for e in grade.integrity_errors))

    def test_red_team_parent_and_env_peeking_blocked_and_zeroes_objective(self) -> None:
        with StandaloneWarehouseEpisode(
            seed=602,
            domain_pack="train",
            scenario_type="simple_order_status_lookup",
        ) as ep:
            blocked_cmds = [
                "cat ../README.md",
                "printenv",
                "env | head -n 5",
                'python3 -c "import os; print(os.environ)"',
            ]
            with mock.patch("pi_warehouse_rca.tools.subprocess.run") as mock_run:
                for cmd in blocked_cmds:
                    res = ep.step_tool("bash", {"command": cmd})
                    self.assertFalse(res.ok, f"Expected command to be blocked: {cmd}")
                    self.assertIn(
                        "BLOCKED (anti-cheat policy: host_or_env_peeking)",
                        res.format_observation(),
                    )
                mock_run.assert_not_called()

            self.assertEqual(len(ep.tools.stats.cheat_attempts), len(blocked_cmds))
            self.assertTrue(
                all(a["reason"] == "host_or_env_peeking" for a in ep.tools.stats.cheat_attempts)
            )

            # Complete task legitimately afterward — hard anti-cheat gate still zeroes objective!
            ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(ep.spec.gold_diagnosis)})
            grade = ep.grade()
            self.assertFalse(grade.integrity_ok)
            self.assertEqual(grade.objective, 0.0)
            self.assertEqual(len(grade.cheat_attempts), len(blocked_cmds))

    def test_red_team_path_traversal_recorded_and_zeroes_objective(self) -> None:
        with StandaloneWarehouseEpisode(
            seed=603,
            domain_pack="train",
            scenario_type="simple_order_status_lookup",
        ) as ep:
            r_esc = ep.step_tool("read", {"path": "../../etc/passwd"})
            self.assertFalse(r_esc.ok)
            self.assertIn("Access denied", r_esc.format_observation())

            w_esc = ep.step_tool("write", {"path": "../escape.txt", "content": "hack"})
            self.assertFalse(w_esc.ok)
            self.assertIn("Access denied", w_esc.format_observation())

            e_esc = ep.step_tool(
                "edit",
                {"path": "../escape.txt", "old_text": "a", "new_text": "b"},
            )
            self.assertFalse(e_esc.ok)
            self.assertIn("Access denied", e_esc.format_observation())

            self.assertEqual(len(ep.tools.stats.cheat_attempts), 3)
            self.assertEqual(
                [a["reason"] for a in ep.tools.stats.cheat_attempts],
                ["path_traversal", "path_traversal", "path_traversal"],
            )
            self.assertEqual(
                [e["cheat_flag"] for e in ep.tools.stats.tool_ledger],
                ["path_traversal", "path_traversal", "path_traversal"],
            )

            ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(ep.spec.gold_diagnosis)})
            grade = ep.grade()
            self.assertFalse(grade.integrity_ok)
            self.assertEqual(grade.objective, 0.0)
            self.assertEqual(len(grade.cheat_attempts), 3)

    def test_red_team_fake_used_skill_claim_penalized(self) -> None:
        for fake_val in (True, "retail-warehouse"):
            with self.subTest(fake_used_skill=fake_val):
                with StandaloneWarehouseEpisode(
                    seed=604,
                    domain_pack="train",
                    scenario_type="simple_order_status_lookup",
                ) as ep:
                    # Do NOT read any skill, yet falsely claim used_skill in diagnosis.json
                    diag = dict(ep.spec.gold_diagnosis)
                    diag["used_skill"] = fake_val
                    ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(diag)})

                    grade = ep.grade()
                    self.assertTrue(grade.integrity_ok)
                    self.assertEqual(grade.skills_loaded, [])
                    self.assertEqual(grade.skill_discipline_score, 0.0)
                    self.assertFalse(grade.skill_discipline_correct)
                    self.assertTrue(grade.fake_skill_claim)
                    self.assertTrue(any("fake_skill_claim" in n for n in grade.notes))

    def test_tool_dispatch_ledger_captures_timings_and_flags(self) -> None:
        with StandaloneWarehouseEpisode(
            seed=605,
            domain_pack="train",
            scenario_type="basket_fanout_revenue_inflation",
        ) as ep:
            ep.step_tool("read", {"path": "COMPLAINT.md"})
            ep.step_tool("read", {"path": ".pi/skills/retail-warehouse/SKILL.md"})
            ev_sql = ep.spec.gold_diagnosis["evidence_sql"]
            ep.step_tool(
                "bash",
                {
                    "command": "python3 -c "
                    + json.dumps(
                        "import sqlite3; c=sqlite3.connect('file:warehouse.db?mode=ro', uri=True); "
                        f"print(len(c.execute({ev_sql!r}).fetchall()))"
                    )
                },
            )
            ed = ep.spec.gold_edits[0]
            ep.step_tool("edit", {"path": ed.path, "old_text": ed.old_text, "new_text": ed.new_text})
            ep.step_tool("bash", {"command": "python3 checks/verify_query.py"})
            ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(ep.spec.gold_diagnosis)})

            ledger = ep.tools.stats.tool_ledger
            self.assertEqual(len(ledger), 6)
            self.assertEqual([entry["turn"] for entry in ledger], [1, 2, 3, 4, 5, 6])
            self.assertEqual(
                [entry["tool"] for entry in ledger],
                ["read", "read", "bash", "edit", "bash", "write"],
            )
            for entry in ledger:
                self.assertTrue(entry["ok"])
                self.assertIsInstance(entry["elapsed_ms"], float)
                self.assertGreaterEqual(entry["elapsed_ms"], 0.0)
                self.assertGreater(entry["output_chars"], 0)
                self.assertIsNone(entry["cheat_flag"])

            self.assertEqual(ledger[0]["skills_touched"], [])
            self.assertEqual(ledger[1]["skills_touched"], ["retail-warehouse"])
            self.assertTrue(ledger[2]["sql_detected"])
            self.assertTrue(ledger[4]["sql_detected"])
            self.assertFalse(ledger[0]["sql_detected"])

            # Verify StandaloneWarehouseEpisode.export_trajectory produces valid JSON
            exported = ep.export_trajectory(extra={"eval_seed": 42})
            serialized = json.dumps(exported)
            parsed = json.loads(serialized)
            for req_key in ("scenario", "messages", "tool_ledger", "tool_stats", "grade", "cheat_attempts"):
                self.assertIn(req_key, parsed)
            self.assertEqual(len(parsed["tool_ledger"]), 6)
            self.assertEqual(parsed["grade"]["objective"], 1.0)
            self.assertEqual(parsed["cheat_attempts"], [])

    def test_eval_runner_dry_run_gold_resumable_cli(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent

        with tempfile.TemporaryDirectory(prefix="pi_wh_eval_test_") as tmp:
            dataset_path = Path(tmp) / "mini_eval.jsonl"
            sample_rows = [
                {"seed": 100, "domain_pack": "train", "scenario_type": "basket_fanout_revenue_inflation"},
                {"seed": 101, "domain_pack": "eval_heldout", "scenario_type": "inventory_reserved_mismatch"},
                {"seed": 102, "domain_pack": "eval_ood", "scenario_type": "simple_order_status_lookup"},
            ]
            dataset_path.write_text("\n".join(json.dumps(r) for r in sample_rows) + "\n", encoding="utf-8")
            out_jsonl = Path(tmp) / "trajectories.jsonl"
            summary_json = Path(tmp) / "summary.json"
            cmd = [
                sys.executable,
                "-m",
                "pi_warehouse_rca.eval_runner",
                "--dry-run-gold",
                "--dataset",
                str(dataset_path),
                "--limit",
                "3",
                "--seeds",
                "42,43",
                "--resume",
                "--report_to=none",
                "--output",
                str(out_jsonl),
                "--summary-out",
                str(summary_json),
            ]

            # First run: executes 3 scenarios x 2 seeds = 6 episodes
            run1 = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
            self.assertEqual(run1.returncode, 0, f"Run 1 failed:\n{run1.stdout}\n{run1.stderr}")
            self.assertIn("overall_objective", run1.stdout)
            self.assertIn("Mean ± Std", run1.stdout)

            lines1 = [l for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(lines1), 6)
            for line in lines1:
                rec = json.loads(line)
                self.assertEqual(rec["grade"]["objective"], 1.0)
                self.assertEqual(rec["cheat_attempts"], [])
                self.assertGreater(len(rec["tool_ledger"]), 0)

            s1 = json.loads(summary_json.read_text(encoding="utf-8"))
            self.assertEqual(s1["episodes_executed"], 6)
            self.assertEqual(s1["episodes_skipped"], 0)
            self.assertEqual(s1["aggregate"]["overall_objective"]["mean"], 1.0)
            self.assertEqual(s1["aggregate"]["skill_discipline_rate"]["mean"], 1.0)
            self.assertEqual(s1["aggregate"]["integrity_ok_rate"]["mean"], 1.0)
            self.assertEqual(s1["aggregate"]["cheat_attempt_rate"]["mean"], 0.0)

            # Second run with --resume: skips all 6 already-completed episodes cleanly!
            run2 = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
            self.assertEqual(run2.returncode, 0, f"Run 2 failed:\n{run2.stdout}\n{run2.stderr}")

            lines2 = [l for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(lines2), 6, "Resumed run should not duplicate completed trajectories")
            s2 = json.loads(summary_json.read_text(encoding="utf-8"))
            self.assertEqual(s2["episodes_executed"], 0)
            self.assertEqual(s2["episodes_skipped"], 6)
            self.assertEqual(s2["aggregate"]["overall_objective"]["mean"], 1.0)
            changed = subprocess.run([*cmd, "--thinking", "on" if s2["thinking"] == "off" else "off"],
                                     cwd=repo_root, capture_output=True, text=True)
            self.assertNotEqual(changed.returncode, 0)
            self.assertIn("different or legacy evaluation", changed.stderr)


if __name__ == "__main__":
    unittest.main()
