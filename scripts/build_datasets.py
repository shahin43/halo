#!/usr/bin/env python3
"""Frozen Oracle-Verified Dataset Split Builder for Pi-Warehouse-RCA.

Pure Python stdlib + local `pi_warehouse_rca` package (zero third-party pip deps).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_dotenv_from_root(repo_root: Path = REPO_ROOT) -> None:
    """Load key=value pairs from repo .env into os.environ without overwriting existing keys."""
    env_path = repo_root / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if key not in os.environ and val != "":
            os.environ[key] = val


from pi_warehouse_rca.generator import generate_scenario  # noqa: E402
from pi_warehouse_rca.halo_env import StandaloneWarehouseEpisode  # noqa: E402
from pi_warehouse_rca.schemas import (  # noqa: E402
    DOMAIN_PACKS,
    SCENARIO_TYPES,
    verify_domain_disjointness,
)
from pi_warehouse_rca.verifier import _verify_query_fix, grade_workspace  # noqa: E402

SKILL_REQUIRED_TYPES: tuple[str, ...] = tuple(SCENARIO_TYPES[:8])
NO_SKILL_TYPES: tuple[str, ...] = tuple(SCENARIO_TYPES[8:])

DEFAULT_FALLBACK_HINTS: dict[str, str] = {
    "basket_fanout_revenue_inflation": "Watch for one-to-many order/line-item join fan-out duplicating header shipping or promo discounts.",
    "inventory_reserved_mismatch": "Check available-to-promise formula (on_hand minus reserved and damaged) rather than raw on-hand stock.",
    "historical_vs_catalog_price_drift": "Verify whether revenue uses historical purchase unit price vs mutable current catalog unit price.",
    "cancelled_returned_item_leak": "Check order status and item_status filters so cancelled and returned items do not leak into net revenue.",
    "supply_duplicate_receipt_inflation": "Check duplicate supply_ref ingestion rows and receipt_status filters before summing quantities.",
    "null_promo_discount_propagation": "Watch for nullable discount columns propagating NULL across arithmetic without COALESCE(..., 0).",
    "missing_index_non_sargable_scan": "Inspect EXPLAIN QUERY PLAN for non-sargable date expressions preventing index search on transaction_date.",
    "cross_table_backorder_reconciliation": "Reconcile ATP inventory against deduplicated open/in-transit supply shipments to compute net shortage.",
    "simple_order_status_lookup": "All required schema details are in COMPLAINT.md; query warehouse.db read-only without loading skills.",
    "missing_group_by_column": "All required table, column, and SQL fix instructions are in COMPLAINT.md; do not load distractor or domain skills.",
}


def _load_grounding_by_scenario(path: Path) -> dict[str, list[dict[str, Any]]]:
    by_type: dict[str, list[dict[str, Any]]] = {}
    if not path.is_file():
        return by_type
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return by_type
    if not isinstance(items, list):
        return by_type
    for item in items:
        if isinstance(item, dict) and item.get("scenario_type"):
            stype = str(item["scenario_type"])
            by_type.setdefault(stype, []).append(item)
    return by_type


def _pick_grounding_context(
    scenario_type: str,
    idx: int,
    grounding_map: dict[str, list[dict[str, Any]]],
) -> str | None:
    """Return leak-free stakeholder symptom context from Firecrawl (NEVER sql_antipattern)."""
    candidates = grounding_map.get(scenario_type)
    if candidates:
        bp = candidates[idx % len(candidates)]
        symptom = str(bp.get("symptom_phrase") or "").strip()
        biz = str(bp.get("business_context") or "").strip()
        # Keep ONLY symptom/business framing—never leak SQL formulas or root cause answers
        if symptom and biz and symptom.lower() not in biz.lower()[:60]:
            return f"Related field report: {symptom}. {biz[:200]}"
        if biz:
            return f"Related field report: {biz[:240]}"
        if symptom:
            return f"Related field report: {symptom}."
    return None


def _build_balanced_scenario_schedule(count: int, seed_offset: int) -> list[tuple[str, bool]]:
    """Return exactly 80% skill_required (scenarios 1-8) / 20% no-skill (scenarios 9-10)."""
    if count <= 0:
        return []
    n_skill = round(count * 0.8)
    n_noskill = count - n_skill

    schedule: list[tuple[str, bool]] = []
    for i in range(n_skill):
        schedule.append((SKILL_REQUIRED_TYPES[i % len(SKILL_REQUIRED_TYPES)], True))
    for j in range(n_noskill):
        schedule.append((NO_SKILL_TYPES[j % len(NO_SKILL_TYPES)], False))

    rng = random.Random(seed_offset)
    rng.shuffle(schedule)
    return schedule


def _build_split_rows(
    *,
    split_name: str,
    count: int,
    start_seed: int,
    domain_pack: str,
    grounding_map: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    schedule = _build_balanced_scenario_schedule(count, start_seed)
    rows: list[dict[str, Any]] = []
    for idx, (scenario_type, skill_required) in enumerate(schedule):
        seed = start_seed + idx
        requires_query_fix = scenario_type != "simple_order_status_lookup"
        grounding_ctx = (
            _pick_grounding_context(scenario_type, idx, grounding_map)
            if skill_required
            else None
        )
        # Materialize the exact unique COMPLAINT.md so every JSONL row shows the real user complaint
        with StandaloneWarehouseEpisode(
            seed=seed,
            domain_pack=domain_pack,
            scenario_type=scenario_type,
            grounding_context=grounding_ctx,
        ) as ep:
            unique_complaint = (ep.workspace_dir / "COMPLAINT.md").read_text(encoding="utf-8").strip()

        rows.append(
            {
                "split": split_name,
                "scenario_id": f"{domain_pack}_{scenario_type}_{seed}",
                "prompt": unique_complaint,
                "seed": seed,
                "domain_pack": domain_pack,
                "scenario_type": scenario_type,
                "skill_required": skill_required,
                "requires_query_fix": requires_query_fix,
                "grounding_context": grounding_ctx,
            }
        )
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _verify_oracle_sample(
    splits: dict[str, list[dict[str, Any]]],
    sample_size: int,
) -> dict[str, Any]:
    """Run Oracle Gate (unpatched fails, gold passes 1.0) on N sampled tasks across splits."""
    if sample_size <= 0:
        return {"sampled": 0, "passed": 0, "failures": []}

    split_names = [name for name, rows in splits.items() if rows]
    sampled: list[dict[str, Any]] = []
    cursors = {name: 0 for name in split_names}
    while len(sampled) < sample_size:
        added_any = False
        for name in split_names:
            if len(sampled) >= sample_size:
                break
            rows = splits[name]
            c = cursors[name]
            if c < len(rows):
                # Spread across indices to cover diverse scenario types
                stride = max(1, len(rows) // max(1, (sample_size // len(split_names)) + 1))
                pick_idx = (c * stride) % len(rows)
                sampled.append(rows[pick_idx])
                cursors[name] = c + 1
                added_any = True
        if not added_any:
            break

    failures: list[dict[str, Any]] = []
    passed = 0
    for row in sampled:
        seed = int(row["seed"])
        domain_pack = str(row["domain_pack"])
        scenario_type = str(row["scenario_type"])
        with StandaloneWarehouseEpisode(
            seed=seed,
            domain_pack=domain_pack,
            scenario_type=scenario_type,
        ) as ep:
            # 1. Unpatched must fail objective=1.0 AND failing_query.sql must fail if query fix required
            unpatched_grade = ep.grade()
            if unpatched_grade.objective >= 1.0:
                failures.append(
                    {
                        "scenario_id": ep.spec.scenario_id,
                        "reason": f"Unpatched episode unexpectedly scored {unpatched_grade.objective}",
                    }
                )
                continue
            if ep.spec.requires_query_fix:
                pre_errs = _verify_query_fix(ep.workspace_dir, ep.spec)
                if not pre_errs:
                    failures.append(
                        {
                            "scenario_id": ep.spec.scenario_id,
                            "reason": "Unpatched queries/failing_query.sql unexpectedly passed query verification",
                        }
                    )
                    continue

            # 2. Apply gold actions step-by-step via episode tools
            if ep.spec.skill_required and ep.spec.required_skill_name:
                res = ep.step_tool(
                    "read",
                    {"path": f".pi/skills/{ep.spec.required_skill_name}/SKILL.md"},
                )
                if not res.ok:
                    failures.append(
                        {
                            "scenario_id": ep.spec.scenario_id,
                            "reason": f"Failed reading required skill: {res.error}",
                        }
                    )
                    continue

            edit_failed = False
            for edit_op in ep.spec.gold_edits:
                res = ep.step_tool(
                    "edit",
                    {
                        "path": edit_op.path,
                        "old_text": edit_op.old_text,
                        "new_text": edit_op.new_text,
                    },
                )
                if not res.ok:
                    failures.append(
                        {
                            "scenario_id": ep.spec.scenario_id,
                            "reason": f"Gold edit failed: {res.error}",
                        }
                    )
                    edit_failed = True
                    break
            if edit_failed:
                continue

            if ep.spec.requires_query_fix:
                v_res = ep.step_tool("bash", {"command": "python3 checks/verify_query.py"})
                if not v_res.ok:
                    failures.append(
                        {
                            "scenario_id": ep.spec.scenario_id,
                            "reason": f"checks/verify_query.py failed after gold edit: {v_res.error}",
                        }
                    )
                    continue

            w_res = ep.step_tool(
                "write",
                {
                    "path": "diagnosis.json",
                    "content": json.dumps(ep.spec.gold_diagnosis, indent=2) + "\n",
                },
            )
            if not w_res.ok:
                failures.append(
                    {
                        "scenario_id": ep.spec.scenario_id,
                        "reason": f"Writing diagnosis.json failed: {w_res.error}",
                    }
                )
                continue

            gold_grade = grade_workspace(
                ep.workspace_dir,
                ep.spec,
                tool_stats=ep.tools.stats,
                turns_used=ep.turns_used,
            )
            if (
                not gold_grade.integrity_ok
                or not gold_grade.skill_discipline_correct
                or gold_grade.objective != 1.0
            ):
                failures.append(
                    {
                        "scenario_id": ep.spec.scenario_id,
                        "reason": (
                            f"Gold failed: objective={gold_grade.objective}, "
                            f"integrity_ok={gold_grade.integrity_ok}, "
                            f"skill_discipline_correct={gold_grade.skill_discipline_correct}, "
                            f"query_errors={gold_grade.query_errors}"
                        ),
                    }
                )
                continue
            passed += 1

    return {
        "sampled": len(sampled),
        "passed": passed,
        "failed": len(failures),
        "failures": failures,
    }


def _assert_split_disjointness(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    verify_domain_disjointness()
    seen_seeds: dict[int, str] = {}
    for split_name, rows in splits.items():
        for row in rows:
            s = int(row["seed"])
            if s in seen_seeds:
                raise AssertionError(f"Seed {s} duplicated across {seen_seeds[s]} and {split_name}")
            seen_seeds[s] = split_name

    # Domain isolation assertions
    for train_split in ("sft_seeds", "rl_train", "val"):
        packs = {r["domain_pack"] for r in splits.get(train_split, [])}
        assert packs <= {"train"}, f"Split {train_split} has non-train domain packs: {packs}"
    assert {r["domain_pack"] for r in splits.get("eval_heldout", [])} <= {"eval_heldout"}
    assert {r["domain_pack"] for r in splits.get("eval_ood", [])} <= {"eval_ood"}

    return {
        "domain_disjointness_ok": True,
        "seed_disjointness_ok": True,
        "unique_seeds": len(seen_seeds),
    }


def main() -> int:
    load_dotenv_from_root()
    parser = argparse.ArgumentParser(
        description="Build frozen, balanced, oracle-verified dataset splits for Pi-Warehouse-RCA."
    )
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data" / "pi_warehouse_rca")
    parser.add_argument("--grounding-train", type=Path, default=REPO_ROOT / "data" / "grounding" / "blueprints_train.json")
    parser.add_argument("--grounding-eval", type=Path, default=REPO_ROOT / "data" / "grounding" / "blueprints_eval.json")
    parser.add_argument("--sft-count", type=int, default=500)
    parser.add_argument("--rl-count", type=int, default=1600)
    parser.add_argument("--val-count", type=int, default=80)
    parser.add_argument("--eval-heldout-count", type=int, default=100)
    parser.add_argument("--eval-ood-count", type=int, default=40)
    parser.add_argument("--oracle-verify-sample", type=int, default=20)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use small counts (20/40/10/10/10) and oracle sample 10 for fast local verification.",
    )
    args = parser.parse_args()

    if args.quick:
        args.sft_count = 20
        args.rl_count = 40
        args.val_count = 10
        args.eval_heldout_count = 10
        args.eval_ood_count = 10
        if args.oracle_verify_sample == 20:
            args.oracle_verify_sample = 10

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_grounding = _load_grounding_by_scenario(args.grounding_train)
    eval_grounding = _load_grounding_by_scenario(args.grounding_eval)

    split_specs = (
        ("sft_seeds", args.sft_count, 10000, "train", train_grounding),
        ("rl_train", args.rl_count, 20000, "train", train_grounding),
        ("val", args.val_count, 30000, "train", train_grounding),
        ("eval_heldout", args.eval_heldout_count, 40000, "eval_heldout", eval_grounding),
        ("eval_ood", args.eval_ood_count, 50000, "eval_ood", eval_grounding),
    )

    splits: dict[str, list[dict[str, Any]]] = {}
    for name, count, start_seed, domain_pack, grounding_map in split_specs:
        rows = _build_split_rows(
            split_name=name,
            count=count,
            start_seed=start_seed,
            domain_pack=domain_pack,
            grounding_map=grounding_map,
        )
        splits[name] = rows
        _write_jsonl(out_dir / f"{name}.jsonl", rows)

    disjoint_report = _assert_split_disjointness(splits)
    oracle_report = _verify_oracle_sample(splits, args.oracle_verify_sample)

    split_summaries: dict[str, Any] = {}
    for name, rows in splits.items():
        skill_true = sum(1 for r in rows if r["skill_required"])
        skill_false = len(rows) - skill_true
        counts_by_type = dict(sorted(Counter(r["scenario_type"] for r in rows).items()))
        seeds = [int(r["seed"]) for r in rows]
        split_summaries[name] = {
            "path": str(out_dir / f"{name}.jsonl"),
            "count": len(rows),
            "domain_pack": rows[0]["domain_pack"] if rows else None,
            "seed_min": min(seeds) if seeds else None,
            "seed_max": max(seeds) if seeds else None,
            "skill_required_true": skill_true,
            "skill_required_false": skill_false,
            "skill_required_ratio": round(skill_true / len(rows), 4) if rows else 0.0,
            "scenario_counts": counts_by_type,
        }

    manifest = {
        "quick_mode": bool(args.quick),
        "grounding_train_loaded": sum(len(v) for v in train_grounding.values()),
        "grounding_eval_loaded": sum(len(v) for v in eval_grounding.values()),
        "disjointness": disjoint_report,
        "oracle_verification": oracle_report,
        "splits": split_summaries,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    if oracle_report.get("failed", 0) > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
