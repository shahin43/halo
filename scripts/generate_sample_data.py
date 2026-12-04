#!/usr/bin/env python3
"""Generate an inspectable local sample suite for `pi_warehouse_rca` in `sample_data/`.

Outputs (stdlib-only, lightweight <2 MB):
- `sample_data/workspaces/`: 1 materialized workspace for each of the 10 scenario types
- `sample_data/rl_sample.jsonl`: 30 scenarios across `train`, `eval_heldout`, `eval_ood`
  in Halo `grpo/environmental` prompt + context JSONL format
- `sample_data/summary.json`: aggregate counts by domain pack, scenario type, and skill balance
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pi_warehouse_rca.generator import generate_scenario
from pi_warehouse_rca.schemas import SCENARIO_TYPES

DOMAIN_PACK_ROTATION: tuple[str, ...] = ("train", "eval_heldout", "eval_ood")
MAX_RECOMMENDED_BYTES = 2 * 1024 * 1024


def _directory_size_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def generate_sample_suite(output_dir: Path, base_seed: int = 100) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    workspaces_root = output_dir / "workspaces"
    if workspaces_root.exists():
        shutil.rmtree(workspaces_root)
    workspaces_root.mkdir(parents=True, exist_ok=True)

    # 1. Materialize 1 inspectable example workspace per scenario type (10 total)
    workspace_records: list[dict[str, Any]] = []
    for idx, scenario_type in enumerate(SCENARIO_TYPES):
        pack = DOMAIN_PACK_ROTATION[idx % len(DOMAIN_PACK_ROTATION)]
        seed = base_seed + idx
        ws_dir = workspaces_root / f"{idx:02d}_{scenario_type}"
        ws_dir.mkdir(parents=True, exist_ok=True)
        spec = generate_scenario(
            ws_dir,
            seed=seed,
            domain_pack=pack,
            scenario_type=scenario_type,
        )
        workspace_records.append(
            {
                "dir": str(ws_dir.relative_to(output_dir)),
                "scenario_id": spec.scenario_id,
                "seed": spec.seed,
                "domain_pack": spec.domain_pack,
                "scenario_type": spec.scenario_type,
                "skill_required": spec.skill_required,
                "required_skill_name": spec.required_skill_name,
                "requires_query_fix": spec.requires_query_fix,
            }
        )

    # 2. Build 30 Halo grpo/environmental JSONL scenarios (10 per domain pack x 3)
    rl_rows: list[dict[str, Any]] = []
    pack_counts: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    skill_true = 0
    skill_false = 0
    fix_true = 0
    fix_false = 0

    with tempfile.TemporaryDirectory(prefix="pi_warehouse_sample_") as tmp_root:
        tmp_base = Path(tmp_root)
        sample_idx = 0
        for pack_idx, pack in enumerate(DOMAIN_PACK_ROTATION):
            for type_idx, scenario_type in enumerate(SCENARIO_TYPES):
                seed = base_seed + 1000 + pack_idx * 100 + type_idx
                tmp_ws = tmp_base / f"s_{sample_idx}"
                tmp_ws.mkdir(parents=True, exist_ok=True)
                spec = generate_scenario(
                    tmp_ws,
                    seed=seed,
                    domain_pack=pack,
                    scenario_type=scenario_type,
                )
                complaint_text = (tmp_ws / "COMPLAINT.md").read_text(encoding="utf-8").strip()
                prompt_text = (
                    "Investigate and resolve the warehouse reporting issue described below. "
                    "Use workspace tools (`read`, `write`, `edit`, `bash`), inspect `.pi/skills/` "
                    "only when a domain skill is needed, verify fixes with "
                    "`python3 checks/verify_query.py`, and write `diagnosis.json`.\n\n"
                    + complaint_text
                )
                rl_rows.append(
                    {
                        "prompt": prompt_text,
                        "seed": spec.seed,
                        "domain_pack": spec.domain_pack,
                        "scenario_type": spec.scenario_type,
                        "scenario_id": spec.scenario_id,
                        "skill_required": spec.skill_required,
                        "required_skill_name": spec.required_skill_name,
                        "requires_query_fix": spec.requires_query_fix,
                    }
                )
                pack_counts[spec.domain_pack] += 1
                type_counts[spec.scenario_type] += 1
                if spec.skill_required:
                    skill_true += 1
                else:
                    skill_false += 1
                if spec.requires_query_fix:
                    fix_true += 1
                else:
                    fix_false += 1
                sample_idx += 1

    rl_path = output_dir / "rl_sample.jsonl"
    rl_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rl_rows) + "\n",
        encoding="utf-8",
    )

    summary: dict[str, Any] = {
        "total_rl_samples": len(rl_rows),
        "total_example_workspaces": len(workspace_records),
        "by_domain_pack": dict(pack_counts),
        "by_scenario_type": dict(type_counts),
        "skill_required_balance": {
            "skill_required_true": skill_true,
            "skill_required_false": skill_false,
            "true_ratio": round(skill_true / max(1, len(rl_rows)), 4),
        },
        "requires_query_fix_balance": {
            "requires_query_fix_true": fix_true,
            "requires_query_fix_false": fix_false,
        },
        "workspaces": workspace_records,
    }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    total_bytes = _directory_size_bytes(output_dir)
    summary["total_size_bytes"] = total_bytes
    summary["under_2mb_limit"] = total_bytes < MAX_RECOMMENDED_BYTES
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "sample_data",
        help="Destination directory for generated sample suite (default: sample_data/).",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=100,
        help="Starting seed for deterministic scenario generation (default: 100).",
    )
    args = parser.parse_args(argv)

    summary = generate_sample_suite(args.output_dir, base_seed=args.base_seed)
    print(json.dumps(summary, indent=2))
    if not summary["under_2mb_limit"]:
        print(
            f"WARNING: sample_data size ({summary['total_size_bytes']} bytes) exceeds 2 MB.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
