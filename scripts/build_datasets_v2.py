#!/usr/bin/env python3
"""Frozen Oracle-Verified Dataset Split Builder for Pi-Warehouse-RCA v2.

Writes all 6 strictly seed-disjoint splits into `data/pi_warehouse_rca_v2/`:
  - sft_seeds.jsonl    (1,800 rows: 3 training domains x 8 seen bug classes)
  - rl_train.jsonl     (2,400 rows: 3 training domains x 8 seen bug classes)
  - val.jsonl          (  300 rows: 3 training domains x 8 seen bug classes)
  - dev_transfer.jsonl (   60 rows: pharmacy x all 10 bug classes)
  - final_a.jsonl      (  150 rows: pharmacy + industrial x all 10 bug classes — LOCKED)
  - final_b.jsonl      (  150 rows: subscription_billing x all 10 bug classes — LOCKED)

Held-out bug classes (`historical_vs_current`, `cross_table_reconciliation`) NEVER appear in
`sft_seeds`, `rl_train`, or `val`. `subscription_billing` NEVER appears outside `final_b`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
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

from pi_warehouse_rca_v2.domains.base import (  # noqa: E402
    BUG_CLASSES,
    HELD_OUT_BUG_CLASSES,
    SEEN_BUG_CLASSES,
    TRAINING_DOMAINS,
)
from pi_warehouse_rca_v2.halo_env import StandaloneWarehouseEpisodeV2  # noqa: E402


def _build_balanced_pairs(
    domains: tuple[str, ...],
    bug_classes: tuple[str, ...],
    count: int,
    shuffle_seed: int,
) -> list[tuple[str, str]]:
    cells = [(d, b) for d in domains for b in bug_classes]
    schedule: list[tuple[str, str]] = []
    for idx in range(count):
        schedule.append(cells[idx % len(cells)])
    rng = random.Random(shuffle_seed)
    rng.shuffle(schedule)
    return schedule


def _build_one_row(args_tuple: tuple[str, int, str, str]) -> dict[str, Any]:
    split_name, seed, domain_id, bug_class = args_tuple
    with StandaloneWarehouseEpisodeV2(
        seed=seed,
        domain_id=domain_id,
        bug_class=bug_class,
        use_bubblewrap=False,
    ) as ep:
        spec = ep.spec
        messages = ep.initial_messages
        return {
            "split": split_name,
            "scenario_id": spec.scenario_id,
            "seed": spec.seed,
            "domain_id": spec.domain_id,
            "bug_class": spec.bug_class,
            "clarity_level": spec.clarity_level,
            "greenfield": spec.greenfield,
            "requires_query_fix": spec.requires_query_fix,
            "query_rel_path": spec.query_rel_path,
            "required_skills": list(spec.required_skills),
            "workspace_skills": list(spec.workspace_skills),
            "distractor_skills": list(spec.distractor_skills),
            "prompt": messages,
        }


def _build_split_rows(
    *,
    split_name: str,
    schedule: list[tuple[str, str]],
    seed_start: int,
    used_seeds: set[int],
) -> list[dict[str, Any]]:
    tasks: list[tuple[str, int, str, str]] = []
    for idx, (domain_id, bug_class) in enumerate(schedule):
        seed = seed_start + idx
        if seed in used_seeds:
            raise ValueError(f"Duplicate seed {seed} detected across splits!")
        used_seeds.add(seed)
        tasks.append((split_name, seed, domain_id, bug_class))

    workers = min(8, os.cpu_count() or 4)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_build_one_row, tasks, chunksize=25))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_domain = Counter(r["domain_id"] for r in rows)
    by_bug = Counter(r["bug_class"] for r in rows)
    by_clarity = Counter(str(r["clarity_level"]) for r in rows)
    n_greenfield = sum(1 for r in rows if r["greenfield"])
    by_req_skill_count = Counter(str(len(r["required_skills"])) for r in rows)
    return {
        "count": len(rows),
        "seed_min": min(r["seed"] for r in rows) if rows else None,
        "seed_max": max(r["seed"] for r in rows) if rows else None,
        "domains": dict(sorted(by_domain.items())),
        "bug_classes": dict(sorted(by_bug.items())),
        "clarity_levels": dict(sorted(by_clarity.items())),
        "greenfield_count": n_greenfield,
        "required_skill_counts": dict(sorted(by_req_skill_count.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Pi-Warehouse-RCA v2 dataset splits.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "pi_warehouse_rca_v2",
    )
    parser.add_argument("--sft-seeds-count", type=int, default=1800)
    parser.add_argument("--rl-train-count", type=int, default=2400)
    parser.add_argument("--val-count", type=int, default=300)
    parser.add_argument("--dev-transfer-count", type=int, default=60)
    parser.add_argument("--final-a-count", type=int, default=150)
    parser.add_argument("--final-b-count", type=int, default=150)
    args = parser.parse_args()

    split_specs = [
        (
            "sft_seeds",
            _build_balanced_pairs(TRAINING_DOMAINS, SEEN_BUG_CLASSES, args.sft_seeds_count, 202601),
            100_000,
        ),
        (
            "rl_train",
            _build_balanced_pairs(TRAINING_DOMAINS, SEEN_BUG_CLASSES, args.rl_train_count, 202602),
            200_000,
        ),
        (
            "val",
            _build_balanced_pairs(TRAINING_DOMAINS, SEEN_BUG_CLASSES, args.val_count, 202603),
            300_000,
        ),
        (
            "dev_transfer",
            _build_balanced_pairs(("pharmacy",), BUG_CLASSES, args.dev_transfer_count, 202604),
            400_000,
        ),
        (
            "final_a",
            _build_balanced_pairs(("pharmacy", "industrial"), BUG_CLASSES, args.final_a_count, 202605),
            500_000,
        ),
        (
            "final_b",
            _build_balanced_pairs(("subscription_billing",), BUG_CLASSES, args.final_b_count, 202606),
            600_000,
        ),
    ]

    used_seeds: set[int] = set()
    manifest: dict[str, Any] = {
        "version": "v2",
        "training_domains": list(TRAINING_DOMAINS),
        "seen_bug_classes": list(SEEN_BUG_CLASSES),
        "held_out_bug_classes": list(HELD_OUT_BUG_CLASSES),
        "splits": {},
    }

    for split_name, schedule, seed_start in split_specs:
        print(f"Building split '{split_name}' ({len(schedule)} tasks, seed_start={seed_start})...", flush=True)
        rows = _build_split_rows(
            split_name=split_name,
            schedule=schedule,
            seed_start=seed_start,
            used_seeds=used_seeds,
        )

        # Hard leakage assertions
        if split_name in ("sft_seeds", "rl_train", "val"):
            for r in rows:
                assert r["bug_class"] not in HELD_OUT_BUG_CLASSES, f"Held-out bug leaked into {split_name}!"
                assert r["domain_id"] in TRAINING_DOMAINS, f"Non-training domain leaked into {split_name}!"
                assert "subscription-billing" not in r["workspace_skills"], f"subscription-billing leaked into {split_name}!"
        if split_name in ("dev_transfer", "final_a"):
            for r in rows:
                assert "subscription-billing" not in r["workspace_skills"], f"subscription-billing leaked into {split_name}!"

        out_path = args.out_dir / f"{split_name}.jsonl"
        _write_jsonl(out_path, rows)
        summary = _summarize_split(rows)
        manifest["splits"][split_name] = summary
        print(
            f"  -> {out_path.name}: {summary['count']} rows | greenfield={summary['greenfield_count']} | "
            f"clarity={summary['clarity_levels']} | req_skills={summary['required_skill_counts']}",
            flush=True,
        )

    manifest["total_unique_seeds"] = len(used_seeds)
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote manifest to {manifest_path} ({len(used_seeds)} strictly disjoint seeds).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
