#!/usr/bin/env python3
"""Build a Pi-Warehouse-RCA v2 evaluation set with chosen seeds, domains, bug classes and size.

Companion to `scripts/build_datasets_v2.py`, which builds the six frozen splits. Standard library only.
Use this one to rebuild a single frozen split, or to make a NEW test set with other seeds, database
schemas, bug classes, clarity levels or sizes. It refuses seeds that training used.
It reuses `_build_balanced_pairs` and `_build_one_row` from `scripts/build_datasets_v2.py`, so a row has exactly
the fields and bytes the frozen splits have, and `pi_warehouse_rca_v2.eval_runner --dataset` reads it unchanged.

Reproduce a frozen split (byte for byte):
    python3 scripts/build_eval_set_v2.py --preset final_a --out /tmp/pi_wh_eval/final_a.jsonl
Fresh items for a judge (new seeds, never used in training):
    python3 scripts/build_eval_set_v2.py --split fresh --domains pharmacy,industrial,subscription_billing \
        --bug-classes all --count 150 --seed-start 7000000 --out /tmp/pi_wh_eval/fresh.jsonl
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(os.environ.get("PI_WH_REPO_ROOT", Path(__file__).resolve().parent.parent))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pi_warehouse_rca_v2.domains.base import (  # noqa: E402
    ALL_DOMAINS,
    BUG_CLASSES,
    HELD_OUT_BUG_CLASSES,
    HIDDEN_SEED_OFFSET,
    SEEN_BUG_CLASSES,
    TRAINING_DOMAINS,
)
from scripts.build_datasets_v2 import (  # noqa: E402
    _build_balanced_pairs,
    _build_one_row,
    _summarize_split,
    _write_jsonl,
)

# The parameters `scripts/build_datasets_v2.py` hard-codes for each split: domains, bug classes, count,
# shuffle seed, first seed. Kept in step with that file by hand; `--preset` proves it by reproducing the split.
PRESETS: dict[str, tuple[tuple[str, ...], tuple[str, ...], int, int, int]] = {
    "sft_seeds": (TRAINING_DOMAINS, SEEN_BUG_CLASSES, 1800, 202601, 100_000),
    "rl_train": (TRAINING_DOMAINS, SEEN_BUG_CLASSES, 2400, 202602, 200_000),
    "val": (TRAINING_DOMAINS, SEEN_BUG_CLASSES, 300, 202603, 300_000),
    "dev_transfer": (("pharmacy",), BUG_CLASSES, 60, 202604, 400_000),
    "final_a": (("pharmacy", "industrial"), BUG_CLASSES, 150, 202605, 500_000),
    "final_b": (("subscription_billing",), BUG_CLASSES, 150, 202606, 600_000),
}
TRAINING_SPLITS = ("sft_seeds", "rl_train")


def _parse_list(raw: str, allowed: tuple[str, ...], groups: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    if raw in groups:
        return groups[raw]
    items = tuple(p.strip() for p in raw.split(",") if p.strip())
    bad = [p for p in items if p not in allowed]
    if bad or not items:
        raise SystemExit(f"unknown value(s) {bad or raw!r}; choose from {', '.join(allowed)} or {', '.join(groups)}")
    return items


def _seeds_used_by_training() -> set[int]:
    """Every seed a training row used, and the hidden-DB seed of each (seed + HIDDEN_SEED_OFFSET)."""
    used: set[int] = set()
    for name in TRAINING_SPLITS:
        _, _, count, _, start = PRESETS[name]
        for s in range(start, start + count):
            used.update((s, s + HIDDEN_SEED_OFFSET))
    return used


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preset", choices=sorted(PRESETS), help="rebuild one frozen split exactly")
    ap.add_argument("--split", default="custom", help="value written in each row's `split` field")
    ap.add_argument("--domains", default="transfer", help=f"comma list of {', '.join(ALL_DOMAINS)}, or all|training|transfer")
    ap.add_argument("--bug-classes", default="all", help="comma list of bug classes, or all|seen|held_out")
    ap.add_argument("--count", type=int, default=150)
    ap.add_argument("--seed-start", type=int, default=7_000_000)
    ap.add_argument("--shuffle-seed", type=int, default=None, help="defaults to --seed-start")
    ap.add_argument("--clarity", type=int, choices=(1, 2, 3), default=None, help="force one clarity level")
    ap.add_argument("--greenfield", choices=("true", "false"), default=None, help="force greenfield on or off")
    ap.add_argument("--allow-training-seeds", action="store_true", help="only for --preset sft_seeds/rl_train")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.preset:
        domains, bugs, count, shuffle_seed, seed_start = PRESETS[args.preset]
        split = args.preset
    else:
        domains = _parse_list(
            args.domains,
            ALL_DOMAINS,
            {"all": ALL_DOMAINS, "training": TRAINING_DOMAINS,
             "transfer": tuple(d for d in ALL_DOMAINS if d not in TRAINING_DOMAINS)},
        )
        bugs = _parse_list(args.bug_classes, BUG_CLASSES,
                           {"all": BUG_CLASSES, "seen": SEEN_BUG_CLASSES, "held_out": HELD_OUT_BUG_CLASSES})
        count, seed_start, split = args.count, args.seed_start, args.split
        shuffle_seed = args.seed_start if args.shuffle_seed is None else args.shuffle_seed

    seeds = range(seed_start, seed_start + count)
    if not (args.preset in TRAINING_SPLITS and args.allow_training_seeds):
        clash = sorted(set(seeds) & _seeds_used_by_training())
        if clash:
            raise SystemExit(f"{len(clash)} seed(s) overlap training rows or their hidden DBs, first {clash[0]}: "
                             "choose another --seed-start")

    schedule = _build_balanced_pairs(domains, bugs, count, shuffle_seed)
    tasks = [(split, seed, d, b) for seed, (d, b) in zip(seeds, schedule)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        rows = list(pool.map(_build_one_row, tasks, chunksize=25))

    if args.clarity is not None or args.greenfield is not None:
        # The eval runner passes these two fields to the episode, which rebuilds the task with them; the
        # scenario_id and required_skills of the row are rebuilt here so the row describes that task.
        from pi_warehouse_rca_v2.halo_env import StandaloneWarehouseEpisodeV2

        forced = []
        for r in rows:
            with StandaloneWarehouseEpisodeV2(
                seed=r["seed"], domain_id=r["domain_id"], bug_class=r["bug_class"],
                clarity_level=args.clarity,
                greenfield=None if args.greenfield is None else args.greenfield == "true",
            ) as ep:
                s = ep.spec
                r = dict(r, scenario_id=s.scenario_id, clarity_level=s.clarity_level, greenfield=s.greenfield,
                         requires_query_fix=s.requires_query_fix, query_rel_path=s.query_rel_path,
                         required_skills=list(s.required_skills), prompt=ep.initial_messages)
            forced.append(r)
        rows = forced

    _write_jsonl(args.out, rows)
    summary = _summarize_split(rows)
    print(json.dumps({"out": str(args.out), "split": split, "seed_start": seed_start, "shuffle_seed": shuffle_seed,
                      "domains": list(domains), "bug_classes": list(bugs), **summary}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
