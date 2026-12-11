#!/usr/bin/env python3
"""Build strictly disjoint 8-table training-only seed splits for Pi-Warehouse-RCA data v3.

Adds two brand-new 8-table training-only domains (`logistics_fleet`, `cloud_metering`)
across the 8 `SEEN_BUG_CLASSES` ONLY (keeping held-out bugs #5 and #8 and blind splits
`final_a` / `final_b` 100% untouched and uncontaminated).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pi_warehouse_rca_v2.domains.base import SEEN_BUG_CLASSES  # noqa: E402
from pi_warehouse_rca_v2.halo_env import StandaloneWarehouseEpisodeV2  # noqa: E402
from pi_warehouse_rca_v3_domains import (  # noqa: E402
    V3_EXTRA_TRAINING_DOMAINS,
    register_v3_training_domains,
)


def _build_balanced_pairs(domains: tuple[str, ...], bug_classes: tuple[str, ...], count: int, shuffle_seed: int) -> list[tuple[str, str]]:
    cells = [(d, b) for d in domains for b in bug_classes]
    schedule = [cells[i % len(cells)] for i in range(count)]
    rng = random.Random(shuffle_seed)
    rng.shuffle(schedule)
    return schedule


def _build_one(args_tuple: tuple[str, int, str, str]) -> dict[str, Any]:
    register_v3_training_domains()
    split_name, seed, domain_id, bug_class = args_tuple
    with StandaloneWarehouseEpisodeV2(
        seed=seed,
        domain_id=domain_id,
        bug_class=bug_class,
        use_bubblewrap=False,
    ) as ep:
        spec = ep.spec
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
            "prompt": ep.initial_messages,
        }


def _generate_split(split_name: str, count: int, seed_start: int, shuffle_seed: int, out_path: Path, workers: int) -> list[dict[str, Any]]:
    pairs = _build_balanced_pairs(V3_EXTRA_TRAINING_DOMAINS, SEEN_BUG_CLASSES, count, shuffle_seed)
    jobs = [(split_name, seed_start + i, dom, bug) for i, (dom, bug) in enumerate(pairs)]
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(_build_one, jobs):
            rows.append(row)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dom_c = Counter(r["domain_id"] for r in rows)
    gf = sum(1 for r in rows if r["greenfield"])
    print(f"[build_v3_extra_seeds] {split_name}: {len(rows)} rows -> {out_path} | domains={dict(dom_c)} | greenfield={gf}", flush=True)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "pi_warehouse_rca_v3")
    parser.add_argument("--sft-count", type=int, default=384)
    parser.add_argument("--rl-count", type=int, default=800)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    register_v3_training_domains()
    sft_rows = _generate_split("v3_extra_sft_seeds", args.sft_count, 3000001, 30301, args.out_dir / "v3_extra_sft_seeds.jsonl", args.workers)
    _generate_split("v3_extra_rl_seeds", args.rl_count, 4000001, 40401, args.out_dir / "v3_extra_rl_seeds.jsonl", args.workers)

    # Also write 3 balanced shards (128 each) for parallel 3-teacher collection
    n = len(sft_rows)
    for shard_idx in range(3):
        shard = [sft_rows[i] for i in range(n) if i % 3 == shard_idx]
        p = args.out_dir / f"v3_extra_sft_shard_{shard_idx}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in shard:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  shard_{shard_idx}: {len(shard)} rows -> {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
