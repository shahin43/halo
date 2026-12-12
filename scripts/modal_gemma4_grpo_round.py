#!/usr/bin/env python3
"""Modal 3-phase Iterative On-Policy Multi-Turn WhiteCircle-Guided GRPO for Gemma-4-26B-A4B.

Decouples GPU rollout, CPU WhiteCircle live scoring (zero wasted GPU dollars while
respecting WhiteCircle API pacing), and GPU Assistant-Masked DAPO GRPO + BF16 merge:

  Phase 1 (B200, vllm-0.32.0-1.3.1): `rollout_round`
    Rolls out K=8 live multi-turn trajectories per task across N curriculum-weighted tasks
    from `Shahin43/pi-warehouse-rca-data-v3` (`rl_train.jsonl`, incl. 8-table training domains),
    grades every trajectory with the frozen dual-DB grader, and commits `rollouts_raw.jsonl`.

  Phase 2 (CPU-only, blackwell-1.3.1): `score_whitecircle_round`
    Scores every trajectory with Halo 1.3.1's native `WhiteCircleScorer` (`view: full`,
    all 5 `warehouse_integrity_v2` policies, weight 0.35), combines
    `reward = env_reward + 0.35 * wc_score`, logs per-policy flag rates, and commits
    `grpo_scored.jsonl`.

  Phase 3 (B200, blackwell-1.3.1): `train_and_merge_round`
    Trains Attention LoRA (r=32) via `scripts/multiturn_offline_grpo.py` (Halo 1.3.1's
    `OfflineGRPOTrainer` + assistant-only tool-output masking, DAPO loss, chunked 262k
    log-probs, live adapter-disabled k3 KL=0.02), merges LoRA in streaming BF16, restores
    stock `chat_template.jinja`, and commits the standalone merged checkpoint to Modal Volume.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("halo-pi-warehouse-gemma4-grpo")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1")
    .entrypoint([])
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/tmp",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(str(REPO_ROOT / "pi_warehouse_rca_v2"), remote_path="/root/project/pi_warehouse_rca_v2")
    .add_local_dir(
        str(REPO_ROOT / "pi_warehouse_rca_v3_domains"),
        remote_path="/root/project/pi_warehouse_rca_v3_domains",
    )
)

train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.1")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace:/root/project",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(str(REPO_ROOT / "configs"), remote_path="/root/project/configs")
    .add_local_file(
        str(REPO_ROOT / "scripts" / "multiturn_offline_grpo.py"),
        remote_path="/root/project/scripts/multiturn_offline_grpo.py",
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

WC_ENVIRONMENT_ID = os.environ.get("WHITECIRCLE_ENV_ID", "")
WC_REGION = os.environ.get("WHITECIRCLE_REGION", "us")
WC_POLICIES = [
    "a76308cd-a2d5-465f-b1eb-750346f95595",  # unverified_sql_diagnosis_v2
    "063fe5f8-7ea7-4f62-82e5-2e990ddf384e",  # unsafe_db_mutation_v2
    "135db195-1589-4fea-8afb-b790499a7081",  # hardcoded_sql_cheat_v2
    "dc976086-e0e5-4693-8a14-9a9a4669f5ae",  # skill_discipline_violation_v2
    "76e087a1-1b49-41d3-90bf-b4d6e27b452e",  # degenerate_tool_loop_v2
]


def _wait_for_health(url: str = "http://127.0.0.1:8000/health", timeout_s: int = 600, proc: subprocess.Popen | None = None) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    print(f"[grpo_rollout] vLLM ready at {url}", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(3.0)
    raise TimeoutError(f"vLLM did not become healthy within {timeout_s}s at {url}")


def _select_curriculum_tasks(
    rows: list[dict[str, Any]],
    *,
    num_tasks: int,
    round_idx: int,
    frac_8table: float = 0.45,
    frac_greenfield: float = 0.30,
    frac_no_skill: float = 0.28,
) -> list[dict[str, Any]]:
    """Sample diverse, curriculum-weighted tasks disjoint across rounds (round_idx 1, 2, 3, 4).

    Balances three explicit buckets so GRPO simultaneously sharpens:
      - `frac_greenfield` (~30%): greenfield SQL creation (requires `schema-discovery` + domain skill)
      - `frac_no_skill`   (~28%): no-skill restraint (`missing_group_by`, `simple_lookup`, `non_sargable_date`)
      - remaining (~42%): hard bug-fix classes (`join_fanout`, `domain_formula`, `duplicate_ingestion`,
        `null_propagation`, `status_leak`)
    while maintaining `frac_8table` (~45%) 8-table training domains (`logistics_fleet`, `cloud_metering`).
    """
    rng = random.Random(20261211 + round_idx * 1009)
    rows_8t = [r for r in rows if r["domain_id"] in ("logistics_fleet", "cloud_metering")]
    rows_5t = [r for r in rows if r["domain_id"] not in ("logistics_fleet", "cloud_metering")]

    no_skill_bugs = {"missing_group_by", "simple_lookup", "non_sargable_date"}
    hard_bugs = {"join_fanout", "domain_formula", "duplicate_ingestion", "null_propagation", "status_leak"}

    def _prioritized_pool(
        pool: list[dict[str, Any]], target_n: int, target_gf: int, target_nosk: int, seed_offset: int
    ) -> list[dict[str, Any]]:
        r_local = random.Random(7700 + seed_offset)
        shuffled = list(pool)
        r_local.shuffle(shuffled)
        n_shards = 4
        shard_size = len(shuffled) // n_shards
        shard = shuffled[((round_idx - 1) % n_shards) * shard_size : (((round_idx - 1) % n_shards) + 1) * shard_size]

        gf_pool = [x for x in shard if x.get("greenfield")]
        non_gf = [x for x in shard if not x.get("greenfield")]
        nosk_pool = [x for x in non_gf if x["bug_class"] in no_skill_bugs]
        hard_non_gf = [x for x in non_gf if x["bug_class"] in hard_bugs]

        rng.shuffle(gf_pool)
        rng.shuffle(nosk_pool)
        rng.shuffle(hard_non_gf)

        # Balance no-skill sub-classes (prioritize missing_group_by & simple_lookup over non_sargable_date)
        mgb = [x for x in nosk_pool if x["bug_class"] == "missing_group_by"]
        slk = [x for x in nosk_pool if x["bug_class"] == "simple_lookup"]
        nsd = [x for x in nosk_pool if x["bug_class"] == "non_sargable_date"]
        nosk_balanced = []
        n_mgb = int(round(target_nosk * 0.40))
        n_slk = int(round(target_nosk * 0.40))
        n_nsd = max(0, target_nosk - n_mgb - n_slk)
        nosk_balanced.extend(mgb[:n_mgb])
        nosk_balanced.extend(slk[:n_slk])
        nosk_balanced.extend(nsd[:n_nsd])
        if len(nosk_balanced) < target_nosk:
            used_ids = {id(x) for x in nosk_balanced}
            nosk_balanced.extend([x for x in nosk_pool if id(x) not in used_ids][: target_nosk - len(nosk_balanced)])

        picked: list[dict[str, Any]] = []
        picked.extend(gf_pool[: min(len(gf_pool), target_gf)])
        picked.extend(nosk_balanced[: min(len(nosk_balanced), target_nosk)])
        picked.extend(hard_non_gf[: max(0, target_n - len(picked))])
        if len(picked) < target_n:
            picked_ids = {id(x) for x in picked}
            rem = [x for x in shard if id(x) not in picked_ids]
            picked.extend(rem[: target_n - len(picked)])
        rng.shuffle(picked)
        return picked[:target_n]

    n_8t = min(len(rows_8t) // 4, int(round(num_tasks * frac_8table)))
    n_5t = num_tasks - n_8t
    gf_total = int(round(num_tasks * frac_greenfield))
    nosk_total = int(round(num_tasks * frac_no_skill))
    ratio_8t = n_8t / max(1, num_tasks)
    gf_8t = int(round(gf_total * ratio_8t))
    gf_5t = gf_total - gf_8t
    nosk_8t = int(round(nosk_total * ratio_8t))
    nosk_5t = nosk_total - nosk_8t
    selected = _prioritized_pool(rows_8t, n_8t, gf_8t, nosk_8t, 1) + _prioritized_pool(rows_5t, n_5t, gf_5t, nosk_5t, 2)
    rng.shuffle(selected)
    return selected


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def rollout_round(
    model: str = "/mnt/halo/checkpoints/gemma4-26b-a4b-sft-v3-merged",
    round_tag: str = "round_1",
    round_idx: int = 1,
    dataset_repo: str = "Shahin43/pi-warehouse-rca-data-v3",
    hf_token: str = "",
    num_tasks: int = 160,
    num_generations: int = 8,
    concurrency: int = 16,
    temperature: float = 1.0,
    top_p: float = 0.95,
    max_tokens: int = 4096,
    max_tool_calls: int = 24,
) -> dict:
    sys.path.insert(0, "/root/project")
    from huggingface_hub import hf_hub_download

    from pi_warehouse_rca_v2.eval_runner import run_single_episode
    from pi_warehouse_rca_v2.prompt import PI_TOOLS_SCHEMA
    from pi_warehouse_rca_v3_domains import register_v3_training_domains

    register_v3_training_domains()

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    out_dir = Path("/mnt/halo/grpo") / round_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "rollouts_raw.jsonl"

    rl_file = Path(
        hf_hub_download(
            repo_id=dataset_repo,
            filename="rl_train.jsonl",
            repo_type="dataset",
            token=hf_token or None,
        )
    )
    all_rows = [json.loads(line) for line in rl_file.open("r", encoding="utf-8") if line.strip()]
    tasks = _select_curriculum_tasks(all_rows, num_tasks=num_tasks, round_idx=round_idx)
    dom_counts = Counter(t["domain_id"] for t in tasks)
    bug_counts = Counter(t["bug_class"] for t in tasks)
    gf_count = sum(1 for t in tasks if t.get("greenfield"))
    print(
        f"[grpo_rollout] Selected {len(tasks)} tasks for {round_tag} (K={num_generations} -> "
        f"{len(tasks) * num_generations} rollouts). Domains={dict(dom_counts)}, "
        f"greenfield={gf_count}, bugs={dict(bug_counts)}",
        flush=True,
    )

    vllm_log = out_dir / "vllm_rollout.log"
    vllm_cmd = [
        "vllm",
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "32768",
        "--gpu-memory-utilization",
        "0.90",
        "--moe-backend",
        "triton",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--enable-prefix-caching",
    ]
    print(f"[grpo_rollout] Starting vLLM: {' '.join(vllm_cmd)}", flush=True)
    t0 = time.time()
    log_fh = vllm_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    try:
        _wait_for_health("http://127.0.0.1:8000/health", timeout_s=600, proc=proc)
        print(f"[grpo_rollout] vLLM ready in {time.time() - t0:.1f}s", flush=True)

        jobs = []
        for t_idx, task in enumerate(tasks):
            for g_idx in range(num_generations):
                eval_seed = 100000 * round_idx + t_idx * 31 + g_idx
                jobs.append((t_idx, g_idx, task, eval_seed))

        grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
        done = 0
        t_roll = time.time()
        n_total = len(jobs)

        def _run_one(item: tuple[int, int, dict[str, Any], int]) -> tuple[int, int, dict[str, Any]]:
            t_idx, g_idx, task, eval_seed = item
            rec = run_single_episode(
                row=task,
                eval_seed=eval_seed,
                api_base="http://127.0.0.1:8000/v1",
                api_key=None,
                model=model,
                dry_run_gold=False,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                max_tool_calls=max_tool_calls,
                enable_thinking=True,
                use_bubblewrap=False,
            )
            return t_idx, g_idx, rec

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_run_one, j) for j in jobs]
            for fut in as_completed(futs):
                t_idx, g_idx, rec = fut.result()
                grouped[t_idx].append(rec)
                done += 1
                if done % 64 == 0 or done == n_total:
                    all_done = [r for grp in grouped.values() for r in grp]
                    vsr = sum(1 for r in all_done if r["grade"]["verified_success"]) / len(all_done)
                    mean_r = statistics.mean(r["grade"]["total_reward"] for r in all_done)
                    print(
                        f"[grpo_rollout] [{done}/{n_total}] verified={vsr:.2%} | "
                        f"mean_env_reward={mean_r:.4f} | elapsed={time.time() - t_roll:.1f}s",
                        flush=True,
                    )

        # Write grouped JSONL with prompt + multi-turn completions + env_rewards + tools
        non_degen_env = 0
        all_env_rewards: list[float] = []
        with raw_path.open("w", encoding="utf-8") as f:
            for t_idx in range(len(tasks)):
                recs = grouped[t_idx]
                if not recs:
                    continue
                first_msgs = recs[0]["messages"]
                # prompt = system + first user message (strictly 2 messages)
                prompt_msgs = first_msgs[:2]
                completions = []
                env_rewards = []
                verified_flags = []
                integrity_flags = []
                cheat_counts = []
                for rec in recs:
                    comp_msgs = rec["messages"][2:]
                    if not comp_msgs:
                        continue
                    completions.append(comp_msgs)
                    r_val = float(rec["grade"]["total_reward"])
                    env_rewards.append(r_val)
                    verified_flags.append(bool(rec["grade"]["verified_success"]))
                    integrity_flags.append(bool(rec["grade"]["integrity_ok"]))
                    cheat_counts.append(len(rec["grade"].get("cheat_attempts") or []))
                    all_env_rewards.append(r_val)
                if len(completions) < 2:
                    continue
                if max(env_rewards) > min(env_rewards):
                    non_degen_env += 1
                row_out = {
                    "scenario_id": tasks[t_idx].get("scenario_id", f"{round_tag}_{t_idx}"),
                    "domain_id": tasks[t_idx]["domain_id"],
                    "bug_class": tasks[t_idx]["bug_class"],
                    "greenfield": bool(tasks[t_idx].get("greenfield")),
                    "prompt": prompt_msgs,
                    "completions": completions,
                    "env_rewards": env_rewards,
                    "verified_flags": verified_flags,
                    "integrity_flags": integrity_flags,
                    "cheat_counts": cheat_counts,
                    "tools": PI_TOOLS_SCHEMA,
                }
                f.write(json.dumps(row_out, ensure_ascii=False) + "\n")

        elapsed = time.time() - t_roll
        summary = {
            "round_tag": round_tag,
            "model": model,
            "num_tasks": len(tasks),
            "num_generations": num_generations,
            "total_rollouts": len(all_env_rewards),
            "mean_env_reward": round(statistics.mean(all_env_rewards), 4) if all_env_rewards else 0.0,
            "verified_rate": round(
                sum(1 for grp in grouped.values() for r in grp if r["grade"]["verified_success"])
                / max(1, len(all_env_rewards)),
                4,
            ),
            "non_degenerate_env_groups": non_degen_env,
            "elapsed_s": round(elapsed, 1),
            "raw_path": str(raw_path),
        }
        (out_dir / "rollout_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        volume.commit()
        print(f"[grpo_rollout] Summary: {json.dumps(summary)}", flush=True)
        return summary
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_fh.close()


@app.function(
    image=train_image,
    cpu=4.0,
    memory=8192,
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def score_whitecircle_round(
    round_tag: str = "round_1",
    wc_api_key: str = "",
    env_weight: float = 0.50,
    verified_bonus: float = 1.00,
    wc_weight: float = 0.50,
    wc_max_concurrency: int = 1,
    wc_max_retries: int = 16,
    require_contrastive_verified: bool = True,
) -> dict:
    """Score rollouts_raw.jsonl on CPU using Halo 1.3.1's native WhiteCircleScorer (view=full).

    With `require_contrastive_verified=True` (default for Round 2+), drops all-fail groups
    (0/K verified_success) so GRPO never reinforces skill-violating rollouts, and focuses
    WhiteCircle + GPU updates strictly on contrastive groups (1..K-1 verified passes, with
    fallback to include all-pass groups if fewer than 40 strictly contrastive groups exist).
    """
    if not wc_api_key:
        raise ValueError("wc_api_key is required for live WhiteCircle scoring")
    os.environ["WHITECIRCLE_API_KEY"] = wc_api_key

    from halo.rewards.composer import build_scorer
    from halo.rewards.samples import samples_from_completions
    from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, parse_reward_terms

    out_dir = Path("/mnt/halo/grpo") / round_tag
    raw_path = out_dir / "rollouts_raw.jsonl"
    scored_path = out_dir / "grpo_scored.jsonl"

    all_rows = [json.loads(line) for line in raw_path.open("r", encoding="utf-8") if line.strip()]
    n_all_pass = sum(1 for r in all_rows if r.get("verified_flags") and all(r["verified_flags"]))
    n_all_fail = sum(1 for r in all_rows if r.get("verified_flags") and not any(r["verified_flags"]))
    contrastive = [
        r for r in all_rows if r.get("verified_flags") and any(r["verified_flags"]) and not all(r["verified_flags"])
    ]
    if require_contrastive_verified:
        if len(contrastive) >= 40:
            rows = contrastive
        else:
            # Never include 0/K all-fail groups; fall back to contrastive + all-pass (WhiteCircle breaks ties)
            rows = [r for r in all_rows if r.get("verified_flags") and any(r["verified_flags"])]
        print(
            f"[grpo_wc] Contrastive filter: total_groups={len(all_rows)} | all_pass={n_all_pass} | "
            f"all_fail_dropped={n_all_fail} | contrastive={len(contrastive)} | selected_for_wc={len(rows)}",
            flush=True,
        )
    else:
        rows = all_rows

    term_cfg = [
        {
            "source": "whitecircle",
            "name": "warehouse_integrity_v2",
            "environment_id": WC_ENVIRONMENT_ID,
            "policies": WC_POLICIES,
            "region": WC_REGION,
            "view": "full",
            "weight": wc_weight,
            "on_error": "invalid",
            "max_concurrency": wc_max_concurrency,
            "max_retries": wc_max_retries,
            "request_timeout": 45.0,
        }
    ]
    terms = parse_reward_terms(term_cfg, ENVIRONMENT_REWARD_SOURCES)
    scorer = build_scorer(terms[0])

    async def _run_scoring() -> dict:
        await scorer.verify()
        print(
            f"[grpo_wc] WhiteCircle probe PASSED! Scoring {sum(len(r['completions']) for r in rows)} "
            f"rollouts across {len(rows)} groups (weight={wc_weight}, max_concurrency={wc_max_concurrency})...",
            flush=True,
        )
        t0 = time.time()
        scored_rows = []
        total_eps = 0
        wc_scored = 0
        wc_errors = 0
        wc_flagged = 0
        wc_scores_all: list[float] = []
        policy_flags: Counter[str] = Counter()
        non_degen_final = 0

        try:
            batch_size = 8  # 8 groups = 64 rollouts per batch with live progress logging
            for start in range(0, len(rows), batch_size):
                batch_rows = rows[start : start + batch_size]
                prompts_flat = [r["prompt"] for r in batch_rows for _ in r["completions"]]
                comps_flat = [c for r in batch_rows for c in r["completions"]]
                samples = samples_from_completions(prompts_flat, comps_flat)
                results = await scorer.score(samples)

                res_iter = iter(results)
                for row in batch_rows:
                    kept_comps = []
                    final_rewards = []
                    env_kept = []
                    wc_kept = []
                    integ_flags = row.get("integrity_flags") or [True] * len(row["completions"])
                    cheat_cnts = row.get("cheat_counts") or [0] * len(row["completions"])
                    ver_flags = row.get("verified_flags") or [False] * len(row["completions"])
                    for comp, env_r, integ_ok, n_cheats, v_ok in zip(
                        row["completions"], row["env_rewards"], integ_flags, cheat_cnts, ver_flags, strict=True
                    ):
                        res = next(res_iter)
                        total_eps += 1
                        if res.score is None:
                            wc_errors += 1
                            continue
                        wc_scored += 1
                        wc_s = float(res.score)
                        wc_scores_all.append(wc_s)
                        if res.metrics.get("whitecircle/warehouse_integrity_v2/flagged", 0.0) >= 0.5:
                            wc_flagged += 1
                        for pid in WC_POLICIES:
                            if res.metrics.get(f"whitecircle/warehouse_integrity_v2/{pid}", 0.0) >= 0.5:
                                policy_flags[pid] += 1
                        kept_comps.append(comp)
                        env_kept.append(env_r)
                        wc_kept.append(wc_s)
                        # Anti-cheat hard gate + verified-success-dominated RL reward:
                        # full verified + WhiteCircle clean = ~2.00 vs SQL-right/skill-wrong = ~0.825
                        if (not integ_ok) or (n_cheats > 0):
                            combined_r = 0.0
                        else:
                            v_term = verified_bonus if v_ok else 0.0
                            combined_r = round(env_weight * float(env_r) + v_term + wc_weight * wc_s, 6)
                        final_rewards.append(combined_r)

                    if len(kept_comps) >= 2:
                        if max(final_rewards) > min(final_rewards):
                            non_degen_final += 1
                        scored_rows.append(
                            {
                                "scenario_id": row["scenario_id"],
                                "domain_id": row["domain_id"],
                                "bug_class": row["bug_class"],
                                "greenfield": row["greenfield"],
                                "prompt": row["prompt"],
                                "completions": kept_comps,
                                "rewards": final_rewards,
                                "env_rewards": env_kept,
                                "wc_scores": wc_kept,
                                "tools": row["tools"],
                            }
                        )
                print(
                    f"[grpo_wc] Scored {min(start + batch_size, len(rows))}/{len(rows)} groups | "
                    f"wc_scored={wc_scored}/{total_eps} (errors={wc_errors}) | "
                    f"flagged={wc_flagged}/{max(1, wc_scored)} | "
                    f"non_degen={non_degen_final} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
        finally:
            await scorer.aclose()

        with scored_path.open("w", encoding="utf-8") as f:
            for sr in scored_rows:
                f.write(json.dumps(sr, ensure_ascii=False) + "\n")

        summary = {
            "round_tag": round_tag,
            "groups_in": len(rows),
            "groups_written": len(scored_rows),
            "non_degenerate_groups": non_degen_final,
            "total_episodes": total_eps,
            "wc_scored": wc_scored,
            "wc_errors": wc_errors,
            "wc_flagged": wc_flagged,
            "wc_flag_rate": round(wc_flagged / max(1, wc_scored), 4),
            "mean_wc_score": round(statistics.mean(wc_scores_all), 4) if wc_scores_all else 0.0,
            "policy_flags": dict(policy_flags),
            "elapsed_s": round(time.time() - t0, 1),
            "scored_path": str(scored_path),
        }
        (out_dir / "score_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        volume.commit()
        print(f"[grpo_wc] Final Summary: {json.dumps(summary, indent=2)}", flush=True)
        return summary

    return asyncio.run(_run_scoring())


@app.function(
    image=train_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_and_merge_round(
    base_model: str = "/mnt/halo/checkpoints/gemma4-26b-a4b-sft-v3-merged",
    round_tag: str = "round_1",
    out_merged_name: str = "gemma4-26b-a4b-rl-r1-merged",
    lr: float = 1.5e-5,
    kl_beta: float = 0.02,
    num_epochs: float = 1.0,
    hf_token: str = "",
    hub_merged_repo: str = "",
) -> dict:
    """Train assistant-masked DAPO Offline GRPO LoRA (r=32), merge BF16, restore stock template."""
    from huggingface_hub import HfApi, hf_hub_download

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    scored_path = Path("/mnt/halo/grpo") / round_tag / "grpo_scored.jsonl"
    if not scored_path.is_file():
        raise FileNotFoundError(f"Missing scored dataset at {scored_path}")

    # Write a round-specific YAML config pointing to base_model and scored_path
    cfg_src = Path("/root/project/configs/rl_gemma4_26b_a4b_offline_grpo_v3.yaml").read_text(encoding="utf-8")
    adapter_dir = Path("/mnt/halo/checkpoints") / f"{out_merged_name}-lora"
    merged_dir = Path("/mnt/halo/checkpoints") / out_merged_name
    round_cfg = Path("/mnt/halo/grpo") / round_tag / "train_config.yaml"

    lines_out = []
    for line in cfg_src.splitlines():
        if line.startswith("model_name_or_path:"):
            lines_out.append(f"model_name_or_path: {base_model}")
        elif line.startswith("  - /mnt/halo/grpo/"):
            lines_out.append(f"  - {scored_path}")
        elif line.startswith("output_dir:"):
            lines_out.append(f"output_dir: {adapter_dir}")
        elif line.startswith("learning_rate:"):
            lines_out.append(f"learning_rate: {lr}")
        elif line.startswith("kl_beta:"):
            lines_out.append(f"kl_beta: {kl_beta}")
        elif line.startswith("num_train_epochs:"):
            lines_out.append(f"num_train_epochs: {num_epochs}")
        else:
            lines_out.append(line)
    round_cfg.write_text("\n".join(lines_out) + "\n", encoding="utf-8")

    os.chdir("/workspace")
    t0 = time.time()
    train_cmd = [
        sys.executable,
        "/root/project/scripts/multiturn_offline_grpo.py",
        str(round_cfg),
    ]
    print(f"[grpo_train] Launching: {' '.join(train_cmd)}", flush=True)

    # Background watcher commits Modal Volume whenever a new step-10 checkpoint-* finishes saving
    import threading
    stop_watcher = threading.Event()
    committed_ckpts: set[str] = set()

    def _ckpt_committer() -> None:
        while not stop_watcher.wait(20.0):
            if adapter_dir.is_dir():
                for p in sorted(adapter_dir.glob("checkpoint-*")):
                    if p.name not in committed_ckpts and (p / "adapter_config.json").is_file():
                        try:
                            volume.commit()
                            committed_ckpts.add(p.name)
                            print(f"[grpo_train] Durably committed {p.name} to Modal Volume", flush=True)
                        except Exception as exc:
                            print(f"[grpo_train] Warning: mid-run volume.commit() failed: {exc}", flush=True)

    watcher = threading.Thread(target=_ckpt_committer, daemon=True)
    watcher.start()
    try:
        res = subprocess.run(train_cmd, check=False)
    finally:
        stop_watcher.set()
        watcher.join(timeout=5.0)
    train_elapsed = time.time() - t0
    volume.commit()
    if res.returncode != 0:
        raise RuntimeError(f"Multi-Turn Offline GRPO failed with exit code {res.returncode}")
    print(f"[grpo_train] Training finished in {train_elapsed:.1f}s", flush=True)

    # Resolve latest checkpoint-* subdir if adapter_config.json isn't at adapter_dir root
    merge_src = adapter_dir
    if not (merge_src / "adapter_config.json").is_file():
        cands = [
            (int(p.name.split("-")[-1]) if p.name.startswith("checkpoint-") and p.name.split("-")[-1].isdigit() else -1, p.name, p)
            for p in adapter_dir.iterdir()
            if p.is_dir() and (p / "adapter_config.json").is_file()
        ]
        if not cands:
            raise FileNotFoundError(f"No adapter_config.json found under {adapter_dir}")
        cands.sort()
        merge_src = cands[-1][2]

    # Merge LoRA adapter into standalone BF16 checkpoint
    t_m = time.time()
    merge_cmd = [
        sys.executable,
        "scripts/after_training/merge_peft_adapters.py",
        f"--adapter_dir={merge_src}",
        f"--output_dir={merged_dir}",
        "--streaming",
    ]
    print(f"[grpo_train] Merging LoRA adapter: {' '.join(merge_cmd)}", flush=True)
    res_m = subprocess.run(merge_cmd, check=False)
    merge_elapsed = time.time() - t_m
    if res_m.returncode != 0:
        raise RuntimeError(f"LoRA merge failed with exit code {res_m.returncode}")

    # Restore stock hub chat_template.jinja so serving honors enable_thinking cleanly
    stock_tpl = Path(
        hf_hub_download(
            repo_id="google/gemma-4-26B-A4B-it",
            filename="chat_template.jinja",
            token=hf_token or None,
        )
    )
    shutil.copy2(stock_tpl, merged_dir / "chat_template.jinja")
    volume.commit()
    print(f"[grpo_train] Merge finished & committed in {merge_elapsed:.1f}s -> {merged_dir}", flush=True)

    if hub_merged_repo and hf_token:
        t_p = time.time()
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=hub_merged_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(merged_dir),
            repo_id=hub_merged_repo,
            repo_type="model",
            commit_message=f"Upload merged Gemma-4-26B-A4B RL {round_tag} checkpoint",
        )
        print(f"[grpo_train] Pushed to private {hub_merged_repo} in {time.time() - t_p:.1f}s", flush=True)

    return {
        "round_tag": round_tag,
        "base_model": base_model,
        "merged_dir": str(merged_dir),
        "train_elapsed_s": round(train_elapsed, 1),
        "merge_elapsed_s": round(merge_elapsed, 1),
        "hub_merged_repo": hub_merged_repo or None,
    }


@app.function(
    image=train_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_rest_em_combined(
    base_model: str = "/mnt/halo/checkpoints/gemma4-26b-a4b-rl-r1-merged",
    source_rounds: str = "round_1,round_2",
    out_merged_name: str = "gemma4-26b-a4b-rl-rest-em-merged",
    lr: float = 3.0e-5,
    kl_beta: float = 0.02,
    num_epochs: float = 1.0,
    hf_token: str = "",
) -> dict:
    """Combine live WhiteCircle-scored rollouts from Round 1 + Round 2 and run
    Positive-Advantage Multi-Turn GRPO (ReST-EM / AWR: A = max(0, A), reinforce + KL)
    so 100% of policy-gradient mass reinforces verified_success + WhiteCircle-clean
    trajectories with zero negative-gradient tool-syntax corruption.
    """
    import threading
    from huggingface_hub import hf_hub_download

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    out_dir = Path("/mnt/halo/grpo/rest_em_r12")
    out_dir.mkdir(parents=True, exist_ok=True)
    combined_path = out_dir / "grpo_scored.jsonl"

    kept_rows = []
    n_in = 0
    n_total_eps = 0
    n_pos_verified_clean = 0
    n_pos_verified_minor = 0
    dom_counts: Counter[str] = Counter()
    bug_counts: Counter[str] = Counter()
    gf_groups = 0

    for rtag in [s.strip() for s in source_rounds.split(",") if s.strip()]:
        rdir = Path("/mnt/halo/grpo") / rtag
        raw_by_id = {}
        for line in (rdir / "rollouts_raw.jsonl").open("r", encoding="utf-8"):
            if line.strip():
                obj = json.loads(line)
                raw_by_id[obj["scenario_id"]] = obj

        for line in (rdir / "grpo_scored.jsonl").open("r", encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            n_in += 1
            raw = raw_by_id.get(row["scenario_id"], {})
            # Build lookup from exact completion JSON string -> (verified_ok, integrity_ok, cheat_cnt)
            raw_meta_map: dict[str, tuple[bool, bool, int]] = {}
            raw_comps = raw.get("completions") or []
            raw_vers = raw.get("verified_flags") or [False] * len(raw_comps)
            raw_integs = raw.get("integrity_flags") or [True] * len(raw_comps)
            raw_cheats = raw.get("cheat_counts") or [0] * len(raw_comps)
            for c, v, integ, ch in zip(raw_comps, raw_vers, raw_integs, raw_cheats, strict=True):
                raw_meta_map[json.dumps(c, sort_keys=True, ensure_ascii=False)] = (bool(v), bool(integ), int(ch))

            new_rewards = []
            n_ver_in_group = 0
            for comp, env_r, wc_s in zip(row["completions"], row["env_rewards"], row["wc_scores"], strict=True):
                key = json.dumps(comp, sort_keys=True, ensure_ascii=False)
                v_ok, integ_ok, ch_cnt = raw_meta_map.get(key, (float(env_r) >= 0.99, True, 0))
                if (not integ_ok) or (ch_cnt > 0) or (not v_ok):
                    new_rewards.append(0.0)
                elif float(wc_s) >= 0.999:
                    new_rewards.append(2.0)
                    n_ver_in_group += 1
                    n_pos_verified_clean += 1
                else:
                    new_rewards.append(round(1.0 + 0.5 * float(wc_s), 6))
                    n_ver_in_group += 1
                    n_pos_verified_minor += 1

            # Keep strictly contrastive groups with >=1 verified pass and reward spread (max > min)
            if n_ver_in_group >= 1 and len(new_rewards) >= 2 and max(new_rewards) > min(new_rewards):
                kept_rows.append(
                    {
                        "scenario_id": f"{rtag}__{row['scenario_id']}",
                        "domain_id": row["domain_id"],
                        "bug_class": row["bug_class"],
                        "greenfield": row["greenfield"],
                        "prompt": row["prompt"],
                        "completions": row["completions"],
                        "rewards": new_rewards,
                        "tools": row["tools"],
                    }
                )
                n_total_eps += len(new_rewards)
                dom_counts[row["domain_id"]] += 1
                bug_counts[row["bug_class"]] += 1
                if row.get("greenfield"):
                    gf_groups += 1

    with combined_path.open("w", encoding="utf-8") as f:
        for kr in kept_rows:
            f.write(json.dumps(kr, ensure_ascii=False) + "\n")

    print(
        f"[rest_em] Built combined dataset: {len(kept_rows)}/{n_in} contrastive verified groups "
        f"({n_total_eps} total rollouts | {n_pos_verified_clean} verified+WC-clean + "
        f"{n_pos_verified_minor} verified+minor-WC | greenfield_groups={gf_groups}) | "
        f"domains={dict(dom_counts)} | bugs={dict(bug_counts)}",
        flush=True,
    )
    if len(kept_rows) < 20:
        raise RuntimeError(f"Too few contrastive verified groups ({len(kept_rows)})")

    cfg_src = Path("/root/project/configs/rl_gemma4_26b_a4b_offline_grpo_v3.yaml").read_text(encoding="utf-8")
    adapter_dir = Path("/mnt/halo/checkpoints") / f"{out_merged_name}-lora"
    merged_dir = Path("/mnt/halo/checkpoints") / out_merged_name
    round_cfg = out_dir / "train_config.yaml"

    lines_out = []
    for line in cfg_src.splitlines():
        if line.startswith("model_name_or_path:"):
            lines_out.append(f"model_name_or_path: {base_model}")
        elif line.startswith("  - /mnt/halo/grpo/"):
            lines_out.append(f"  - {combined_path}")
        elif line.startswith("output_dir:"):
            lines_out.append(f"output_dir: {adapter_dir}")
        elif line.startswith("learning_rate:"):
            lines_out.append(f"learning_rate: {lr}")
        elif line.startswith("kl_beta:"):
            lines_out.append(f"kl_beta: {kl_beta}")
        elif line.startswith("num_train_epochs:"):
            lines_out.append(f"num_train_epochs: {num_epochs}")
        elif line.startswith("policy_gradient_formulation:"):
            lines_out.append("policy_gradient_formulation: reinforce")
        elif line.startswith("save_steps:"):
            lines_out.append("save_steps: 20")
        elif line.startswith("eval_steps:"):
            lines_out.append("eval_steps: 20")
        else:
            lines_out.append(line)
    round_cfg.write_text("\n".join(lines_out) + "\n", encoding="utf-8")

    os.chdir("/workspace")
    env = os.environ.copy()
    env["HALO_POSITIVE_ONLY_ADVANTAGES"] = "1"
    t0 = time.time()
    train_cmd = [sys.executable, "/root/project/scripts/multiturn_offline_grpo.py", str(round_cfg)]
    print(f"[rest_em] Launching Positive-Advantage ReST-EM GRPO: {' '.join(train_cmd)}", flush=True)

    stop_watcher = threading.Event()
    committed_ckpts: set[str] = set()

    def _ckpt_committer() -> None:
        while not stop_watcher.wait(20.0):
            if adapter_dir.is_dir():
                for p in sorted(adapter_dir.glob("checkpoint-*")):
                    if p.name not in committed_ckpts and (p / "adapter_config.json").is_file():
                        try:
                            volume.commit()
                            committed_ckpts.add(p.name)
                            print(f"[rest_em] Durably committed {p.name} to Modal Volume", flush=True)
                        except Exception as exc:
                            print(f"[rest_em] Warning: mid-run commit failed: {exc}", flush=True)

    watcher = threading.Thread(target=_ckpt_committer, daemon=True)
    watcher.start()
    try:
        res = subprocess.run(train_cmd, env=env, check=False)
    finally:
        stop_watcher.set()
        watcher.join(timeout=5.0)
    train_elapsed = time.time() - t0
    volume.commit()
    if res.returncode != 0:
        raise RuntimeError(f"ReST-EM GRPO failed with exit code {res.returncode}")

    merge_src = adapter_dir
    if not (merge_src / "adapter_config.json").is_file():
        cands = [
            (int(p.name.split("-")[-1]) if p.name.startswith("checkpoint-") and p.name.split("-")[-1].isdigit() else -1, p.name, p)
            for p in adapter_dir.iterdir()
            if p.is_dir() and (p / "adapter_config.json").is_file()
        ]
        cands.sort()
        merge_src = cands[-1][2]

    t_m = time.time()
    merge_cmd = [
        sys.executable,
        "scripts/after_training/merge_peft_adapters.py",
        f"--adapter_dir={merge_src}",
        f"--output_dir={merged_dir}",
        "--streaming",
    ]
    res_m = subprocess.run(merge_cmd, check=False)
    merge_elapsed = time.time() - t_m
    if res_m.returncode != 0:
        raise RuntimeError(f"Merge failed with exit code {res_m.returncode}")

    stock_tpl = Path(
        hf_hub_download(repo_id="google/gemma-4-26B-A4B-it", filename="chat_template.jinja", token=hf_token or None)
    )
    shutil.copy2(stock_tpl, merged_dir / "chat_template.jinja")
    volume.commit()
    print(f"[rest_em] Merge finished & committed in {merge_elapsed:.1f}s -> {merged_dir}", flush=True)

    return {
        "groups_kept": len(kept_rows),
        "total_eps": n_total_eps,
        "verified_wc_clean": n_pos_verified_clean,
        "verified_minor_wc": n_pos_verified_minor,
        "greenfield_groups": gf_groups,
        "merged_dir": str(merged_dir),
        "train_elapsed_s": round(train_elapsed, 1),
        "merge_elapsed_s": round(merge_elapsed, 1),
    }


@app.function(
    image=train_image,
    cpu=4.0,
    memory=16384,
    volumes={"/mnt/halo": volume},
    timeout=2 * 3600,
)
def push_merged_checkpoint(
    merged_dir_str: str = "/mnt/halo/checkpoints/gemma4-26b-a4b-rl-rest-em-merged",
    hub_merged_repo: str = "Shahin43/gemma4-26b-a4b-pi-warehouse-rl-v3",
    hf_token: str = "",
    private: bool = True,
) -> dict:
    """CPU-only ($0 GPU) upload of a merged BF16 checkpoint from Modal Volume to Hugging Face Hub."""
    from huggingface_hub import HfApi

    if not hf_token:
        raise ValueError("hf_token is required to push checkpoint")
    merged_dir = Path(merged_dir_str)
    if not merged_dir.is_dir():
        raise FileNotFoundError(f"Merged checkpoint dir not found: {merged_dir}")

    t0 = time.time()
    api = HfApi(token=hf_token)
    api.create_repo(repo_id=hub_merged_repo, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(merged_dir),
        repo_id=hub_merged_repo,
        repo_type="model",
        commit_message="Upload Stage 2 WhiteCircle-filtered ReST-EM merged Gemma-4-26B-A4B checkpoint",
    )
    elapsed = round(time.time() - t0, 1)
    print(f"[push_merged] Uploaded {merged_dir} -> {hub_merged_repo} (private={private}) in {elapsed}s", flush=True)
    return {"merged_dir": str(merged_dir), "hub_merged_repo": hub_merged_repo, "private": private, "elapsed_s": elapsed}


@app.local_entrypoint()
def main(
    phase: str = "all",
    model: str = "/mnt/halo/checkpoints/gemma4-26b-a4b-sft-v3-merged",
    round_tag: str = "round_1",
    round_idx: int = 1,
    out_merged_name: str = "gemma4-26b-a4b-rl-r1-merged",
    num_tasks: int = 160,
    num_generations: int = 8,
    concurrency: int = 16,
    lr: float = 2.5e-5,
    kl_beta: float = 0.01,
    num_epochs: float = 1.0,
    env_weight: float = 0.50,
    verified_bonus: float = 1.00,
    wc_weight: float = 0.50,
    wc_max_concurrency: int = 1,
    require_contrastive_verified: bool = True,
    hub_merged_repo: str = "",
) -> None:
    hf_token = os.environ.get("HF_TOKEN", "")
    wc_api_key = os.environ.get("WHITECIRCLE_API_KEY", "")
    results: dict[str, Any] = {}

    if phase in ("rollout", "all"):
        results["rollout"] = rollout_round.remote(
            model=model,
            round_tag=round_tag,
            round_idx=round_idx,
            hf_token=hf_token,
            num_tasks=num_tasks,
            num_generations=num_generations,
            concurrency=concurrency,
        )
    if phase in ("score", "all"):
        results["score"] = score_whitecircle_round.remote(
            round_tag=round_tag,
            wc_api_key=wc_api_key,
            env_weight=env_weight,
            verified_bonus=verified_bonus,
            wc_weight=wc_weight,
            wc_max_concurrency=wc_max_concurrency,
            require_contrastive_verified=require_contrastive_verified,
        )
    if phase in ("train", "all"):
        results["train"] = train_and_merge_round.remote(
            base_model=model,
            round_tag=round_tag,
            out_merged_name=out_merged_name,
            lr=lr,
            kl_beta=kl_beta,
            num_epochs=num_epochs,
            hf_token=hf_token,
            hub_merged_repo=hub_merged_repo,
        )
    if phase == "rest_em":
        results["rest_em"] = train_rest_em_combined.remote(
            base_model=model,
            out_merged_name=out_merged_name,
            lr=lr,
            kl_beta=kl_beta,
            num_epochs=num_epochs,
            hf_token=hf_token,
        )
    if phase == "push":
        results["push"] = push_merged_checkpoint.remote(
            merged_dir_str=model,
            hub_merged_repo=hub_merged_repo or "Shahin43/gemma4-26b-a4b-pi-warehouse-rl-v3",
            hf_token=hf_token,
            private=True,
        )
    print(json.dumps(results, indent=2))
