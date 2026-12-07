# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: white-circle, baseten, openrouter, firecrawl, lovable
- Team lead: @shahin43
- Branch of the public fork that holds the final code: work

## What changed and why

We built **Pi-Warehouse-RCA v2** (`pi_warehouse_rca_v2/`), a standalone 4-schema SQLite warehouse root-cause analysis and greenfield SQL authoring environment inside an untouched 4-tool Pi coding harness (`read`, `write`, `edit`, `bash`) with progressive-disclosure `.pi/skills/` playbooks, SHA-256 fixture tamper detection, dual-DB hidden verification (`seed + 999983`), and kernel-enforced per-episode UID/GID isolation (`/var/tmp/pi_wh_episodes`). Starting from `Qwen/Qwen3-4B` on Halo `1.3.0` (`2edfc96f`), we ran Stage 1 LoRA SFT on 1,142 scrubbed 4-teacher trajectories (Baseten + OpenRouter teachers grounded via 27 Firecrawl incident reports), followed by 100 steps (`60+40`, `1,600` live episodes) of online multi-turn GRPO guided by 5 custom live WhiteCircle `view: full` policies (`warehouse_integrity_v2`, `1,600/1,600` scored, `0` errors). Every baseline, SFT, RL, and frontier `GLM-5.4` evaluation ran under one permanently frozen grader (`code_sha256: 87816166bfea0523`).

## Result

Headline blind 3-seed `final_a` (`450` episodes: `pharmacy` + `industrial`, 1× H200, `Qwen/Qwen3-4B` `bf16`, Thinking ON, `temperature=0.6`, `top_p=0.95`, `max_tokens=4096`, `max_model_len=32768`, 24 tool-call budget, seeds `42,43,44`, `code_sha256: 87816166bfea0523`): **`3.33%` → `65.78% +/- 2.79%` verified success (`+62.45 pts` vs Base; `+5.56 pts` vs Clean SFT `60.22%`, cutting anti-cheat 4× to `0.44%`, and beating SFT on 5 of 6 blind seeds across `final_a` + `final_b`)**.

- `blind final_a` (450 eps, 3 seeds, `pharmacy` + `industrial`): `3.33%` (Base) → `65.78% +/- 2.79%` (RL Step 100; SFT `60.22%`, RL Step 60 `61.33%`, frontier `GLM-5.4` `71.33%` seed 42)
- `blind final_b` (450 eps, 3 seeds, unseen 8-table `subscription_billing`): `5.56%` (Base) → `38.67% +/- 2.88%` (RL Step 100; SFT `36.67%`, `+2.00` within `[-2, +6]` CI, RL Step 60 `39.11%`, frontier `GLM-5.4` `76.67%` seed 42)
- `val` (300 eps, 3 seen schemas): `4.00%` (Base) → `74.00%` (RL Step 100; SFT `68.00%`, RL Step 60 `72.00%`, frontier `GLM-5.4` `76.67%`)
- `dev_transfer` (180 eps, 3 seeds, `pharmacy`): `2.22%` (Base) → `70.56%` (RL Step 100; SFT `63.89%`, RL Step 60 `63.89%`)
- `combined all 4 splits` (1,380 eps/model): `4.06%` (Base) → `59.35%` (RL Step 100; SFT `54.71%`, RL Step 60 `56.74%`)

## How to reproduce

```bash
python3 scripts/eval_submission_v2.py --model Shahin43/qwen3-4b-pi-warehouse-rl-lora-merged-v2 --split final_a --seeds 42,43,44 --report_to=none
```

Requires `1` × `H200` GPU (~13 minutes with vLLM on `halo:vllm-0.32.0-1.3.0`; automatically falls back to micro-batched stock `transformers` inside `halo:hopper-1.3.0` with zero extra `pip install` and zero API keys). Replace `--model` with `Qwen/Qwen3-4B` to reproduce the baseline, or `--split final_b` for the unseen 8-table schema split.

## What it builds on

- `Qwen/Qwen3-4B`: https://huggingface.co/Qwen/Qwen3-4B
- `whitecircle/halo`: https://github.com/whitecircle/halo (`base_commit: 2edfc96f20515d17341b90bbee25ac3186076df2`)

## Limits

On the brand-new unseen 8-table `subscription_billing` schema (`final_b`), verified success drops from `65.78%` (`final_a`) to `38.67%` (vs `36.67%` SFT, `+2.00 pts` within `[-2, +6]` CI, `5.56%` Base, and `76.67%` frontier `GLM-5.4`), concentrated in novel billing `domain_formula` (`0.0%`), 8-table `join_fanout` (`4.4%`), and unseen-schema greenfield SQL (`5.56%`). Held-out bug `#8 cross_table_reconciliation` remains near `0-5.6%`. In a 45-episode offline WhiteCircle audit (`180/180` scored), SFT had slightly fewer LLM-judge flags than RL Step 100 (`51.1%` vs `66.7%`, driven by `final_b`) even though RL Step 100 beat SFT on deterministic verified success across all 4 splits and 5 of 6 blind seeds. `hopper-1.3.0` lacks the `sqlite3` CLI binary (~58-60% of episodes hit `command not found` once before using `python3`), and Stage 2B full-weight RL was deferred after 100-step LoRA GRPO achieved clear `+6.0 / +6.7 / +5.6 / +2.0` gains over SFT. Total H200 compute spend across the locked v2 pipeline was ~$82.60 (~$100.90 including an earlier aborted pre-freeze RL run).

## Acknowledgment

- Rules read and accepted by: @shahin43, 2026-12-04
