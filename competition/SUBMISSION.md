# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, white-circle, baseten, openrouter, firecrawl, lovable
- Team lead: @shahin43
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

In Part 1 (branch `work`, `Qwen/Qwen3-4B`), our custom Pi harness Data Agent jumped from `4.0%` to `74.0%` on familiar schemas and `3.3%` to `65.8%` on unseen known-territory schemas (`final_a`), but dropped to `38.7%` on completely unseen 8-table billing schemas (`final_b`). In Part 2 (branch `ft-gemma`), we kept the exact same `4B` active parameters per token by stepping up to `google/gemma-4-26B-A4B-it` (26B MoE, 4B active) on **Halo 1.3.1** and **Modal `1x B200`**, reusing our Part 1 Data Factory hydrated with two new training-only 8-table schemas (`logistics_fleet` and `cloud_metering` in `pi_warehouse_rca_v3_domains/`, leaving the frozen dual-DB grader 100% untouched at `code_sha256: 87816166bfea0523`).

1. **Hydrated Data Factory (`Shahin43/pi-warehouse-rca-data-v3`):** Reused the 1,142 verified traces from Part 1 and added 144 newly verified 8-table traces from three frontier teachers (OpenRouter `qwen4-35b-a3b`, Baseten `GLM-5.4` and `DeepSeek-V4.1-Flash`) into `1,286` SFT traces and `3,200` RL practice tasks (all 4 eval splits remain SHA-256 byte-identical to Part 1; `0` seed, domain, or held-out-bug overlap).
2. **Stage 1 Fine-Tuning (SFT) + CPU Streaming BF16 Merge (`scripts/modal_gemma4_sft.py`):** 2 epochs (`130` steps, `3.70M` unmasked assistant tokens) on Modal `1x B200` preserving Gemma 4's built-in reasoning format (`configs/gemma4_thinking_sft.jinja`), followed by CPU-only streaming merge and stock `chat_template.jinja` restoration.
3. **Stage 2 Live WhiteCircle-Guided Filtered GRPO (`scripts/modal_gemma4_grpo_round.py`, `scripts/multiturn_offline_grpo.py`):** Extended Halo 1.3.1's `OfflineGRPOTrainer` with Gemma 4 assistant-only tool-output masking (`<|tool_response>...<tool_response|>` masked out of policy gradients while staying visible to attention) and decoupled each RL round across Modal containers (B200 live practice rollouts -> low-cost CPU `$0.05/hr` live WhiteCircle `view: full` scoring across all 5 `warehouse_integrity_v2` policies, `2,417` live runs scored -> B200 Filtered GRPO update + CPU streaming BF16 merge). After an ablation showed unclipped negative updates across long tool trajectories degraded tool-call syntax (`tool errors 1.37 -> 5.03`), filtering updates to positive-advantage verified winners (`A = max(0, A)`, `272` contrastive groups / `2,169` live WhiteCircle-scored rollouts, `kl_beta=0.02`, `129` steps) produced clean gains over both Base and SFT on all 4 locked splits in ~4-6 hours of GPU time (`~$35-$40` total compute).

## Result

Headline blind 3-seed `final_a` (`450` episodes: unseen `pharmacy` + `industrial`, 1x B200, `bf16`, Thinking ON, `temperature=0.6`, `top_p=0.95`, `max_tokens=4096`, `max_model_len=32768`, 24 tool-call budget, seeds `42,43,44`, `code_sha256: 87816166bfea0523`): **`43.56% +/- 1.66%` -> `74.89% +/- 2.06%` verified success (`+31.33 pts` vs Base; `+1.56 pts` vs Stage 1 SFT `73.33%`; `+9.11 pts` vs Part 1 Qwen3-4B RL `65.78%`)**.

- `blind final_a` (450 eps, 3 seeds, unseen `pharmacy` + `industrial`): `43.56% +/- 1.66%` (Base) -> `73.33% +/- 0.94%` (SFT) -> **`74.89% +/- 2.06%`** (RL; `96.2%` query pass, `82.0%` skill discipline, `35.2%` greenfield vs `3.7%` Base)
- `blind final_b` (450 eps, 3 seeds, unseen 8-table `subscription_billing`): `57.11% +/- 1.13%` (Base) -> `72.89% +/- 1.13%` (SFT) -> **`74.44% +/- 0.63%`** (RL; **`+35.77 pts`** over Part 1 Qwen3-4B RL `38.67%`, `87.0%` on bug-fix/lookup, `92.9%` query pass)
- `val` (300 eps, 3 seen schemas): `45.00%` (Base) -> `72.33%` (SFT) -> **`76.33%`** (RL; `+4.00 pts` vs SFT, `96.0%` query pass, `33.3%` greenfield vs `2.6%` Base)
- `dev_transfer` (180 eps, 3 seeds, unseen `pharmacy`): `38.33% +/- 2.36%` (Base) -> `71.67% +/- 1.36%` (SFT) -> **`73.33% +/- 1.36%`** (RL; `66.7%` zero-shot on held-out bug classes, `44.4%` greenfield vs `0.0%` Base)
- `4-split macro average` (1,380 eps/model): `46.00%` (Base) -> `72.56%` (SFT) -> **`74.75%`** (RL, while cutting average episode tokens by ~37% from `108.6k` to `68.0k`)
- `By SQL task type (Blind A + B combined, 900 eps)`:
  - Fixing user-reported SQL bugs (`684` eps): `57.9%` (Base) -> **`85.8%`** (RL; **`88.6%`** on unseen 8-table Blind B, beating `GLM-5.4` `80.7%` and matching `GPT-6.2-sol` `88.9%` on 8-table repair)
  - Triaging & read-only lookup (`90` eps): `56.7%` (Base) -> **`66.7%`** (RL; `100%` clean SQL, `75.6%` on 8-table Blind B vs `GLM-5.4` `66.7%`)
  - Writing greenfield SQL from scratch (`126` eps): `4.8%` (Base) -> `7.9%` (SFT) -> **`19.8%`** (RL; `2.5x` SFT, `35.2%` on Blind A, `82.5%` raw dual-DB SQL pass)
- `Frontier comparisons (same frozen grader 87816166bfea0523)`: Across combined blind splits (`final_a` + `final_b`), our 4B-active Gemma 4 RL checkpoint reaches **`74.67%`** (`672/900`), edging open-weight frontier **`zai-org/GLM-5.4`** (`74.00%`, `222/300`: `71.33%` on `final_a`, `76.67%` on `final_b`, `9.7` calls, `44.8k` tok), while trailing proprietary frontier **`openai/gpt-6.2-sol`** (`88.33%` on matched `n=60` slices per split, `8.65` calls, `0.19` tool errors, `34.4k` tok).

## How to reproduce

```bash
# 1. Verify unit tests & frozen grader integrity (144/144 passing, code_sha256 unchanged)
uvx --isolated pytest tests/test_pi_warehouse_rca_v2.py tests/test_v3_extra_domains.py

# 2. Reproduce Blind Test A (zero tokens, zero extra pip install)
python3 scripts/eval_submission_gemma4.py \
  --model Shahin43/gemma4-26b-a4b-pi-warehouse-rl-v3 \
  --split final_a --seeds 42,43,44 --report_to=none

# 3. Reproduce Blind Test B (unseen 8-table subscription_billing, 3 seeds)
python3 scripts/eval_submission_gemma4.py \
  --model Shahin43/gemma4-26b-a4b-pi-warehouse-rl-v3 \
  --split final_b --seeds 42,43,44 --report_to=none
```

Requires `1` x `B200` (or `H200`) GPU (~12 minutes on `halo:vllm-0.32.0-1.3.1`; automatically falls back to stock `transformers` SDPA on `halo:blackwell-1.3.1` / `halo:hopper-1.3.1` with zero extra `pip install` and zero API tokens). Replace `--model` with `google/gemma-4-26B-A4B-it` to reproduce the base model baselines.

**Artifacts (public by submission):**
- Part 2 Writeup (HF Space): https://huggingface.co/spaces/Shahin43/pi-warehouse-rca-gemma4
- Interactive Verification Portal (Lovable): https://shahin43-data-agent.lovable.app/
- Part 2 Launch Post (X): https://x.com/shahin43/status/2132105761044177348
- Final Model (`bf16`): https://huggingface.co/Shahin43/gemma4-26b-a4b-pi-warehouse-rl-v3
- Expanded Dataset & Locked Splits: https://huggingface.co/datasets/Shahin43/pi-warehouse-rca-data-v3
- Curated Pi Trajectories: `trajectories.tar.gz` (committed in repo, sanitized)

## What it builds on (Part 1 foundation & third-party materials)

- `google/gemma-4-26B-A4B-it`: https://huggingface.co/google/gemma-4-26B-A4B-it
- `whitecircle/halo`: https://github.com/whitecircle/halo (`base_commit: f46dfdbb0bd1217101ed308fd449485d0602d01e`)
- **Part 1 Writeup & Custom Pi Harness Benchmark (supporting foundation):** https://huggingface.co/spaces/Shahin43/pi-warehouse-rca-v2
- **Part 1 Dataset & Frozen Dual-DB Eval Splits:** https://huggingface.co/datasets/Shahin43/pi-warehouse-rca-data-v2
- **Part 1 Baseline Checkpoint (`Qwen/Qwen3-4B` RL, branch `work`):** https://huggingface.co/Shahin43/qwen3-4b-pi-warehouse-rl-lora-merged-v2
- **Interactive Verification Portal (Lovable):** https://shahin43-data-agent.lovable.app/

## Limits

On unseen 8-table `final_b`, Stage 2 Filtered GRPO reaches `87.0%` verified pass on bug-fix and lookup tickets (`74.44%` overall across all 450 episodes), but greenfield SQL creation from scratch on completely unfamiliar 8-table schemas remains hard (`8.3%` full pass despite `76.4%` dual-DB SQL pass, vs `35.2%` on `final_a` and `44.4%` on `dev_transfer`) and held-out `cross_table_reconciliation` sits at `37.8%`. In addition, our RL ablation confirmed that unclipped negative updates in multi-turn offline GRPO degrade tool-call syntax (`tool_errors: 1.37 -> 5.03`), which we resolved via WhiteCircle-filtered positive-only GRPO (`0` syntax drift, `4/4` split wins over SFT). Total Modal B200 compute spend across Base evals, Stage 1 SFT, Stage 2 live RL rounds, Filtered GRPO, and locked evals was ~$35-$40 (~4-6 hours GPU time, with CPU-only WhiteCircle scoring and CPU streaming BF16 merges eliminating idle GPU billing). Next phase focuses on quantized deployment (FP8/4-bit) and expanding the reusable Data Factory beyond SQL into full enterprise data operations.

## Acknowledgment

Trained with Halo 1.3.1 for the WhiteCircle Halo Competition, using Modal B200 compute, WhiteCircle live integrity policies, Baseten, OpenRouter, Firecrawl, Lovable, and Hugging Face Hub.
