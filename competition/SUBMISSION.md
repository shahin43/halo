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

In Part 1 (branch `work`, `Qwen/Qwen3-4B`), our custom Pi harness Data Agent jumped from `3.3%` to `65.8%` on blind known-territory schemas (`final_a`), but dropped to `38.7%` on completely unseen 8-table billing schemas (`final_b`). In Part 2 (branch `ft-gemma`), we executed the exact roadmap we set out: scaling to `google/gemma-4-26B-A4B-it` (26B MoE, 4B active) on **Halo 1.3.1** and **Modal `1x B200`** while hydrating our Data Factory with two brand-new training-only 8-table domains (`logistics_fleet` and `cloud_metering` in `pi_warehouse_rca_v3_domains/`, leaving the frozen v2 dual-DB grader 100% untouched at `code_sha256: 87816166bfea0523`).

1. **Generic v3 Data Factory (`Shahin43/pi-warehouse-rca-data-v3`):** Combined 1,142 v2 verified traces with 144 newly screened zero-leakage 8-table traces from three frontier teachers (OpenRouter `qwen4-35b-a3b`, Baseten `GLM-5.4` and `DeepSeek-V4.1-Flash`) into `1,286` SFT traces and `3,200` RL tasks (all 4 eval splits remain SHA-256 byte-identical to v2; `0` seed, domain, or held-out-bug overlap).
2. **Stage 1 Attention LoRA SFT + CPU Streaming BF16 Merge (`scripts/modal_gemma4_sft.py`):** 2 epochs (`130` steps, `3.70M` unmasked assistant tokens) on Modal `1x B200` with thinking-parity chat template (`configs/gemma4_thinking_sft.jinja`), followed by CPU-only streaming merge and stock `chat_template.jinja` restoration.
3. **Stage 2 Decoupled Iterative Multi-Turn WhiteCircle-Guided GRPO (`scripts/modal_gemma4_grpo_round.py`, `scripts/multiturn_offline_grpo.py`):** Extended Halo 1.3.1's `OfflineGRPOTrainer` with Gemma-4 assistant-only tool-output masking (`<|tool_response>...<tool_response|>` masked out of policy gradients while staying visible to causal attention) and decoupled each RL round across Modal containers (B200 live rollouts -> CPU-only `$0.05/hr` live WhiteCircle `view: full` scoring across all 5 `warehouse_integrity_v2` policies -> B200 DAPO GRPO + streaming BF16 merge). After diagnosing unclipped negative-advantage tool-syntax degradation in Round 2b (`neg_kl=0.049`, tool errors `1.37 -> 5.03`), we ran WhiteCircle-filtered Positive-Advantage ReST-EM GRPO (`A = max(0, A)`, `272` contrastive verified groups / `2,169` live WhiteCircle-scored rollouts, `kl_beta=0.02`, `129` steps), achieving clean monotonic improvements over both Base and SFT on all 4 locked splits.

## Result

Headline blind 3-seed `final_a` (`450` episodes: unseen `pharmacy` + `industrial`, 1x B200, `bf16`, Thinking ON, `temperature=0.6`, `top_p=0.95`, `max_tokens=4096`, `max_model_len=32768`, 24 tool-call budget, seeds `42,43,44`, `code_sha256: 87816166bfea0523`): **`43.56% +/- 1.66%` -> `74.89% +/- 2.06%` verified success (`+31.33 pts` vs Base; `+1.56 pts` vs Stage 1 SFT `73.33%`; `+9.11 pts` vs Part 1 Qwen3-4B RL `65.78%`)**.

- `blind final_a` (450 eps, 3 seeds, unseen `pharmacy` + `industrial`): `43.56% +/- 1.66%` (Base) -> `73.33% +/- 0.94%` (SFT) -> **`74.89% +/- 2.06%`** (RL ReST-EM; `96.2%` query pass, `82.0%` skill discipline, `35.2%` greenfield vs `3.7%` Base)
- `blind final_b` (450 eps, 3 seeds, unseen 8-table `subscription_billing`): `57.11% +/- 1.13%` (Base) -> `72.89% +/- 1.13%` (SFT) -> **`74.44% +/- 0.63%`** (RL ReST-EM; **`+35.77 pts`** over Part 1 Qwen3-4B RL `38.67%`, `87.0%` on bug-fix/lookup, `92.9%` query pass)
- `val` (300 eps, 3 seen schemas): `45.00%` (Base) -> `72.33%` (SFT) -> **`76.33%`** (RL ReST-EM; `+4.00 pts` vs SFT, `96.0%` query pass, `33.3%` greenfield vs `2.6%` Base)
- `dev_transfer` (180 eps, 3 seeds, unseen `pharmacy`): `38.33% +/- 2.36%` (Base) -> `71.67% +/- 1.36%` (SFT) -> **`73.33% +/- 1.36%`** (RL ReST-EM; `66.7%` zero-shot on held-out bug classes, `44.4%` greenfield vs `0.0%` Base)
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
- Part 1 Writeup (HF Space): https://huggingface.co/spaces/Shahin43/pi-warehouse-rca-v2
- Interactive Verification Portal (Lovable): https://shahin43-data-agent.lovable.app
- Final Model (`bf16`): https://huggingface.co/Shahin43/gemma4-26b-a4b-pi-warehouse-rl-v3
- Dataset & Splits (v3): https://huggingface.co/datasets/Shahin43/pi-warehouse-rca-data-v3

## What it builds on

- `google/gemma-4-26B-A4B-it`: https://huggingface.co/google/gemma-4-26B-A4B-it
- `whitecircle/halo`: https://github.com/whitecircle/halo (`base_commit: f46dfdbb0bd1217101ed308fd449485d0602d01e`)
- Part 1 `Pi-Warehouse-RCA v2` frozen environment & verifier: https://huggingface.co/spaces/Shahin43/pi-warehouse-rca-v2

## Limits

On unseen 8-table `final_b`, Stage 2 RL reaches `87.0%` verified pass on bug-fix and lookup tickets (`74.44%` overall across all 450 episodes), but greenfield SQL creation from scratch on completely unfamiliar 8-table schemas remains hard (`8.3%`, up from `2.8%` SFT, vs `35.2%` on `final_a` and `44.4%` on `dev_transfer`) and held-out `cross_table_reconciliation` sits at `37.8%`. In addition, our Round 2b ablation confirmed that unclipped negative advantages in offline GRPO degrade multi-turn tool-call syntax (`tool_errors: 1.37 -> 5.03`), which we resolved via WhiteCircle-filtered Positive-Advantage ReST-EM GRPO (`0` syntax drift, `4/4` split wins over SFT). Total Modal B200 compute spend across Base evals, Stage 1 SFT, Stage 2 Rounds 1 and 2, ReST-EM GRPO, and locked evals was ~$35–$40 (with CPU-only WhiteCircle scoring and CPU streaming BF16 merges eliminating idle GPU billing).

## Acknowledgment

Trained with Halo 1.3.1 for the WhiteCircle Halo Competition, using Modal B200 compute, WhiteCircle live integrity policies, Baseten, OpenRouter, Firecrawl, Lovable, and Hugging Face Hub.
