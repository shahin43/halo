#!/usr/bin/env python3
"""Stage 1 (v2) Full SFT runner for Halo 1.3.0 (HF Jobs / Docker).

1. Symlinks `/workspace/data/pi_warehouse_rca_v2 -> <data-dir>`.
2. Runs exact tokenizer length audit on `sft_train.jsonl` against `max_length=16384`
   (DATA_V2_BRIEF Section 6: logs count over max_length and asserts count == 0).
3. Runs `scripts/training/sft.py configs/sft_qwen3_4b_lora_v2.yaml` on local NVMe (`/tmp/sft_lora_v2_out`)
   while pushing checkpoints to private HF repo `Shahin43/qwen3-4b-pi-warehouse-sft-lora-v2`.
4. Copies `trainer_state.json` to `<output-root>/sft_v2/trainer_state.json`.
5. Merges PEFT adapter into standalone 4B checkpoint and pushes to private
   `Shahin43/qwen3-4b-pi-warehouse-sft-merged-v2`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

_CKPT_STEP_RE = re.compile(r"^checkpoint-(\d+)$")


def _run_checked(cmd: list[str], *, cwd: str, env: dict[str, str]) -> None:
    print(f"[stage1_sft_v2] $ {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _find_latest_checkpoint(root: Path) -> Path | None:
    if not root.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for entry in root.iterdir():
        if entry.is_dir():
            m = _CKPT_STEP_RE.match(entry.name)
            if m and any(entry.iterdir()):
                candidates.append((int(m.group(1)), entry))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def _audit_max_length(data_file: Path, model_id: str, max_length: int) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    lengths: list[int] = []
    over = 0
    for line in data_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ids = tok.apply_chat_template(
            row["messages"],
            tools=row.get("tools"),
            tokenize=True,
            add_generation_prompt=False,
        )
        n = len(ids)
        lengths.append(n)
        if n > max_length:
            over += 1
    lengths.sort()
    p50 = lengths[len(lengths) // 2] if lengths else 0
    p95 = lengths[int(0.95 * (len(lengths) - 1))] if lengths else 0
    mx = lengths[-1] if lengths else 0
    print(
        f"[stage1_sft_v2] Token length audit on {data_file.name}: rows={len(lengths)} | "
        f"p50={p50} | p95={p95} | max={mx} | over_{max_length}={over}",
        flush=True,
    )
    if over > 0:
        raise RuntimeError(
            f"DATA_V2_BRIEF Section 6 check FAILED: {over} training rows exceed max_length={max_length}!"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 1 v2 Halo 1.3.0 SFT + PEFT merge.")
    parser.add_argument("--project-dir", default="/outputs/project")
    parser.add_argument("--data-dir", default="/data")
    parser.add_argument("--output-root", default="/outputs")
    parser.add_argument("--merged-repo", default="Shahin43/qwen3-4b-pi-warehouse-sft-merged-v2")
    parser.add_argument("--max-length", type=int, default=16384)
    args = parser.parse_args()

    project_dir = Path(args.project_dir)
    data_dir = Path(args.data_dir)
    output_root = Path(args.output_root)
    (output_root / "hf").mkdir(parents=True, exist_ok=True)
    (output_root / "sft_v2").mkdir(parents=True, exist_ok=True)
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)

    ws_data = Path("/workspace/data")
    ws_data.mkdir(parents=True, exist_ok=True)
    link_path = ws_data / "pi_warehouse_rca_v2"
    if link_path.is_symlink() or link_path.exists():
        if link_path.is_symlink():
            link_path.unlink()
        else:
            shutil.rmtree(link_path)
    link_path.symlink_to(data_dir)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{project_dir}:/workspace:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["HF_HOME"] = str(output_root / "hf")
    env["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"
    env["TMPDIR"] = "/tmp"
    env["HALO_DATA_ROOT"] = str(output_root)

    os.environ["HF_HOME"] = env["HF_HOME"]
    _audit_max_length(data_dir / "sft_train.jsonl", "Qwen/Qwen3-4B", args.max_length)

    sft_out = Path("/tmp/sft_lora_v2_out")
    if sft_out.exists():
        shutil.rmtree(sft_out)
    sft_out.mkdir(parents=True, exist_ok=True)

    config_path = project_dir / "configs" / "sft_qwen3_4b_lora_v2.yaml"
    print("\n[stage1_sft_v2] === Step 1/3: Running v2 Halo SFT ===", flush=True)
    _run_checked(
        [
            sys.executable,
            str(project_dir / "scripts" / "training" / "sft.py"),
            str(config_path),
            f"--output_dir={sft_out}",
        ],
        cwd="/workspace",
        env=env,
    )

    latest_ckpt = _find_latest_checkpoint(sft_out)
    final_adapter = sft_out if (sft_out / "adapter_model.safetensors").is_file() else (latest_ckpt or sft_out)
    print(f"[stage1_sft_v2] Using adapter dir for merge: {final_adapter}", flush=True)

    for cand in (sft_out / "trainer_state.json", (latest_ckpt / "trainer_state.json") if latest_ckpt else None):
        if cand and cand.is_file():
            dst = output_root / "sft_v2" / "trainer_state.json"
            shutil.copy2(cand, dst)
            state = json.loads(cand.read_text(encoding="utf-8"))
            eval_pts = [h for h in state.get("log_history", []) if "eval_loss" in h]
            print(f"[stage1_sft_v2] Saved trainer_state.json ({len(eval_pts)} eval points) -> {dst}", flush=True)
            for pt in eval_pts:
                print(f"  step={pt.get('step')} epoch={pt.get('epoch')} eval_loss={pt.get('eval_loss')}", flush=True)
            break

    print("\n[stage1_sft_v2] === Step 2/3: Merging PEFT LoRA Adapter into Standalone Qwen3-4B ===", flush=True)
    merged_dir = Path("/tmp/sft_merged_v2_out")
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    _run_checked(
        [
            sys.executable,
            str(project_dir / "scripts" / "after_training" / "merge_peft_adapters.py"),
            "--adapter_dir",
            str(final_adapter),
            "--output_dir",
            str(merged_dir),
            "--dtype",
            "bfloat16",
        ],
        cwd="/workspace",
        env=env,
    )

    print(f"\n[stage1_sft_v2] === Step 3/3: Uploading Merged v2 Checkpoint -> {args.merged_repo} ===", flush=True)
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=args.merged_repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(merged_dir),
        repo_id=args.merged_repo,
        repo_type="model",
        commit_message="Upload Stage 1 v2 merged Qwen3-4B SFT checkpoint",
    )
    print(f"[stage1_sft_v2] COMPLETE: https://huggingface.co/{args.merged_repo}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
