#!/usr/bin/env python3
"""Modal 1x B200 Stage 1 LoRA SFT + streaming BF16 merge for google/gemma-4-26B-A4B-it.

Uses Halo 1.3.1's official Blackwell image (`public.ecr.aws/whitecircle/halo:blackwell-1.3.1`)
and persistent Modal Volume v2 (`halo-runs`) where Gemma-4 weights are already cached.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("halo-pi-warehouse-gemma4-sft")

sft_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.1")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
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
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=sft_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    timeout=6 * 3600,
)
def run_sft_and_merge(
    hf_token: str = "",
    dataset_repo: str = "Shahin43/pi-warehouse-rca-data-v3",
    hub_merged_repo: str = "Shahin43/gemma4-26b-a4b-pi-warehouse-sft-v3",
    num_epochs: int = 2,
    lr: float = 1e-4,
    push_merged: bool = True,
) -> dict:
    from huggingface_hub import HfApi, hf_hub_download

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    for sub in ("hf", "hf/datasets", "data/v3", "checkpoints"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    # 1. Download v3 sft_train.jsonl onto volume
    src_sft = Path(
        hf_hub_download(
            repo_id=dataset_repo,
            filename="sft_train.jsonl",
            repo_type="dataset",
            token=hf_token or None,
        )
    )
    dst_sft = Path("/mnt/halo/data/v3/sft_train.jsonl")
    shutil.copy2(src_sft, dst_sft)
    n_rows = sum(1 for _ in dst_sft.open())
    print(f"[modal_gemma4_sft] Ready sft_train.jsonl ({n_rows} rows) at {dst_sft}", flush=True)

    adapter_dir = Path("/mnt/halo/checkpoints/gemma4-26b-a4b-sft-lora-v3")
    merged_dir = Path("/mnt/halo/checkpoints/gemma4-26b-a4b-sft-v3-merged")

    os.chdir("/workspace")
    t0 = time.time()
    sft_cmd = [
        sys.executable,
        "scripts/training/sft.py",
        "/root/project/configs/sft_gemma4_26b_a4b_lora_v3.yaml",
        f"--num_train_epochs={num_epochs}",
        f"--learning_rate={lr}",
        f"--output_dir={adapter_dir}",
        "--report_to=none",
    ]
    print(f"[modal_gemma4_sft] Launching SFT: {' '.join(sft_cmd)}", flush=True)
    res = subprocess.run(sft_cmd, check=False)
    sft_elapsed = time.time() - t0
    volume.commit()
    if res.returncode != 0:
        raise RuntimeError(f"SFT failed with exit code {res.returncode} after {sft_elapsed:.1f}s")
    print(f"[modal_gemma4_sft] SFT finished in {sft_elapsed:.1f}s", flush=True)

    # 2. Streaming BF16 adapter merge into standalone vLLM-ready checkpoint
    t_m = time.time()
    merge_cmd = [
        sys.executable,
        "scripts/after_training/merge_peft_adapters.py",
        f"--adapter_dir={adapter_dir}",
        f"--output_dir={merged_dir}",
        "--dtype=bfloat16",
        "--streaming",
    ]
    print(f"[modal_gemma4_sft] Merging LoRA adapter: {' '.join(merge_cmd)}", flush=True)
    res_m = subprocess.run(merge_cmd, check=False)
    merge_elapsed = time.time() - t_m
    if res_m.returncode != 0:
        raise RuntimeError(f"Merge failed with exit code {res_m.returncode}")

    # Restore stock hub chat_template.jinja so serving honors enable_thinking=True/False cleanly
    stock_tpl = Path(
        hf_hub_download(
            repo_id="google/gemma-4-26B-A4B-it",
            filename="chat_template.jinja",
            token=hf_token or None,
        )
    )
    shutil.copy2(stock_tpl, merged_dir / "chat_template.jinja")
    volume.commit()
    print(f"[modal_gemma4_sft] Merge finished & volume committed in {merge_elapsed:.1f}s -> {merged_dir}", flush=True)

    if push_merged and hf_token and hub_merged_repo:
        t_p = time.time()
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=hub_merged_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(merged_dir),
            repo_id=hub_merged_repo,
            repo_type="model",
            commit_message="Upload Stage 1 merged Gemma-4-26B-A4B SFT v3 checkpoint",
        )
        print(f"[modal_gemma4_sft] Pushed merged checkpoint to private {hub_merged_repo} in {time.time() - t_p:.1f}s", flush=True)

    return {
        "n_rows": n_rows,
        "sft_elapsed_s": round(sft_elapsed, 1),
        "merge_elapsed_s": round(merge_elapsed, 1),
        "merged_dir": str(merged_dir),
        "hub_merged_repo": hub_merged_repo if push_merged else None,
    }


@app.local_entrypoint()
def main(
    dataset_repo: str = "Shahin43/pi-warehouse-rca-data-v3",
    hub_merged_repo: str = "Shahin43/gemma4-26b-a4b-pi-warehouse-sft-v3",
    num_epochs: int = 2,
    lr: float = 1e-4,
    push_merged: bool = True,
) -> None:
    import json

    hf_token = os.environ.get("HF_TOKEN", "")
    res = run_sft_and_merge.remote(
        hf_token=hf_token,
        dataset_repo=dataset_repo,
        hub_merged_repo=hub_merged_repo,
        num_epochs=num_epochs,
        lr=lr,
        push_merged=push_merged,
    )
    print(json.dumps(res, indent=2))
