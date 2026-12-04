#!/usr/bin/env python3
"""Modal serverless GPU launcher for Pi-Warehouse-RCA (Halo 1.3.0 SFT, GRPO RL, and Eval).

Features:
- Persistent Modal Volume (`halo-pi-warehouse-vol`) mounted at `/vol` for datasets,
  checkpoints (`/vol/checkpoints/<run_name>`), and evaluation artifacts (`/vol/eval_results`).
- Stock Halo 1.3.0 container images (`halo:hopper-1.3.0` for H100/H200 and
  `halo:blackwell-1.3.0` for B200; override via `HALO_HOPPER_IMAGE` / `HALO_BLACKWELL_IMAGE`).
- Automatic checkpoint discovery & preemption recovery: scans `/vol/checkpoints/<run_name>`
  for the highest-step `checkpoint-*` directory and resumes automatically.
- Periodic + post-run `vol.commit()` plus optional private Hugging Face mirroring when
  `HF_CKPT_REPO` (and `HF_TOKEN`) are set in the environment.

Examples:
    modal run scripts/modal_launch.py --stage sft --gpu H100
    modal run scripts/modal_launch.py --stage rl-lora --gpu H100
    modal run scripts/modal_launch.py --stage rl-full --gpu H100
    modal run scripts/modal_launch.py --stage eval --gpu H100 --eval-split eval_heldout
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

VOLUME_NAME = "halo-pi-warehouse-vol"
VOL_MOUNT_PATH = Path("/vol")
REMOTE_WORKDIR = "/workspace/halo"

HOPPER_IMAGE_TAG = os.environ.get("HALO_HOPPER_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
BLACKWELL_IMAGE_TAG = os.environ.get("HALO_BLACKWELL_IMAGE", "public.ecr.aws/whitecircle/halo:blackwell-1.3.0")

STAGE_CONFIGS: dict[str, dict[str, Any]] = {
    "sft": {
        "config": "configs/sft_qwen3_4b_lora.yaml",
        "run_name": "qwen3-4b-pi-warehouse-sft-lora",
        "merged_name": "qwen3-4b-pi-warehouse-sft-merged",
        "default_gpus": 1,
    },
    "rl-lora": {
        "config": "configs/rl_qwen3_4b_lora.yaml",
        "run_name": "qwen3-4b-pi-warehouse-rl-lora",
        "default_gpus": 2,
    },
    "rl-full": {
        "config": "configs/rl_qwen3_4b_full.yaml",
        "run_name": "qwen3-4b-pi-warehouse-rl-full",
        "default_gpus": 2,
    },
    "eval": {
        "config": None,
        "run_name": "qwen3-4b-pi-warehouse-eval",
        "default_gpus": 1,
    },
}

_CKPT_STEP_RE = re.compile(r"^checkpoint-(\d+)$")

try:
    import modal
except ImportError:  # Allow local syntax/unit checks without modal installed
    modal = None  # type: ignore[assignment]


def find_latest_checkpoint(output_dir: str | Path) -> Path | None:
    """Return the highest-step `checkpoint-*` directory inside `output_dir`, if any."""
    root = Path(output_dir)
    if not root.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        match = _CKPT_STEP_RE.match(entry.name)
        if not match:
            continue
        # Ensure directory is non-empty so partially-created dirs do not break resume
        if any(entry.iterdir()):
            candidates.append((int(match.group(1)), entry))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def sync_checkpoint_to_hf(ckpt_dir: Path, run_name: str) -> None:
    """Optionally upload `ckpt_dir` to a private HF repo when `HF_CKPT_REPO` is set."""
    repo_id = os.environ.get("HF_CKPT_REPO", "").strip()
    token = os.environ.get("HF_TOKEN", "").strip()
    if not repo_id or not token:
        return
    try:
        from huggingface_hub import HfApi  # type: ignore
    except ImportError:
        print("[modal_launch] huggingface_hub not installed; skipping HF checkpoint sync.")
        return

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, private=True, exist_ok=True)
    path_in_repo = f"{run_name}/{ckpt_dir.name}"
    print(f"[modal_launch] Syncing {ckpt_dir} -> hf://{repo_id}/{path_in_repo} (private)...")
    api.upload_folder(
        folder_path=str(ckpt_dir),
        repo_id=repo_id,
        path_in_repo=path_in_repo,
        commit_message=f"Checkpoint backup: {run_name}/{ckpt_dir.name}",
    )


def _run_checked(cmd: list[str], env: dict[str, str] | None = None, cwd: str = REMOTE_WORKDIR) -> None:
    print(f"[modal_launch] $ {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _wait_for_vllm(url: str = "http://localhost:8000/health", timeout_s: int = 300) -> None:
    import urllib.error
    import urllib.request

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    print(f"[modal_launch] vLLM server ready at {url}", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(2.0)
    raise TimeoutError(f"vLLM rollout server did not become ready within {timeout_s}s at {url}")


def _start_periodic_vol_commit(
    vol_handle: Any,
    output_dir: Path,
    stop_event: threading.Event,
    interval_s: int = 120,
) -> threading.Thread:
    """Commit the Modal Volume whenever new checkpoints appear or every `interval_s`."""

    def _loop() -> None:
        last_seen: str | None = None
        while not stop_event.wait(timeout=interval_s):
            latest = find_latest_checkpoint(output_dir)
            latest_name = latest.name if latest else None
            if latest_name != last_seen:
                print(
                    f"[modal_launch] Committing volume for checkpoint {latest_name}...",
                    flush=True,
                )
                vol_handle.commit()
                last_seen = latest_name
            else:
                vol_handle.commit()

    thread = threading.Thread(target=_loop, daemon=True)
    thread.start()
    return thread


def _execute_stage(
    *,
    stage: str,
    vol_handle: Any,
    eval_model: str,
    eval_dataset: str,
    eval_split: str,
    eval_seeds: str,
    max_steps: int | None,
    offline: bool,
    dry_run: bool,
) -> dict[str, Any]:
    """Run SFT, RL (LoRA or Full-Weight), or clean-room Eval inside the Halo container."""
    if stage not in STAGE_CONFIGS:
        raise ValueError(f"Unknown stage '{stage}'. Expected one of: {sorted(STAGE_CONFIGS)}")

    spec = STAGE_CONFIGS[stage]
    run_name = spec["run_name"]
    output_dir = VOL_MOUNT_PATH / "checkpoints" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    (VOL_MOUNT_PATH / "eval_results").mkdir(parents=True, exist_ok=True)

    # Refresh volume state before scanning for prior checkpoints
    vol_handle.reload()
    latest_ckpt = find_latest_checkpoint(output_dir)
    if latest_ckpt:
        print(f"[modal_launch] Found existing checkpoint to resume: {latest_ckpt}", flush=True)
    else:
        print(f"[modal_launch] Starting fresh run in {output_dir}", flush=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REMOTE_WORKDIR}:{env.get('PYTHONPATH', '')}".rstrip(":")
    if offline:
        env["WANDB_DISABLED"] = "true"
        env["WANDB_MODE"] = "offline"

    if stage == "eval":
        # Clean-room evaluation: zero external API tokens and strictly --report_to=none
        clean_env = {
            k: v
            for k, v in env.items()
            if k
            not in {
                "WHITECIRCLE_API_KEY",
                "OPENAI_API_KEY",
                "NEBIUS_API_KEY",
                "BASETEN_API_KEY",
                "FIRECRAWL_API_KEY",
                "WANDB_API_KEY",
            }
        }
        out_json = VOL_MOUNT_PATH / "eval_results" / f"{Path(eval_model).name}_{eval_split}.json"
        cmd = [
            sys.executable,
            "-m",
            "pi_warehouse_rca.eval_runner",
            "--model",
            eval_model,
            "--dataset",
            eval_dataset,
            "--split",
            eval_split,
            "--seeds",
            eval_seeds,
            "--max-turns",
            "12",
            "--thinking",
            "off",
            "--report_to=none",
            "--output",
            str(out_json),
        ]
        if dry_run:
            print(f"[modal_launch] DRY RUN: {' '.join(shlex.quote(c) for c in cmd)}")
            return {"stage": stage, "dry_run": True, "command": cmd}
        _run_checked(cmd, env=clean_env)
        vol_handle.commit()
        return {"stage": stage, "eval_output": str(out_json)}

    config_path = spec["config"]
    stop_event = threading.Event()
    commit_thread = _start_periodic_vol_commit(vol_handle, output_dir, stop_event)
    vllm_proc: subprocess.Popen[str] | None = None

    try:
        if stage == "sft":
            cmd = ["halo", "launch", "sft", config_path]
            if latest_ckpt is not None:
                cmd.extend(["--resume_from_checkpoint", str(latest_ckpt)])
            if max_steps is not None:
                cmd.extend(["--max_steps", str(max_steps)])
            if offline:
                cmd.extend(["--report_to=none"])
            if dry_run:
                print(f"[modal_launch] DRY RUN: {' '.join(shlex.quote(c) for c in cmd)}")
                return {"stage": stage, "dry_run": True, "resume_ckpt": str(latest_ckpt)}
            _run_checked(cmd, env=env)

            merged_dir = VOL_MOUNT_PATH / "checkpoints" / spec["merged_name"]
            if not merged_dir.exists() or not any(merged_dir.iterdir()):
                final_adapter = find_latest_checkpoint(output_dir) or output_dir
                merge_cmd = [
                    "halo",
                    "run",
                    "merge-peft-adapters",
                    "--",
                    "--adapter_dir",
                    str(final_adapter),
                    "--output_dir",
                    str(merged_dir),
                ]
                _run_checked(merge_cmd, env=env)
        else:
            # Stage 2A (rl-lora) or Stage 2B (rl-full):
            # GPU 0 runs vLLM rollout server; GPU 1 runs Halo async GRPO trainer.
            sft_merged = VOL_MOUNT_PATH / "checkpoints" / "qwen3-4b-pi-warehouse-sft-merged"
            if not dry_run and not (sft_merged / "config.json").is_file():
                raise FileNotFoundError(f"Missing merged SFT rollout checkpoint: {sft_merged}")
            base_model = str(sft_merged)

            vllm_env = env.copy()
            vllm_env["CUDA_VISIBLE_DEVICES"] = "0"
            vllm_env["VLLM_SERVER_DEV_MODE"] = "1"
            vllm_cmd = [
                sys.executable,
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                base_model,
                "--port",
                "8000",
                "--dtype",
                "bfloat16",
                "--return-tokens-as-token-ids",
                "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
                "--logprobs-mode", "processed_logprobs",
                "--weight-transfer-config", '{"backend":"nccl"}',
                "--max-model-len",
                "16384",
            ]
            if dry_run:
                rl_cmd = [
                    "torchrun",
                    "--nproc_per_node=1",
                    "scripts/train_pi_warehouse_rl.py",
                    config_path,
                ]
                if latest_ckpt is not None:
                    rl_cmd.extend(["--resume_from_checkpoint", str(latest_ckpt)])
                if max_steps is not None:
                    rl_cmd.extend(["--max_steps", str(max_steps)])
                if offline:
                    rl_cmd.extend(["--report_to=none"])
                print(f"[modal_launch] DRY RUN vLLM: {' '.join(shlex.quote(c) for c in vllm_cmd)}")
                print(f"[modal_launch] DRY RUN GRPO: {' '.join(shlex.quote(c) for c in rl_cmd)}")
                return {"stage": stage, "dry_run": True, "resume_ckpt": str(latest_ckpt)}

            print(f"[modal_launch] Starting vLLM rollout server on GPU 0 ({base_model})...", flush=True)
            vllm_proc = subprocess.Popen(vllm_cmd, cwd=REMOTE_WORKDIR, env=vllm_env)
            _wait_for_vllm()

            trainer_env = env.copy()
            trainer_env["CUDA_VISIBLE_DEVICES"] = "1"
            rl_cmd = [
                "torchrun",
                "--nproc_per_node=1",
                "scripts/train_pi_warehouse_rl.py",
                config_path,
            ]
            if latest_ckpt is not None:
                rl_cmd.extend(["--resume_from_checkpoint", str(latest_ckpt)])
            if max_steps is not None:
                rl_cmd.extend(["--max_steps", str(max_steps)])
            if offline:
                rl_cmd.extend(["--report_to=none"])
            _run_checked(rl_cmd, env=trainer_env)
    finally:
        stop_event.set()
        commit_thread.join(timeout=5.0)
        if vllm_proc is not None and vllm_proc.poll() is None:
            vllm_proc.terminate()
            vllm_proc.wait(timeout=15)
        vol_handle.commit()

    final_ckpt = find_latest_checkpoint(output_dir) or output_dir
    sync_checkpoint_to_hf(final_ckpt, run_name)
    vol_handle.commit()
    return {
        "stage": stage,
        "output_dir": str(output_dir),
        "latest_checkpoint": str(final_ckpt),
    }


def _build_local_secrets() -> list[Any]:
    """Forward configured local training/tracking env vars into Modal without committing secrets."""
    if modal is None:
        return []
    keys = (
        "HF_TOKEN",
        "HF_CKPT_REPO",
        "WANDB_API_KEY",
        "WANDB_PROJECT",
        "WHITECIRCLE_API_KEY",
        "WHITECIRCLE_ENV_ID",
        "WHITECIRCLE_REGION",
    )
    payload = {k: os.environ[k] for k in keys if os.environ.get(k)}
    return [modal.Secret.from_dict(payload)] if payload else []


if modal is not None:
    app = modal.App("halo-pi-warehouse-rca")
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

    _REPO_IGNORE = [
        ".git/**",
        ".env",
        "checkpoints/**",
        "**/__pycache__/**",
        "*.pyc",
        "trajectories/**",
        "runs/**",
        "reports/**",
        "data/grounding/**",
        ".pytest_cache/**",
    ]

    hopper_image = modal.Image.from_registry(HOPPER_IMAGE_TAG).add_local_dir(
        ".",
        remote_path=REMOTE_WORKDIR,
        ignore=_REPO_IGNORE,
    )
    blackwell_image = modal.Image.from_registry(BLACKWELL_IMAGE_TAG).add_local_dir(
        ".",
        remote_path=REMOTE_WORKDIR,
        ignore=_REPO_IGNORE,
    )
    _SECRETS = _build_local_secrets()

    @app.function(
        image=hopper_image,
        gpu="H100:1",
        timeout=6 * 3600,
        volumes={str(VOL_MOUNT_PATH): vol},
        secrets=_SECRETS,
    )
    def run_hopper_1gpu(**kwargs: Any) -> dict[str, Any]:
        return _execute_stage(vol_handle=vol, **kwargs)

    @app.function(
        image=hopper_image,
        gpu="H100:2",
        timeout=8 * 3600,
        volumes={str(VOL_MOUNT_PATH): vol},
        secrets=_SECRETS,
    )
    def run_hopper_2gpu(**kwargs: Any) -> dict[str, Any]:
        return _execute_stage(vol_handle=vol, **kwargs)

    @app.function(
        image=blackwell_image,
        gpu="B200:1",
        timeout=6 * 3600,
        volumes={str(VOL_MOUNT_PATH): vol},
        secrets=_SECRETS,
    )
    def run_blackwell_1gpu(**kwargs: Any) -> dict[str, Any]:
        return _execute_stage(vol_handle=vol, **kwargs)

    @app.function(
        image=blackwell_image,
        gpu="B200:2",
        timeout=8 * 3600,
        volumes={str(VOL_MOUNT_PATH): vol},
        secrets=_SECRETS,
    )
    def run_blackwell_2gpu(**kwargs: Any) -> dict[str, Any]:
        return _execute_stage(vol_handle=vol, **kwargs)

    @app.local_entrypoint()
    def main(
        stage: str = "sft",
        gpu: str = "H100",
        num_gpus: int = 0,
        eval_model: str = "/vol/checkpoints/qwen3-4b-pi-warehouse-rl-lora",
        eval_dataset: str = "data/pi_warehouse_rca/eval_heldout.jsonl",
        eval_split: str = "eval_heldout",
        eval_seeds: str = "42,43,44",
        max_steps: int = 0,
        offline: bool = False,
        dry_run: bool = False,
    ) -> None:
        """Launch SFT, RL-LoRA, RL-Full, or Eval on Modal with persistent `/vol` checkpoints."""
        if stage not in STAGE_CONFIGS:
            raise SystemExit(f"Invalid --stage={stage!r}. Choose from {list(STAGE_CONFIGS)}.")

        gpu_norm = gpu.upper()
        if gpu_norm not in {"H100", "H200", "B200"}:
            raise SystemExit(f"Unsupported --gpu={gpu!r}. Choose from H100, H200, or B200.")

        gpus = num_gpus if num_gpus > 0 else int(STAGE_CONFIGS[stage]["default_gpus"])
        if gpus not in {1, 2}:
            raise SystemExit(f"Unsupported GPU count {gpus}; use 1 or 2.")

        kwargs: dict[str, Any] = {
            "stage": stage,
            "eval_model": eval_model,
            "eval_dataset": eval_dataset,
            "eval_split": eval_split,
            "eval_seeds": eval_seeds,
            "max_steps": max_steps if max_steps > 0 else None,
            "offline": offline,
            "dry_run": dry_run,
        }

        if gpu_norm == "B200":
            runner = run_blackwell_1gpu if gpus == 1 else run_blackwell_2gpu
        elif gpu_norm == "H200":
            base_fn = run_hopper_1gpu if gpus == 1 else run_hopper_2gpu
            runner = base_fn.with_options(gpu=f"H200:{gpus}")
        else:
            runner = run_hopper_1gpu if gpus == 1 else run_hopper_2gpu

        print(f"[modal_launch] Dispatching stage={stage} on {gpu_norm}:{gpus}...", flush=True)
        result = runner.remote(**kwargs)
        print(f"[modal_launch] Completed: {result}", flush=True)


if __name__ == "__main__":
    if modal is None:
        print(
            "The `modal` package is not installed in this local Python environment.\n"
            "Install it (`pip install modal`) and run:\n"
            "  modal run scripts/modal_launch.py --stage sft|rl-lora|rl-full|eval --gpu H100"
        )
        sys.exit(0)
