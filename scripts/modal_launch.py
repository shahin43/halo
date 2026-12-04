#!/usr/bin/env python3
"""Modal serverless GPU launcher for Pi-Warehouse-RCA on stock Halo 1.3.0 images.

Features:
- Persistent Modal Volume v2 (`halo-pi-warehouse-vol`) mounted at `/vol` for datasets
  (`/vol/data/pi_warehouse_rca`), Hugging Face caches (`/vol/hf`), checkpoints
  (`/vol/checkpoints/<run_name>`), and evaluation artifacts (`/vol/eval_results`).
- Stock Halo 1.3.0 container images (`public.ecr.aws/whitecircle/halo:hopper-1.3.0` for
  H100/H200 and `:blackwell-1.3.0` for B200) with `.entrypoint([])` and selective mounts
  into `/workspace` so Halo's built-in `halo/` and `scripts/` remain completely intact.
- Dedicated `--stage smoke` pre-flight check (1x H100, ~5 min):
  1. Runs the full in-container test suite (`pytest`, including real Halo registration).
  2. Verifies WhiteCircle connectivity via `create_whitecircle_policies.py --dry-run`
     (and optional live registration with `--wc-register`).
  3. Downloads `Qwen/Qwen3-4B` into `/vol/hf` and runs a 32-sample / 4-step Halo SFT
     smoke run + PEFT adapter merge check.
- Automatic checkpoint discovery & preemption recovery for full SFT runs, plus clean-room
  evaluation (`--stage eval`, zero external API keys, `--report_to=none`).

Examples:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/modal_launch.py --stage smoke --gpu H100
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/modal_launch.py --stage smoke --gpu H100 --wc-register
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/modal_launch.py --stage sft --gpu H100
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/modal_launch.py --stage eval --gpu H100 --eval-model Qwen/Qwen3-4B --eval-split val
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

VOLUME_NAME = "halo-pi-warehouse-vol"
VOL_MOUNT_PATH = Path("/vol")
REMOTE_WORKDIR = "/workspace"
DEFAULT_HF_DATASET_REPO = os.environ.get("HF_DATASET_REPO", "Shahin43/pi-warehouse-rca-data")

HOPPER_IMAGE_TAG = os.environ.get("HALO_HOPPER_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
BLACKWELL_IMAGE_TAG = os.environ.get("HALO_BLACKWELL_IMAGE", "public.ecr.aws/whitecircle/halo:blackwell-1.3.0")

STAGE_CONFIGS: dict[str, dict[str, Any]] = {
    "smoke": {
        "config": "configs/sft_qwen3_4b_lora.yaml",
        "run_name": "qwen3-4b-pi-warehouse-sft-smoke",
        "merged_name": "qwen3-4b-pi-warehouse-sft-smoke-merged",
        "default_gpus": 1,
    },
    "sft": {
        "config": "configs/sft_qwen3_4b_lora.yaml",
        "run_name": "qwen3-4b-pi-warehouse-sft-lora",
        "merged_name": "qwen3-4b-pi-warehouse-sft-merged",
        "default_gpus": 1,
    },
    "eval": {
        "config": None,
        "run_name": "qwen3-4b-pi-warehouse-eval",
        "default_gpus": 1,
    },
    "wc-policies": {
        "config": "configs/whitecircle_policies.json",
        "run_name": "whitecircle-policies",
        "default_gpus": 1,
    },
}

_CKPT_STEP_RE = re.compile(r"^checkpoint-(\d+)$")

_FORWARDED_SECRET_KEYS = (
    "HF_TOKEN",
    "HF_CKPT_REPO",
    "HF_DATASET_REPO",
    "WANDB_API_KEY",
    "WANDB_PROJECT",
    "WHITECIRCLE_API_KEY",
    "WHITECIRCLE_ENV_ID",
    "WHITECIRCLE_REGION",
)

try:
    import modal
except ImportError:  # Allow local syntax/unit checks without modal installed
    modal = None  # type: ignore[assignment]


def _load_dotenv_values(dotenv_path: Path = Path(".env")) -> dict[str, str]:
    """Read key=value pairs from `.env` (if present) without logging secret values."""
    values: dict[str, str] = {}
    if not dotenv_path.is_file():
        return values
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key in _FORWARDED_SECRET_KEYS and val:
            values[key] = val
    return values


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


def _ensure_vol_dirs_and_data_link(
    *,
    vol_handle: Any,
    hf_dataset_repo: str = DEFAULT_HF_DATASET_REPO,
) -> None:
    """Create standard `/vol` dirs, fetch datasets from HF if missing, and symlink `/workspace/data/pi_warehouse_rca`."""
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "eval_results", "smoke", "data/pi_warehouse_rca"):
        (VOL_MOUNT_PATH / subdir).mkdir(parents=True, exist_ok=True)

    target_path = VOL_MOUNT_PATH / "data" / "pi_warehouse_rca"
    required_files = ("sft_train.jsonl", "rl_train.jsonl", "val.jsonl", "eval_heldout.jsonl", "eval_ood.jsonl")
    missing = [f for f in required_files if not (target_path / f).is_file()]
    if missing and hf_dataset_repo:
        from huggingface_hub import snapshot_download  # type: ignore

        print(
            f"[modal_launch] Missing {missing} in {target_path}; "
            f"downloading dataset splits from hf://datasets/{hf_dataset_repo}...",
            flush=True,
        )
        snapshot_download(
            repo_id=hf_dataset_repo,
            repo_type="dataset",
            local_dir=str(target_path),
            token=os.environ.get("HF_TOKEN") or None,
        )
        vol_handle.commit()
        print(f"[modal_launch] Cached dataset splits in {target_path}", flush=True)

    ws_data_parent = Path(REMOTE_WORKDIR) / "data"
    ws_data_parent.mkdir(parents=True, exist_ok=True)
    link_path = ws_data_parent / "pi_warehouse_rca"
    if link_path.is_symlink():
        if link_path.resolve() != target_path.resolve():
            link_path.unlink()
            link_path.symlink_to(target_path)
    elif not link_path.exists():
        link_path.symlink_to(target_path)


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
                print(f"[modal_launch] Committing volume for checkpoint {latest_name}...", flush=True)
                last_seen = latest_name
            vol_handle.commit()

    thread = threading.Thread(target=_loop, daemon=True)
    thread.start()
    return thread


def _run_whitecircle_check(*, env: dict[str, str], register_live: bool) -> dict[str, Any]:
    """Run Halo's `create_whitecircle_policies.py` dry-run and optional live sync."""
    wc_key = env.get("WHITECIRCLE_API_KEY", "").strip()
    wc_env_id = env.get("WHITECIRCLE_ENV_ID", "").strip()
    wc_region = env.get("WHITECIRCLE_REGION", "us").strip() or "us"
    if not wc_key or not wc_env_id:
        print("[modal_launch] WHITECIRCLE_API_KEY or WHITECIRCLE_ENV_ID not set; skipping WhiteCircle check.")
        return {"status": "skipped", "reason": "missing_env_vars"}

    base_cmd = [
        sys.executable,
        "/workspace/scripts/before_training/create_whitecircle_policies.py",
        "--environment-id",
        wc_env_id,
        "--policies",
        "/workspace/configs/whitecircle_policies.json",
        "--region",
        wc_region,
    ]
    print("[modal_launch] === WhiteCircle Policy Check (--dry-run) ===", flush=True)
    _run_checked([*base_cmd, "--dry-run"], env=env)

    result: dict[str, Any] = {"status": "dry_run_ok", "environment_id": wc_env_id, "region": wc_region}
    if register_live:
        print("[modal_launch] === WhiteCircle Live Registration ===", flush=True)
        proc = subprocess.run(base_cmd, cwd=REMOTE_WORKDIR, env=env, capture_output=True, text=True, check=True)
        print(proc.stdout, flush=True)
        if proc.stderr:
            print(proc.stderr, flush=True)
        result["status"] = "registered"
        result["rewards_yaml"] = proc.stdout.strip()
    return result


def _prepare_smoke_dataset_and_config(smoke_samples: int, max_steps: int) -> tuple[Path, Path, Path]:
    """Slice `smoke_samples` balanced rows from `sft_train.jsonl` and write a smoke YAML."""
    src_path = VOL_MOUNT_PATH / "data" / "pi_warehouse_rca" / "sft_train.jsonl"
    if not src_path.is_file():
        raise FileNotFoundError(
            f"Missing {src_path}. Stage datasets first with:\n"
            f"  modal volume put {VOLUME_NAME} data/pi_warehouse_rca /data/pi_warehouse_rca"
        )

    rows = [json.loads(line) for line in src_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) < 8:
        raise ValueError(f"Expected >= 8 rows in {src_path}, found {len(rows)}")

    # Pick a balanced slice of skill-required and context-restraint rows
    skill_rows = [r for r in rows if r.get("metadata", {}).get("skill_expected", True)]
    restraint_rows = [r for r in rows if not r.get("metadata", {}).get("skill_expected", True)]
    n_restraint = min(len(restraint_rows), max(4, smoke_samples // 4))
    n_skill = min(len(skill_rows), smoke_samples - n_restraint)
    sample = skill_rows[:n_skill] + restraint_rows[:n_restraint]

    smoke_dir = VOL_MOUNT_PATH / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    smoke_jsonl = smoke_dir / f"sft_smoke_{len(sample)}.jsonl"
    smoke_jsonl.write_text("\n".join(json.dumps(r) for r in sample) + "\n", encoding="utf-8")

    smoke_out = VOL_MOUNT_PATH / "checkpoints" / STAGE_CONFIGS["smoke"]["run_name"]
    if smoke_out.exists():
        shutil.rmtree(smoke_out)
    smoke_out.mkdir(parents=True, exist_ok=True)

    smoke_yaml = smoke_dir / "sft_smoke.yaml"
    smoke_yaml.write_text(
        "\n".join(
            [
                "# Auto-generated small-sample Halo 1.3.0 SFT smoke config",
                "model_name_or_path: Qwen/Qwen3-4B",
                "attn_implementation: flash_attention_2",
                "",
                "use_peft: true",
                "lora_r: 32",
                "lora_alpha: 64",
                "lora_dropout: 0.05",
                "lora_target_modules:",
                "  - q_proj",
                "  - k_proj",
                "  - v_proj",
                "  - o_proj",
                "  - gate_proj",
                "  - up_proj",
                "  - down_proj",
                "",
                f"dataset: [{smoke_jsonl}]",
                "conversation_field: messages",
                "tools_field: tools",
                'assistant_message_template: "<|im_start|>assistant\\n"',
                "train_on_completions_only: true",
                "test_size: 0.1",
                "max_length: 8192",
                "packing: true",
                "",
                "per_device_train_batch_size: 2",
                "per_device_eval_batch_size: 2",
                "gradient_accumulation_steps: 2",
                f"max_steps: {max_steps}",
                "learning_rate: 1.0e-4",
                "lr_scheduler_type: cosine",
                "warmup_steps: 1",
                "bf16: true",
                "gradient_checkpointing: true",
                "gradient_checkpointing_kwargs:",
                "  use_reentrant: false",
                "",
                f"output_dir: {smoke_out}",
                'eval_strategy: "no"',
                "save_strategy: steps",
                f"save_steps: {max_steps}",
                "save_total_limit: 2",
                "save_only_model: true",
                "logging_steps: 1",
                "logging_first_step: true",
                "report_to: none",
                "dataloader_num_workers: 2",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(
        f"[modal_launch] Prepared {len(sample)}-row smoke SFT dataset "
        f"({n_skill} skill-req, {n_restraint} restraint) -> {smoke_jsonl}",
        flush=True,
    )
    return smoke_jsonl, smoke_yaml, smoke_out


def _execute_stage(
    *,
    stage: str,
    vol_handle: Any,
    hf_dataset_repo: str,
    eval_model: str,
    eval_dataset: str,
    eval_split: str,
    eval_seeds: str,
    max_steps: int | None,
    smoke_samples: int,
    wc_register: bool,
    offline: bool,
    dry_run: bool,
) -> dict[str, Any]:
    """Run Smoke, SFT, WhiteCircle Policy Sync, or clean-room Eval inside Halo 1.3.0."""
    if stage not in STAGE_CONFIGS:
        raise ValueError(f"Unknown stage '{stage}'. Expected one of: {sorted(STAGE_CONFIGS)}")

    vol_handle.reload()
    _ensure_vol_dirs_and_data_link(vol_handle=vol_handle, hf_dataset_repo=hf_dataset_repo)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REMOTE_WORKDIR}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["HF_HOME"] = "/vol/hf"
    env["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"
    env["TMPDIR"] = "/tmp"
    env["HALO_DATA_ROOT"] = "/vol"
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    if offline:
        env["WANDB_DISABLED"] = "true"
        env["WANDB_MODE"] = "offline"

    if stage == "wc-policies":
        wc_res = _run_whitecircle_check(env=env, register_live=wc_register)
        return {"stage": stage, "whitecircle": wc_res}

    if stage == "smoke":
        print("[modal_launch] === Step 1/4: GPU, bwrap, and Halo Container Tests ===", flush=True)
        _run_checked(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], env=env)
        bwrap_path = shutil.which("bwrap")
        print(f"[modal_launch] bubblewrap (bwrap): {bwrap_path or 'NOT INSTALLED IN STOCK IMAGE'}", flush=True)
        if bwrap_path:
            _run_checked(["bwrap", "--version"], env=env)
        _run_checked(
            ["pytest", "-v", "/workspace/tests_pi_warehouse/test_pi_warehouse_rca.py"],
            env=env,
        )

        print("[modal_launch] === Step 2/4: WhiteCircle Policy Verification ===", flush=True)
        wc_res = _run_whitecircle_check(env=env, register_live=wc_register)

        print("[modal_launch] === Step 3/4: Small-Sample Halo SFT (Qwen/Qwen3-4B) ===", flush=True)
        steps = max_steps or 4
        smoke_jsonl, smoke_yaml, smoke_out = _prepare_smoke_dataset_and_config(smoke_samples, steps)
        sft_cmd = [sys.executable, "/workspace/scripts/training/sft.py", str(smoke_yaml)]
        if dry_run:
            print(f"[modal_launch] DRY RUN SFT: {' '.join(shlex.quote(c) for c in sft_cmd)}")
            return {"stage": stage, "dry_run": True, "whitecircle": wc_res, "smoke_jsonl": str(smoke_jsonl)}

        _run_checked(sft_cmd, env=env)

        latest_adapter = find_latest_checkpoint(smoke_out) or smoke_out
        adapter_weights = latest_adapter / "adapter_model.safetensors"
        if not adapter_weights.is_file():
            raise FileNotFoundError(f"Expected LoRA adapter weights at {adapter_weights}")
        print(
            f"[modal_launch] Verified LoRA adapter checkpoint: {adapter_weights} "
            f"({adapter_weights.stat().st_size / (1024 * 1024):.1f} MiB)",
            flush=True,
        )

        print("[modal_launch] === Step 4/4: Merge PEFT Adapter Verification ===", flush=True)
        merged_dir = VOL_MOUNT_PATH / "checkpoints" / STAGE_CONFIGS["smoke"]["merged_name"]
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        merge_cmd = [
            sys.executable,
            "/workspace/scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(latest_adapter),
            "--output_dir",
            str(merged_dir),
        ]
        _run_checked(merge_cmd, env=env)
        if not (merged_dir / "config.json").is_file():
            raise FileNotFoundError(f"Expected merged model config.json in {merged_dir}")

        vol_handle.commit()
        return {
            "stage": stage,
            "bwrap": bwrap_path,
            "whitecircle": wc_res,
            "smoke_samples": smoke_samples,
            "smoke_steps": steps,
            "adapter_checkpoint": str(latest_adapter),
            "merged_checkpoint": str(merged_dir),
        }

    if stage == "eval":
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
        out_json = VOL_MOUNT_PATH / "eval_results" / f"{Path(eval_model).name}_{eval_split}.jsonl"
        summary_json = VOL_MOUNT_PATH / "eval_results" / f"{Path(eval_model).name}_{eval_split}_summary.json"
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
            "--resume",
            "--report_to=none",
            "--output",
            str(out_json),
            "--summary-out",
            str(summary_json),
        ]
        if dry_run:
            print(f"[modal_launch] DRY RUN: {' '.join(shlex.quote(c) for c in cmd)}")
            return {"stage": stage, "dry_run": True, "command": cmd}
        _run_checked(cmd, env=clean_env)
        vol_handle.commit()
        return {"stage": stage, "eval_output": str(out_json), "summary": str(summary_json)}

    # Full Stage 1 SFT
    spec = STAGE_CONFIGS[stage]
    run_name = spec["run_name"]
    output_dir = VOL_MOUNT_PATH / "checkpoints" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = find_latest_checkpoint(output_dir)
    if latest_ckpt:
        print(f"[modal_launch] Found existing checkpoint to resume: {latest_ckpt}", flush=True)
    else:
        print(f"[modal_launch] Starting fresh SFT run in {output_dir}", flush=True)

    config_path = spec["config"]
    stop_event = threading.Event()
    commit_thread = _start_periodic_vol_commit(vol_handle, output_dir, stop_event)
    try:
        cmd = [sys.executable, "/workspace/scripts/training/sft.py", config_path]
        if latest_ckpt is not None:
            cmd.append(f"--resume_from_checkpoint={latest_ckpt}")
        if max_steps is not None:
            cmd.append(f"--max_steps={max_steps}")
        if offline:
            cmd.append("--report_to=none")
        if dry_run:
            print(f"[modal_launch] DRY RUN: {' '.join(shlex.quote(c) for c in cmd)}")
            return {"stage": stage, "dry_run": True, "resume_ckpt": str(latest_ckpt)}
        _run_checked(cmd, env=env)

        merged_dir = VOL_MOUNT_PATH / "checkpoints" / spec["merged_name"]
        final_adapter = find_latest_checkpoint(output_dir) or output_dir
        merge_cmd = [
            sys.executable,
            "/workspace/scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(final_adapter),
            "--output_dir",
            str(merged_dir),
        ]
        _run_checked(merge_cmd, env=env)
    finally:
        stop_event.set()
        commit_thread.join(timeout=5.0)
        vol_handle.commit()

    final_ckpt = find_latest_checkpoint(output_dir) or output_dir
    sync_checkpoint_to_hf(final_ckpt, run_name)
    vol_handle.commit()
    return {
        "stage": stage,
        "output_dir": str(output_dir),
        "latest_checkpoint": str(final_ckpt),
        "merged_checkpoint": str(VOL_MOUNT_PATH / "checkpoints" / spec["merged_name"]),
    }


def _build_local_secrets() -> list[Any]:
    """Forward configured local training/tracking env vars into Modal without logging secrets."""
    if modal is None:
        return []
    payload = _load_dotenv_values()
    for key in _FORWARDED_SECRET_KEYS:
        val = os.environ.get(key, "").strip()
        if val:
            payload[key] = val
    return [modal.Secret.from_dict(payload)] if payload else []


def _build_halo_image(tag: str) -> Any:
    """Attach our project files cleanly onto Halo 1.3.0's `/workspace`."""
    return (
        modal.Image.from_registry(tag)
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": "/workspace",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": "/vol/hf",
                "HF_DATASETS_CACHE": "/tmp/hf_datasets",
                "TMPDIR": "/tmp",
                "HALO_DATA_ROOT": "/vol",
                "HALO_IN_CONTAINER": "1",
            }
        )
        .add_local_dir("pi_warehouse_rca", remote_path="/workspace/pi_warehouse_rca", ignore=["**/__pycache__/**", "*.pyc"])
        .add_local_dir("configs", remote_path="/workspace/configs")
        .add_local_file(
            "tests/test_pi_warehouse_rca.py",
            remote_path="/workspace/tests_pi_warehouse/test_pi_warehouse_rca.py",
        )
        .add_local_file(
            "scripts/train_pi_warehouse_rl.py",
            remote_path="/workspace/scripts/train_pi_warehouse_rl.py",
        )
        .add_local_file(
            "scripts/run_pi_headless.py",
            remote_path="/workspace/scripts/run_pi_headless.py",
        )
    )


if modal is not None:
    app = modal.App("halo-pi-warehouse-rca")
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

    hopper_image = _build_halo_image(HOPPER_IMAGE_TAG)
    blackwell_image = _build_halo_image(BLACKWELL_IMAGE_TAG)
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
        image=blackwell_image,
        gpu="B200:1",
        timeout=6 * 3600,
        volumes={str(VOL_MOUNT_PATH): vol},
        secrets=_SECRETS,
    )
    def run_blackwell_1gpu(**kwargs: Any) -> dict[str, Any]:
        return _execute_stage(vol_handle=vol, **kwargs)

    @app.local_entrypoint()
    def main(
        stage: str = "smoke",
        gpu: str = "H100",
        hf_dataset_repo: str = DEFAULT_HF_DATASET_REPO,
        eval_model: str = "Qwen/Qwen3-4B",
        eval_dataset: str = "data/pi_warehouse_rca/val.jsonl",
        eval_split: str = "val",
        eval_seeds: str = "42,43,44",
        max_steps: int = 0,
        smoke_samples: int = 32,
        wc_register: bool = False,
        offline: bool = False,
        dry_run: bool = False,
    ) -> None:
        """Launch Smoke, SFT, WhiteCircle policy sync, or Eval on Modal with Volume v2."""
        if stage in {"rl-lora", "rl-full"}:
            raise SystemExit(
                "Halo 1.3.0 Async GRPO requires a separate vLLM rollout container (`halo:vllm-0.32.0-1.3.0`) "
                "beside the trainer container (`halo:hopper-1.3.0`). Run Stage 2 RL via Docker Compose on a "
                "2-GPU host (`docker-compose.vllm.yml`) or Hugging Face Jobs `--network-group`."
            )
        if stage not in STAGE_CONFIGS:
            raise SystemExit(f"Invalid --stage={stage!r}. Choose from {list(STAGE_CONFIGS)}.")

        gpu_norm = gpu.upper()
        if gpu_norm not in {"H100", "H200", "B200"}:
            raise SystemExit(f"Unsupported --gpu={gpu!r}. Choose from H100, H200, or B200.")

        kwargs: dict[str, Any] = {
            "stage": stage,
            "hf_dataset_repo": hf_dataset_repo,
            "eval_model": eval_model,
            "eval_dataset": eval_dataset,
            "eval_split": eval_split,
            "eval_seeds": eval_seeds,
            "max_steps": max_steps if max_steps > 0 else None,
            "smoke_samples": smoke_samples,
            "wc_register": wc_register,
            "offline": offline,
            "dry_run": dry_run,
        }

        if gpu_norm == "B200":
            runner = run_blackwell_1gpu
        elif gpu_norm == "H200":
            runner = run_hopper_1gpu.with_options(gpu="H200:1")
        else:
            runner = run_hopper_1gpu

        print(f"[modal_launch] Dispatching stage={stage} on {gpu_norm}:1...", flush=True)
        result = runner.remote(**kwargs)
        print(f"[modal_launch] Completed: {json.dumps(result, indent=2)}", flush=True)


if __name__ == "__main__":
    if modal is None:
        print(
            "The `modal` package is not installed in this local Python environment.\n"
            "Install it (`uv tool install modal`) and run:\n"
            "  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/modal_launch.py --stage smoke --gpu H100"
        )
        sys.exit(0)
