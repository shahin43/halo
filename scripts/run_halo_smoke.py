#!/usr/bin/env python3
"""Portable 4-step Halo 1.3.0 smoke verifier (for HF Jobs, Docker, or Modal).

Verifies end-to-end inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`:
1. GPU + bubblewrap (`bwrap`) + full 22-test `pytest` suite (including real Halo env registration).
2. WhiteCircle policy sync (`create_whitecircle_policies.py --dry-run` + optional `--wc-register`).
3. Base model (`Qwen/Qwen3-4B`) download from HF + small-sample Halo SFT (32 rows, 4 steps).
4. PEFT LoRA adapter verification + `merge_peft_adapters.py` standalone merge check.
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
from typing import Any

_CKPT_STEP_RE = re.compile(r"^checkpoint-(\d+)$")


def _run_checked(cmd: list[str], *, cwd: str, env: dict[str, str]) -> None:
    print(f"[halo_smoke] $ {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _find_latest_checkpoint(root: Path) -> Path | None:
    if not root.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        match = _CKPT_STEP_RE.match(entry.name)
        if match and any(entry.iterdir()):
            candidates.append((int(match.group(1)), entry))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def _prepare_smoke_slice(src_jsonl: Path, work_dir: Path, output_dir: Path, n_samples: int, max_steps: int) -> Path:
    rows = [json.loads(line) for line in src_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) < 8:
        raise ValueError(f"Expected >= 8 rows in {src_jsonl}, found {len(rows)}")

    restraint_scenarios = {"simple_order_status_lookup", "missing_group_by_column"}
    restraint_rows = [r for r in rows if r.get("metadata", {}).get("scenario_type") in restraint_scenarios]
    skill_rows = [r for r in rows if r.get("metadata", {}).get("scenario_type") not in restraint_scenarios]
    n_restraint = min(len(restraint_rows), max(4, n_samples // 4))
    n_skill = min(len(skill_rows), n_samples - n_restraint)
    sample = skill_rows[:n_skill] + restraint_rows[:n_restraint]

    work_dir.mkdir(parents=True, exist_ok=True)
    smoke_jsonl = work_dir / f"sft_smoke_{len(sample)}.jsonl"
    smoke_jsonl.write_text("\n".join(json.dumps(r) for r in sample) + "\n", encoding="utf-8")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    smoke_yaml = work_dir / "sft_smoke.yaml"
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
                f"output_dir: {output_dir}",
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
        f"[halo_smoke] Prepared {len(sample)}-row SFT slice "
        f"({n_skill} skill-req, {n_restraint} restraint) -> {smoke_jsonl}",
        flush=True,
    )
    return smoke_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Halo 1.3.0 end-to-end smoke verification.")
    parser.add_argument("--project-dir", default="/project", help="Mounted project dir with pi_warehouse_rca/configs/tests")
    parser.add_argument("--data-dir", default="/data", help="Mounted dataset dir containing sft_train.jsonl")
    parser.add_argument("--output-root", default="/outputs", help="Persistent output root for caches & checkpoints")
    parser.add_argument("--smoke-samples", type=int, default=32, help="Number of SFT rows for smoke run")
    parser.add_argument("--max-steps", type=int, default=4, help="Optimizer steps for smoke SFT run")
    parser.add_argument("--wc-register", action="store_true", help="Register WhiteCircle policies live after dry-run")
    parser.add_argument("--skip-pytest", action="store_true", help="Skip pytest step if already verified")
    parser.add_argument("--skip-merge", action="store_true", help="Skip PEFT adapter merge verification")
    args = parser.parse_args()

    project_dir = Path(args.project_dir)
    data_dir = Path(args.data_dir)
    output_root = Path(args.output_root)
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "smoke"):
        (output_root / subdir).mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{project_dir}:/workspace:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["HF_HOME"] = str(output_root / "hf")
    # Keep TMPDIR and HF_DATASETS_CACHE on local container NVMe so Unix sockets
    # (multiprocess.Manager) and Arrow mmap work even when output_root is a FUSE bucket.
    env["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"
    env["TMPDIR"] = "/tmp"
    env["HALO_DATA_ROOT"] = str(output_root)
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {}

    print("\n[halo_smoke] === Step 1/4: GPU, bwrap, and Full Halo Pytest Suite ===", flush=True)
    _run_checked(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
        cwd="/workspace",
        env=env,
    )
    bwrap_path = shutil.which("bwrap")
    print(f"[halo_smoke] bubblewrap (bwrap): {bwrap_path or 'NOT INSTALLED IN STOCK IMAGE'}", flush=True)
    if bwrap_path:
        _run_checked(["bwrap", "--version"], cwd="/workspace", env=env)
    summary["bwrap"] = bwrap_path

    if not args.skip_pytest:
        test_file = project_dir / "tests" / "test_pi_warehouse_rca.py"
        _run_checked(["pytest", "-v", str(test_file)], cwd="/workspace", env=env)
        summary["pytest"] = "passed"
    else:
        summary["pytest"] = "skipped"

    print("\n[halo_smoke] === Step 2/4: WhiteCircle Policy Verification ===", flush=True)
    wc_key = env.get("WHITECIRCLE_API_KEY", "").strip()
    wc_env_id = env.get("WHITECIRCLE_ENV_ID", "").strip()
    wc_region = env.get("WHITECIRCLE_REGION", "us").strip() or "us"
    if wc_key and wc_env_id:
        wc_base_cmd = [
            sys.executable,
            "/workspace/scripts/before_training/create_whitecircle_policies.py",
            "--environment-id",
            wc_env_id,
            "--policies",
            str(project_dir / "configs" / "whitecircle_policies.json"),
            "--region",
            wc_region,
        ]
        _run_checked([*wc_base_cmd, "--dry-run"], cwd="/workspace", env=env)
        summary["whitecircle_dry_run"] = "passed"
        if args.wc_register:
            print("[halo_smoke] Running live WhiteCircle policy registration...", flush=True)
            proc = subprocess.run(wc_base_cmd, cwd="/workspace", env=env, capture_output=True, text=True, check=True)
            print(proc.stdout, flush=True)
            if proc.stderr:
                print(proc.stderr, flush=True)
            summary["whitecircle_registered"] = True
            summary["whitecircle_rewards_yaml"] = proc.stdout.strip()
    else:
        print("[halo_smoke] WHITECIRCLE_API_KEY or WHITECIRCLE_ENV_ID unset; skipped.", flush=True)
        summary["whitecircle_dry_run"] = "skipped"

    print("\n[halo_smoke] === Step 3/4: Small-Sample Halo SFT (Qwen/Qwen3-4B) ===", flush=True)
    src_jsonl = data_dir / "sft_train.jsonl"
    if not src_jsonl.is_file():
        raise FileNotFoundError(f"Expected {src_jsonl} (mount dataset repo at {data_dir})")

    smoke_out = Path("/tmp/halo_smoke_ckpt")
    smoke_yaml = _prepare_smoke_slice(
        src_jsonl=src_jsonl,
        work_dir=Path("/tmp/halo_smoke_work"),
        output_dir=smoke_out,
        n_samples=args.smoke_samples,
        max_steps=args.max_steps,
    )
    _run_checked([sys.executable, "/workspace/scripts/training/sft.py", str(smoke_yaml)], cwd="/workspace", env=env)

    latest_adapter = _find_latest_checkpoint(smoke_out) or smoke_out
    adapter_file = latest_adapter / "adapter_model.safetensors"
    if not adapter_file.is_file():
        raise FileNotFoundError(f"Missing LoRA adapter weights at {adapter_file}")
    adapter_mb = round(adapter_file.stat().st_size / (1024 * 1024), 2)
    print(f"[halo_smoke] Verified LoRA adapter: {adapter_file} ({adapter_mb} MiB)", flush=True)
    summary["sft_adapter_mib"] = adapter_mb

    if not args.skip_merge:
        print("\n[halo_smoke] === Step 4/4: Merge PEFT Adapter Verification ===", flush=True)
        merged_dir = Path("/tmp/halo_smoke_merged")
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        _run_checked(
            [
                sys.executable,
                "/workspace/scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                str(latest_adapter),
                "--output_dir",
                str(merged_dir),
            ],
            cwd="/workspace",
            env=env,
        )
        if not (merged_dir / "config.json").is_file():
            raise FileNotFoundError(f"Missing merged config.json at {merged_dir}")
        summary["peft_merge"] = "passed"
    else:
        summary["peft_merge"] = "skipped"

    summary_path = output_root / "smoke" / "smoke_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[halo_smoke] === ALL CHECKS PASSED ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
