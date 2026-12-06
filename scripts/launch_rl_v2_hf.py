#!/usr/bin/env python3
"""Local macOS orchestrator for Stage 2A (v2) Online GRPO on Hugging Face Jobs `--network-group`.

1. Loads secrets from `halo-private/.env` into subprocess env (NEVER prints secret values).
2. Syncs `halo/` (unmodified `base_commit` `2edfc96f`), `pi_warehouse_rca_v2/`, `scripts/`, and `configs/` to
   `hf://buckets/Shahin43/halo-runs/project/`.
3. Launches Job A (detached vLLM Rollout Server) on `--flavor h200` in a unique `--network-group`
   with `--network-alias vllm`.
4. Inside a `try: ... finally:` block (so Job A is ALWAYS cancelled on exit/error/interrupt):
   - Launches Job B (Halo 1.3.0 GRPO Trainer) in the same `--network-group`.
   - Waits for Job B with `hf jobs wait` (and prints job IDs so logs can be inspected live or post-run).
   - In `finally:`, runs `hf jobs cancel <vllm_job_id>` and `hf jobs ps` to confirm ZERO running jobs.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = REPO_ROOT / ".env"
BUCKET_PROJECT_ROOT = "hf://buckets/Shahin43/halo-runs/project"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DEFAULT_MODEL = "Shahin43/qwen3-4b-pi-warehouse-sft-merged-v2"
DATA_VOLUME = "hf://datasets/Shahin43/pi-warehouse-rca-data-v2:/data:ro"
OUTPUT_VOLUME = "hf://buckets/Shahin43/halo-runs:/outputs"


def _load_dotenv(env_file: Path) -> dict[str, str]:
    """Parse KEY=VALUE lines from `.env` without ever logging values."""
    loaded: dict[str, str] = {}
    if not env_file.is_file():
        raise FileNotFoundError(f"Expected .env file at {env_file}")
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
            val = val[1:-1]
        if key:
            loaded[key] = val
    return loaded


def _run_cmd(
    cmd: list[str],
    *,
    env: dict[str, str],
    capture: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    print(f"[launch_rl_v2_hf] $ {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    return subprocess.run(
        cmd,
        env=env,
        text=True,
        capture_output=capture,
        check=check,
    )


def _sync_project(env: dict[str, str], *, dry_run: bool, include_halo: bool = False) -> None:
    subdirs = ("halo", "pi_warehouse_rca_v2", "scripts", "configs") if include_halo else ("pi_warehouse_rca_v2", "scripts", "configs")
    for sub in subdirs:
        local_dir = REPO_ROOT / sub
        if not local_dir.is_dir():
            raise FileNotFoundError(f"Missing project directory to sync: {local_dir}")
        dest = f"{BUCKET_PROJECT_ROOT}/{sub}"
        cmd = [
            "hf",
            "buckets",
            "sync",
            str(local_dir),
            dest,
            "--exclude",
            "*__pycache__*",
            "--exclude",
            "*.pyc",
            "--exclude",
            "*.DS_Store",
        ]
        if dry_run:
            cmd.append("--dry-run")
        _run_cmd(cmd, env=env, check=True)


def _extract_job_id(stdout: str) -> str:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"Could not parse HF job ID from empty stdout: {stdout!r}")
    job_id = lines[-1]
    if " " in job_id:
        job_id = job_id.split()[-1]
    return job_id


def _wait_for_job_politely(job_id: str, env: dict[str, str], poll_interval_s: int = 30) -> int:
    """Poll `hf jobs inspect <job_id>` politely (30s interval) to avoid HF Hub API 429s."""
    terminal_ok = {"COMPLETED", "SUCCEEDED"}
    terminal_bad = {"ERROR", "FAILED", "CANCELED", "CANCELLED", "TIMEOUT"}
    last_stage = None
    while True:
        proc = subprocess.run(
            ["hf", "jobs", "inspect", "--format", "json", job_id],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            wait_s = 90 if ("429" in err or "rate limit" in err.lower()) else poll_interval_s
            print(f"[launch_rl_v2_hf] inspect {job_id} returned rc={proc.returncode}; retrying in {wait_s}s ({err[:160]})", flush=True)
            time.sleep(wait_s)
            continue
        try:
            payload = json.loads(proc.stdout)
            info = payload[0] if isinstance(payload, list) and payload else payload
            status = info.get("status") or {}
            stage = str(status.get("stage", "UNKNOWN")).upper()
            msg = status.get("message") or ""
        except Exception:
            stage, msg = "UNKNOWN", ""
        if stage != last_stage:
            print(f"[launch_rl_v2_hf] Trainer {job_id} stage={stage}" + (f" ({msg})" if msg else ""), flush=True)
            last_stage = stage
        if stage in terminal_ok:
            return 0
        if stage in terminal_bad:
            return 1
        time.sleep(poll_interval_s)


def _cancel_job(job_id: str, env: dict[str, str], label: str) -> None:
    print(f"[launch_rl_v2_hf] Cancelling {label} job {job_id} ...", flush=True)
    for attempt in range(1, 4):
        proc = _run_cmd(["hf", "jobs", "cancel", job_id], env=env, capture=True, check=False)
        if proc.returncode == 0:
            print(f"[launch_rl_v2_hf] Cancelled {label} job {job_id}.", flush=True)
            return
        err = (proc.stderr or proc.stdout).strip()
        print(f"[launch_rl_v2_hf] Cancel attempt {attempt}/3 returned rc={proc.returncode} for {job_id}: {err[:200]}", flush=True)
        if "429" in err or "rate limit" in err.lower():
            time.sleep(60)
        else:
            time.sleep(5)


def main() -> int:
    parser = argparse.ArgumentParser(description="Orchestrate Stage 2A v2 Online GRPO on HF Jobs.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="10-step smoke pilot (no hub push, 45m timeout)")
    mode.add_argument("--full", action="store_true", help="Option A 60-step RL run (hub push every 10 steps, 5h timeout)")

    parser.add_argument("--env-file", default=str(DEFAULT_ENV_FILE))
    parser.add_argument("--config", default=None, help="Trainer container config path (default: rl_qwen3_4b_lora_v2.yaml)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--output-subdir", default=None)
    parser.add_argument("--push-to-hub", choices=["true", "false"], default=None)
    parser.add_argument("--hub-model-id", default=None)
    parser.add_argument("--timeout", default=None)
    parser.add_argument("--network-group", default=None)
    parser.add_argument("--vllm-alias", default="vllm")
    parser.add_argument("--sync-halo", action="store_true", help="Also re-sync immutable halo/ base_commit tree")
    parser.add_argument("--skip-sync", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    is_full = bool(args.full)
    max_steps = args.max_steps if args.max_steps is not None else (60 if is_full else 10)
    save_steps = args.save_steps if args.save_steps is not None else 10
    output_subdir = args.output_subdir or ("rl_v2_full" if is_full else "rl_v2_pilot")
    push_to_hub = args.push_to_hub or ("true" if is_full else "false")
    timeout = args.timeout or ("5h" if is_full else "45m")
    stamp = time.strftime("%H%M%S")
    default_ng = f"halo-grpo-v2-{'full' if is_full else 'pilot'}-{stamp}"
    network_group = args.network_group or default_ng

    dotenv = _load_dotenv(Path(args.env_file))
    env = os.environ.copy()
    env.update(dotenv)

    for required_secret in ("HF_TOKEN", "WHITECIRCLE_API_KEY"):
        if not env.get(required_secret):
            raise RuntimeError(f"Missing required secret {required_secret} in {args.env_file}")
    print(
        f"[launch_rl_v2_hf] Loaded secrets from {args.env_file} (HF_TOKEN=set, WHITECIRCLE_API_KEY=set). "
        f"Mode={'full' if is_full else 'pilot'} | network_group={network_group} | "
        f"max_steps={max_steps} | save_steps={save_steps} | timeout={timeout}",
        flush=True,
    )

    if not args.skip_sync:
        print("\n[launch_rl_v2_hf] === Step 1/3: Syncing project files to HF bucket ===", flush=True)
        _sync_project(env, dry_run=args.dry_run, include_halo=args.sync_halo)

    vllm_cmd = [
        "hf",
        "jobs",
        "run",
        "--detach",
        "--quiet",
        "--name",
        f"{network_group}-vllm",
        "--flavor",
        args.flavor,
        "--timeout",
        timeout,
        "--network-group",
        network_group,
        "--network-alias",
        args.vllm_alias,
        "-e",
        "VLLM_SERVER_DEV_MODE=1",
        "-e",
        "HF_HOME=/tmp/hf",
        "--secrets",
        "HF_TOKEN",
        VLLM_IMAGE,
        "--",
        "vllm",
        "serve",
        args.model,
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--dtype",
        "bfloat16",
        "--weight-transfer-config",
        '{"backend":"nccl"}',
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--reasoning-parser",
        "qwen3",
        "--enable-prefix-caching",
        "--max-model-len",
        "32768",
        "--gpu-memory-utilization",
        "0.90",
    ]

    trainer_script_args = [
        "python3",
        "/outputs/project/scripts/run_stage2_rl_v2_trainer.py",
        "--vllm-alias",
        args.vllm_alias,
        "--vllm-port",
        "8000",
        "--max-steps",
        str(max_steps),
        "--save-steps",
        str(save_steps),
        "--output-subdir",
        output_subdir,
        "--push-to-hub",
        push_to_hub,
    ]
    if args.config:
        trainer_script_args.extend(["--config", args.config])
    if args.hub_model_id:
        trainer_script_args.extend(["--hub-model-id", args.hub_model_id])

    trainer_cmd = [
        "hf",
        "jobs",
        "run",
        "--detach",
        "--quiet",
        "--name",
        f"{network_group}-trainer",
        "--flavor",
        args.flavor,
        "--timeout",
        timeout,
        "--network-group",
        network_group,
        "--secrets",
        "HF_TOKEN",
        "--secrets",
        "WHITECIRCLE_API_KEY",
        "-v",
        OUTPUT_VOLUME,
        "-v",
        DATA_VOLUME,
        TRAINER_IMAGE,
        "--",
        *trainer_script_args,
    ]

    if args.dry_run:
        print("\n[launch_rl_v2_hf] DRY RUN: Job A (vLLM) command:")
        print("  " + " ".join(shlex.quote(c) for c in vllm_cmd))
        print("[launch_rl_v2_hf] DRY RUN: Job B (Trainer) command:")
        print("  " + " ".join(shlex.quote(c) for c in trainer_cmd))
        return 0

    print("\n[launch_rl_v2_hf] === Step 2/3: Launching Job A (vLLM Rollout Server) ===", flush=True)
    vllm_proc = _run_cmd(vllm_cmd, env=env, capture=True, check=True)
    vllm_job_id = _extract_job_id(vllm_proc.stdout)
    print(f"[launch_rl_v2_hf] Job A (vLLM) started: {vllm_job_id}", flush=True)

    trainer_job_id: str | None = None
    trainer_rc = 1
    interrupted = False
    try:
        print("\n[launch_rl_v2_hf] === Step 3/3: Launching Job B (GRPO Trainer) ===", flush=True)
        trainer_proc = _run_cmd(trainer_cmd, env=env, capture=True, check=True)
        trainer_job_id = _extract_job_id(trainer_proc.stdout)
        print(f"[launch_rl_v2_hf] Job B (Trainer) started: {trainer_job_id}", flush=True)
        print(
            f"[launch_rl_v2_hf] Inspect logs anytime with:\n"
            f"  hf jobs logs {vllm_job_id}\n"
            f"  hf jobs logs {trainer_job_id}",
            flush=True,
        )

        trainer_rc = _wait_for_job_politely(trainer_job_id, env, poll_interval_s=30)
        print(f"[launch_rl_v2_hf] Job B (Trainer) {trainer_job_id} exited with rc={trainer_rc}", flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print("\n[launch_rl_v2_hf] Interrupted! Cancelling active jobs...", flush=True)
        if trainer_job_id:
            _cancel_job(trainer_job_id, env, "Trainer")
    finally:
        _cancel_job(vllm_job_id, env, "vLLM")
        # Give HF Jobs API a moment to reflect cancellation, then verify active jobs.
        time.sleep(2.0)
        print("\n[launch_rl_v2_hf] === Verifying active HF Jobs (`hf jobs ps`) ===", flush=True)
        ps_proc = _run_cmd(["hf", "jobs", "ps"], env=env, capture=True, check=False)
        print(ps_proc.stdout.strip() or "(no output)", flush=True)
        if ps_proc.stderr.strip():
            print(ps_proc.stderr.strip(), flush=True)

    if interrupted:
        return 130
    return trainer_rc


if __name__ == "__main__":
    raise SystemExit(main())
