#!/usr/bin/env python3
"""Sync `configs/whitecircle_policies_v2.json` and register the 5 v2 WhiteCircle policies via a fast cpu-basic HF Job.

Uses Halo 1.3.0's official `/workspace/scripts/before_training/create_whitecircle_policies.py`:
- Prints the exact `--dry-run` SyncPlan (5 new `_v2` policies created, 5 legacy v1 policies detached from `halo-grpo`).
- When `--apply` is passed, applies the sync live and prints the resulting `rewards:` YAML with fresh v2 UUIDs.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = REPO_ROOT / ".env"
DEFAULT_ENV_ID = "15247297-e0c9-4792-a926-56b0bdaaa0ef"
BUCKET_PROJECT_ROOT = "hf://buckets/Shahin43/halo-runs/project"
TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"


def _load_dotenv(env_file: Path) -> dict[str, str]:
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


def _run(cmd: list[str], env: dict[str, str]) -> int:
    print(f"[wc_v2] $ {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Register v2 WhiteCircle policies via cpu-basic HF Job.")
    parser.add_argument("--env-file", default=str(DEFAULT_ENV_FILE))
    parser.add_argument("--environment-id", default=None)
    parser.add_argument("--region", default="us")
    parser.add_argument("--apply", action="store_true", help="Apply live registration after printing dry-run plan")
    args = parser.parse_args()

    dotenv = _load_dotenv(Path(args.env_file))
    env = os.environ.copy()
    env.update(dotenv)

    for key in ("HF_TOKEN", "WHITECIRCLE_API_KEY"):
        if not env.get(key):
            raise RuntimeError(f"Missing required secret {key} in {args.env_file}")

    env_id = args.environment_id or env.get("WHITECIRCLE_ENV_ID") or DEFAULT_ENV_ID
    region = args.region or env.get("WHITECIRCLE_REGION") or "us"

    # 1. Sync halo/ (exact base_commit 2edfc96f with PR #311), scripts/, and configs/ to HF bucket
    for sub in ("halo", "scripts", "configs"):
        sync_cmd = [
            "hf",
            "buckets",
            "sync",
            str(REPO_ROOT / sub),
            f"{BUCKET_PROJECT_ROOT}/{sub}",
            "--exclude",
            "*__pycache__*",
            "--exclude",
            "*.pyc",
            "--exclude",
            "*.DS_Store",
        ]
        rc = _run(sync_cmd, env=env)
        if rc != 0:
            return rc

    # 2. Run cpu-basic HF Job to dry-run (and optionally apply) 2edfc96f create_whitecircle_policies.py
    wc_tool = "/outputs/project/scripts/before_training/create_whitecircle_policies.py"
    inner_steps = [
        "pip install -q --no-cache-dir --upgrade 'whitecircle>=0.2.0'",
        "export PYTHONPATH=/outputs/project:/workspace",
        "echo '=== DRY-RUN SYNC PLAN ==='",
        (
            f"python3 {wc_tool} "
            f"--environment-id {shlex.quote(env_id)} "
            f"--policies /outputs/project/configs/whitecircle_policies_v2.json "
            f"--region {shlex.quote(region)} --dry-run"
        ),
    ]
    if args.apply:
        inner_steps.extend(
            [
                "echo '=== APPLYING LIVE V2 REGISTRATION ==='",
                (
                    f"python3 {wc_tool} "
                    f"--environment-id {shlex.quote(env_id)} "
                    f"--policies /outputs/project/configs/whitecircle_policies_v2.json "
                    f"--region {shlex.quote(region)}"
                ),
            ]
        )

    remote_script = " && ".join(inner_steps)
    job_cmd = [
        "hf",
        "jobs",
        "run",
        "--flavor",
        "cpu-basic",
        "--timeout",
        "5m",
        "--name",
        "wc-policies-v2-sync",
        "-e",
        "HF_HOME=/tmp/hf",
        "--secrets",
        "HF_TOKEN",
        "--secrets",
        "WHITECIRCLE_API_KEY",
        "-v",
        "hf://buckets/Shahin43/halo-runs:/outputs:ro",
        TRAINER_IMAGE,
        "--",
        "bash",
        "-c",
        remote_script,
    ]
    return _run(job_cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
