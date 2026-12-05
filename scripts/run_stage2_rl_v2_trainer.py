#!/usr/bin/env python3
"""Stage 2A (v2) Online Environmental GRPO Trainer entrypoint for HF Jobs `--network-group`.

Runs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`:
1. Resolves the peer vLLM rollout server URL from `HF_NETWORK_GROUP_PREFIX`, `--vllm-alias`, `--vllm-port`.
2. Ensures the `whitecircle` SDK is available for live WhiteCircle policy scoring.
3. Waits up to `--health-timeout` seconds for `<vllm_url>/health` to return HTTP 200.
4. Symlinks `/workspace/data/pi_warehouse_rca_v2 -> <data-dir>`.
5. Writes a runtime YAML config (`/tmp/rl_v2_runtime.yaml`) with resolved `vllm_url`, fast local NVMe
   `output_dir` (`/tmp/<output-subdir>`), `max_steps`, `save_steps`, `push_to_hub`, and optional `hub_model_id`.
6. Launches `torchrun --nproc_per_node=1 /outputs/project/scripts/train_pi_warehouse_rl_v2.py /tmp/rl_v2_runtime.yaml`
   with `PYTHONPATH=/outputs/project:/workspace` so both the trainer and Ray worker actors can import
   `pi_warehouse_rca_v2`.
7. Copies `trainer_state.json` (and runtime YAML) to `/outputs/<output-subdir>/`.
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
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

_CKPT_STEP_RE = re.compile(r"^checkpoint-(\d+)$")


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
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def _ensure_whitecircle_sdk() -> None:
    needs_upgrade = False
    try:
        import whitecircle

        ver = str(getattr(whitecircle, "__version__", "0.0.0"))
        parts = tuple(int(p) for p in ver.split(".")[:2] if p.isdigit())
        if parts < (0, 2):
            print(f"[stage2_rl_v2] whitecircle SDK {ver} < 0.2.0; upgrading for rate-limit header pacing...", flush=True)
            needs_upgrade = True
        else:
            print(f"[stage2_rl_v2] whitecircle SDK {ver} already installed.", flush=True)
    except ImportError:
        print("[stage2_rl_v2] Installing whitecircle SDK (>=0.2.0)...", flush=True)
        needs_upgrade = True

    if needs_upgrade:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--upgrade", "whitecircle>=0.2.0"],
            check=True,
        )


def _wait_for_vllm_health(vllm_url: str, timeout_s: int) -> None:
    health_url = f"{vllm_url.rstrip('/')}/health"
    print(f"[stage2_rl_v2] Waiting up to {timeout_s}s for vLLM health at {health_url} ...", flush=True)
    deadline = time.monotonic() + timeout_s
    start = time.monotonic()
    last_log = 0.0
    last_err = "no response yet"

    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(health_url, method="GET")
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                if resp.status == 200:
                    elapsed = time.monotonic() - start
                    print(f"[stage2_rl_v2] vLLM healthy (HTTP 200) after {elapsed:.1f}s: {health_url}", flush=True)
                    return
                last_err = f"HTTP {resp.status}"
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"

        elapsed = time.monotonic() - start
        if elapsed - last_log >= 15.0:
            print(
                f"[stage2_rl_v2] Still waiting for vLLM ({elapsed:.0f}s / {timeout_s}s): {last_err}",
                flush=True,
            )
            last_log = elapsed
        time.sleep(3.0)

    raise TimeoutError(
        f"vLLM server at {health_url} did not return HTTP 200 within {timeout_s}s (last error: {last_err})"
    )


def _copy_trainer_state(local_out: Path, persistent_out: Path) -> None:
    latest_ckpt = _find_latest_checkpoint(local_out)
    candidates = [
        local_out / "trainer_state.json",
        (latest_ckpt / "trainer_state.json") if latest_ckpt is not None else None,
    ]
    for cand in candidates:
        if cand is not None and cand.is_file():
            dst = persistent_out / "trainer_state.json"
            shutil.copy2(cand, dst)
            try:
                state = json.loads(cand.read_text(encoding="utf-8"))
                history = state.get("log_history", [])
                print(
                    f"[stage2_rl_v2] Copied trainer_state.json ({len(history)} log entries, "
                    f"global_step={state.get('global_step')}) -> {dst}",
                    flush=True,
                )
            except Exception:
                print(f"[stage2_rl_v2] Copied trainer_state.json -> {dst}", flush=True)
            break
    else:
        print(f"[stage2_rl_v2] Note: no trainer_state.json found under {local_out}", flush=True)

    # Mirror lightweight LoRA adapter files for every saved checkpoint-* into persistent bucket storage
    if local_out.is_dir():
        ckpt_dirs = sorted(
            (p for p in local_out.iterdir() if p.is_dir() and _CKPT_STEP_RE.match(p.name)),
            key=lambda p: int(_CKPT_STEP_RE.match(p.name).group(1)),  # type: ignore[union-attr]
        )
        for ckpt in ckpt_dirs:
            dst_ckpt = persistent_out / "checkpoints" / ckpt.name
            dst_ckpt.mkdir(parents=True, exist_ok=True)
            copied = 0
            for fname in (
                "adapter_config.json",
                "adapter_model.safetensors",
                "trainer_state.json",
                "tokenizer_config.json",
                "chat_template.jinja",
            ):
                src_f = ckpt / fname
                if src_f.is_file():
                    shutil.copy2(src_f, dst_ckpt / fname)
                    copied += 1
            if copied:
                print(f"[stage2_rl_v2] Mirrored {copied} adapter/state files -> {dst_ckpt}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 2A v2 Halo 1.3.0 Online GRPO trainer.")
    parser.add_argument("--config", default="/outputs/project/configs/rl_qwen3_4b_lora_v2.yaml")
    parser.add_argument("--project-dir", default="/outputs/project")
    parser.add_argument("--data-dir", default="/data")
    parser.add_argument("--output-root", default="/outputs")
    parser.add_argument("--vllm-alias", default="vllm")
    parser.add_argument("--vllm-port", type=int, default=8000)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=10)
    parser.add_argument("--output-subdir", default="rl_v2_pilot")
    parser.add_argument("--push-to-hub", default="false")
    parser.add_argument("--hub-model-id", default=None)
    parser.add_argument("--health-timeout", type=int, default=480)
    args = parser.parse_args()

    project_dir = Path(args.project_dir)
    data_dir = Path(args.data_dir)
    output_root = Path(args.output_root)
    persistent_out = output_root / args.output_subdir
    local_out = Path("/tmp") / args.output_subdir

    (output_root / "hf").mkdir(parents=True, exist_ok=True)
    persistent_out.mkdir(parents=True, exist_ok=True)
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    if local_out.exists():
        shutil.rmtree(local_out)
    local_out.mkdir(parents=True, exist_ok=True)

    prefix = os.environ.get("HF_NETWORK_GROUP_PREFIX", "")
    vllm_url = f"http://{prefix}{args.vllm_alias}:{args.vllm_port}"
    print(
        f"[stage2_rl_v2] HF_NETWORK_GROUP_PREFIX={prefix!r} | resolved vllm_url={vllm_url}",
        flush=True,
    )
    print(
        f"[stage2_rl_v2] WHITECIRCLE_API_KEY present={bool(os.environ.get('WHITECIRCLE_API_KEY'))} | "
        f"HF_TOKEN present={bool(os.environ.get('HF_TOKEN'))}",
        flush=True,
    )

    _ensure_whitecircle_sdk()

    # Sync unmodified competition base_commit (2edfc96f, incl. PR #311 WhiteCircle _EventPacer)
    # into /workspace/halo so both torchrun (cwd=/workspace) and Ray worker actors load it.
    project_halo = project_dir / "halo"
    if project_halo.is_dir():
        shutil.copytree(project_halo, Path("/workspace/halo"), dirs_exist_ok=True)
        print(f"[stage2_rl_v2] Synced {project_halo} -> /workspace/halo (base_commit 2edfc96f)", flush=True)

    # Hard assertion: verify PR #311 WhiteCircle _EventPacer + whitecircle >= 0.2.0 are active.
    verify_code = (
        "import whitecircle, halo.rewards.scorers.whitecircle as wc; "
        "assert hasattr(wc, '_EventPacer'), f'Missing _EventPacer in {wc.__file__}'; "
        "print(f'[stage2_rl_v2] Verified PR #311 WhiteCircle scorer: {wc.__file__} | whitecircle={whitecircle.__version__}', flush=True)"
    )
    subprocess.run([sys.executable, "-c", verify_code], cwd="/workspace", check=True)

    _wait_for_vllm_health(vllm_url, timeout_s=args.health_timeout)

    ws_data = Path("/workspace/data")
    ws_data.mkdir(parents=True, exist_ok=True)
    link_path = ws_data / "pi_warehouse_rca_v2"
    if link_path.is_symlink() or link_path.exists():
        if link_path.is_symlink():
            link_path.unlink()
        else:
            shutil.rmtree(link_path)
    link_path.symlink_to(data_dir)
    print(f"[stage2_rl_v2] Symlinked {link_path} -> {data_dir}", flush=True)

    config_path = Path(args.config)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}, got {type(cfg)}")

    server_cfgs = cfg.get("rollout_server_configs")
    if not isinstance(server_cfgs, list) or not server_cfgs:
        cfg["rollout_server_configs"] = [{"url": vllm_url, "group_port": 51216}]
    else:
        server_cfgs[0]["url"] = vllm_url

    push_to_hub = args.push_to_hub.strip().lower() == "true"
    cfg["max_steps"] = int(args.max_steps)
    cfg["save_steps"] = int(args.save_steps)
    cfg["output_dir"] = str(local_out)
    cfg["push_to_hub"] = push_to_hub
    if args.hub_model_id:
        cfg["hub_model_id"] = args.hub_model_id

    # Persist every graded RL episode to bucket JSONL for full post-run inspection.
    env_kwargs = dict(cfg.get("environment_kwargs") or {})
    env_kwargs["episode_log_path"] = str(persistent_out / "rl_episodes.jsonl")
    cfg["environment_kwargs"] = env_kwargs

    # Stamp deterministic grader code SHA-256 into persistent bucket metadata.
    sys.path.insert(0, str(project_dir))
    from pi_warehouse_rca_v2 import grader_fingerprint

    fp = grader_fingerprint()
    (persistent_out / "grader_fingerprint.json").write_text(
        json.dumps(fp, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[stage2_rl_v2] Locked grader_fingerprint={fp['code_sha256']} "
        f"(git={fp['git_commit']}, files={fp['files_hashed']}) | "
        f"episode_log_path={env_kwargs['episode_log_path']}",
        flush=True,
    )

    runtime_cfg_path = Path("/tmp/rl_v2_runtime.yaml")
    runtime_yaml = yaml.safe_dump(cfg, sort_keys=False)
    runtime_cfg_path.write_text(runtime_yaml, encoding="utf-8")
    shutil.copy2(runtime_cfg_path, persistent_out / "rl_v2_runtime.yaml")
    print(
        f"[stage2_rl_v2] Wrote runtime config -> {runtime_cfg_path} "
        f"(max_steps={cfg['max_steps']}, save_steps={cfg['save_steps']}, "
        f"output_dir={cfg['output_dir']}, push_to_hub={cfg['push_to_hub']})",
        flush=True,
    )

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{project_dir}:/workspace" + (f":{existing_pp}" if existing_pp else "")
    env["HF_HOME"] = str(output_root / "hf")
    env["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"
    env["TMPDIR"] = "/tmp"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    train_script = project_dir / "scripts" / "train_pi_warehouse_rl_v2.py"
    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        str(train_script),
        str(runtime_cfg_path),
    ]
    print(f"[stage2_rl_v2] $ {' '.join(shlex.quote(c) for c in cmd)}", flush=True)

    rc = 1
    try:
        proc = subprocess.run(cmd, cwd="/workspace", env=env, check=False)
        rc = proc.returncode
    finally:
        _copy_trainer_state(local_out, persistent_out)

    if rc != 0:
        print(f"[stage2_rl_v2] FAILED with exit code {rc}", flush=True)
        return rc

    print("[stage2_rl_v2] COMPLETED SUCCESSFULLY.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
