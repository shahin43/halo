#!/usr/bin/env python3
"""Fast single-container vLLM evaluation runner for Pi-Warehouse-RCA v2 on Halo vLLM image.

Serves the model with Qwen3 Hermes tool calling + Qwen3 reasoning parser + 32,768 context +
prefix caching, runs `pi_warehouse_rca_v2.eval_runner` concurrently, and shuts down cleanly.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def _wait_for_vllm(url: str = "http://127.0.0.1:8000/health", timeout_s: int = 420) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    print(f"[vllm_eval_v2] vLLM ready at {url}", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(2.0)
    raise TimeoutError(f"vLLM did not become ready within {timeout_s}s at {url}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run concurrent Pi-Warehouse-RCA v2 eval via local vLLM.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-out", required=True)
    parser.add_argument("--project-dir", default="/outputs/project")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--enable-thinking", default="true")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tool-calls", type=int, default=24)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{args.project_dir}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["HF_HOME"] = "/tmp/hf"
    env["TMPDIR"] = "/tmp"
    Path("/tmp/hf").mkdir(parents=True, exist_ok=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_out).parent.mkdir(parents=True, exist_ok=True)

    vllm_cmd = [
        "vllm",
        "serve",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--dtype",
        "bfloat16",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--reasoning-parser",
        "qwen3",
        "--enable-prefix-caching",
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        "0.90",
    ]
    print(f"[vllm_eval_v2] Starting vLLM: {' '.join(shlex.quote(c) for c in vllm_cmd)}", flush=True)
    vllm_log = open("/tmp/vllm_server_v2.log", "w", encoding="utf-8")
    vllm_proc = subprocess.Popen(vllm_cmd, env=env, stdout=vllm_log, stderr=subprocess.STDOUT)

    try:
        try:
            _wait_for_vllm()
        except Exception:
            vllm_log.flush()
            tail = Path("/tmp/vllm_server_v2.log").read_text(encoding="utf-8", errors="replace")[-3000:]
            print(f"[vllm_eval_v2] vLLM startup failed:\n{tail}", flush=True)
            raise

        eval_cmd = [
            sys.executable,
            "-m",
            "pi_warehouse_rca_v2.eval_runner",
            "--api-base",
            "http://127.0.0.1:8000/v1",
            "--model",
            args.model,
            "--dataset",
            args.dataset,
            "--seeds",
            args.seeds,
            "--enable-thinking",
            args.enable_thinking,
            "--temperature",
            str(args.temperature),
            "--max-tool-calls",
            str(args.max_tool_calls),
            "--max-tokens",
            str(args.max_tokens),
            "--concurrency",
            str(args.concurrency),
            "--report_to=none",
            "--output",
            args.output,
            "--summary-out",
            args.summary_out,
        ]
        if args.max_examples > 0:
            eval_cmd.extend(["--max-examples", str(args.max_examples)])
        if args.no_resume:
            eval_cmd.append("--no-resume")

        print(f"[vllm_eval_v2] Running: {' '.join(shlex.quote(c) for c in eval_cmd)}", flush=True)
        res = subprocess.run(eval_cmd, env=env, check=False)
        return res.returncode
    finally:
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            vllm_proc.kill()
        vllm_log.close()


if __name__ == "__main__":
    raise SystemExit(main())
