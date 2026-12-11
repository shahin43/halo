#!/usr/bin/env python3
"""Modal 1x B200/H200 runner for Gemma-4-26B-A4B evaluation on Pi-Warehouse-RCA v2.

Uses Halo 1.3.1's official vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1`)
and a persistent Modal Volume v2 (`halo-runs`) so the ~52 GB Gemma 4 weights cache once.

Examples (run from halo-private repo root with MODAL_IMAGE_BUILDER_VERSION=2025.06):
  # 1. Cheap 5-min smoke test (12 val episodes on 1x B200):
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/modal_gemma4_eval.py \
      --model google/gemma-4-26B-A4B-it --split val --seeds 42 --max-examples 12 --tag gemma4_smoke

  # 2. Full Base / SFT / RL evaluation:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/modal_gemma4_eval.py \
      --model google/gemma-4-26B-A4B-it --split final_a --seeds 42,43,44 --tag gemma4_base_final_a
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("halo-pi-warehouse-gemma4-eval")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1")
    .entrypoint([])
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/tmp",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(str(REPO_ROOT / "pi_warehouse_rca_v2"), remote_path="/root/project/pi_warehouse_rca_v2")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _wait_for_health(url: str = "http://127.0.0.1:8000/health", timeout_s: int = 600, proc: subprocess.Popen | None = None) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    print(f"[modal_gemma4_eval] vLLM ready at {url}", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(3.0)
    raise TimeoutError(f"vLLM did not become healthy within {timeout_s}s at {url}")


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def run_eval(
    model: str = "google/gemma-4-26B-A4B-it",
    split: str = "val",
    dataset_repo: str = "Shahin43/pi-warehouse-rca-data-v2",
    seeds: str = "42",
    max_examples: int = 0,
    concurrency: int = 16,
    temperature: float = 0.6,
    top_p: float = 0.95,
    max_tokens: int = 4096,
    max_tool_calls: int = 24,
    enable_thinking: bool = True,
    tag: str = "gemma4_eval",
    chat_template: str = "",
) -> dict:
    from huggingface_hub import hf_hub_download

    for sub in ("hf", "hf/datasets", "evals"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    filename = split if split.endswith(".jsonl") else f"{split}.jsonl"
    dataset_path = Path(hf_hub_download(repo_id=dataset_repo, filename=filename, repo_type="dataset"))
    out_dir = Path("/mnt/halo/evals") / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    vllm_log = out_dir / "vllm_server.log"
    vllm_cmd = [
        "vllm",
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "32768",
        "--gpu-memory-utilization",
        "0.90",
        "--moe-backend",
        "triton",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--enable-prefix-caching",
    ]
    if chat_template:
        vllm_cmd.extend(["--chat-template", chat_template])

    print(f"[modal_gemma4_eval] Starting vLLM: {' '.join(vllm_cmd)}", flush=True)
    t0 = time.time()
    log_fh = vllm_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    try:
        _wait_for_health("http://127.0.0.1:8000/health", timeout_s=600, proc=proc)
        print(f"[modal_gemma4_eval] vLLM startup took {time.time() - t0:.1f}s", flush=True)

        episodes_path = out_dir / "episodes.jsonl"
        summary_path = out_dir / "summary.json"
        eval_cmd = [
            sys.executable,
            "-m",
            "pi_warehouse_rca_v2.eval_runner",
            "--dataset",
            str(dataset_path),
            "--api-base",
            "http://127.0.0.1:8000/v1",
            "--model",
            model,
            "--seeds",
            seeds,
            "--concurrency",
            str(concurrency),
            "--temperature",
            str(temperature),
            "--top-p",
            str(top_p),
            "--max-tokens",
            str(max_tokens),
            "--max-tool-calls",
            str(max_tool_calls),
            "--enable-thinking",
            "true" if enable_thinking else "false",
            "--output",
            str(episodes_path),
            "--summary-out",
            str(summary_path),
            "--report_to",
            "none",
        ]
        if max_examples > 0:
            eval_cmd.extend(["--max-examples", str(max_examples)])

        env = os.environ.copy()
        env["PYTHONPATH"] = "/root/project" + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        print(f"[modal_gemma4_eval] Running eval: {' '.join(eval_cmd)}", flush=True)
        t_eval = time.time()
        res = subprocess.run(eval_cmd, env=env, check=False)
        elapsed = time.time() - t_eval
        print(f"[modal_gemma4_eval] Eval exited {res.returncode} in {elapsed:.1f}s", flush=True)

        summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
        volume.commit()
        if res.returncode != 0:
            tail = vllm_log.read_text(errors="replace")[-2000:]
            raise RuntimeError(f"eval_runner exited {res.returncode}. vLLM log tail:\n{tail}")
        return {
            "tag": tag,
            "model": model,
            "split": split,
            "seeds": seeds,
            "elapsed_s": round(elapsed, 2),
            "summary": summary,
        }
    except Exception:
        volume.commit()
        if vllm_log.is_file():
            print("[modal_gemma4_eval] vLLM log tail:\n" + vllm_log.read_text(errors="replace")[-3000:], flush=True)
        raise
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_fh.close()


@app.local_entrypoint()
def main(
    model: str = "google/gemma-4-26B-A4B-it",
    split: str = "val",
    dataset_repo: str = "Shahin43/pi-warehouse-rca-data-v2",
    seeds: str = "42",
    max_examples: int = 0,
    concurrency: int = 16,
    temperature: float = 0.6,
    top_p: float = 0.95,
    max_tokens: int = 4096,
    max_tool_calls: int = 24,
    enable_thinking: bool = True,
    tag: str = "gemma4_eval",
    chat_template: str = "",
) -> None:
    res = run_eval.remote(
        model=model,
        split=split,
        dataset_repo=dataset_repo,
        seeds=seeds,
        max_examples=max_examples,
        concurrency=concurrency,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        max_tool_calls=max_tool_calls,
        enable_thinking=enable_thinking,
        tag=tag,
        chat_template=chat_template,
    )
    print(json.dumps(res, indent=2))
