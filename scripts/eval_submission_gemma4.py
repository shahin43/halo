#!/usr/bin/env python3
"""Clean-room, zero-token, dual-backend evaluation entrypoint for Pi-Warehouse-RCA (ft-gemma).

Designed for the WhiteCircle Halo Competition judge rerun (`competition/submission.yaml`):
  - Zero `.env` / API keys required once the model and dataset repos are public on Hugging Face.
  - Zero extra `pip install` required on BOTH official Halo 1.3.1 images:
      * If `vllm` is installed (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1`), launches
        local `vllm serve` with Gemma-4 MoE Triton backend + native `gemma4` tool-call and
        reasoning parsers + prefix caching (`concurrency=16`).
      * Otherwise (`halo:blackwell-1.3.1` / `halo:hopper-1.3.1` with stock `transformers` + `torch`),
        starts a lightweight micro-batched OpenAI-compatible server backed by `AutoModelForCausalLM`
        (`bfloat16`, `attn_implementation="sdpa"`, Gemma-4 native `<|channel>thought` and
        `<|tool_call>call:name{...}<tool_call|>` parsing).
  - Automatically downloads `{split}.jsonl` from `Shahin43/pi-warehouse-rca-data-v3` via
    `huggingface_hub` if no local dataset file is present.
  - Runs the permanently frozen `pi_warehouse_rca_v2.eval_runner` unmodified
    (`code_sha256: 87816166bfea0523`).

Examples:
  # Fine-tuned Gemma-4-26B-A4B on Blind Test B (unseen 8-table schema, 3 seeds):
  python3 scripts/eval_submission_gemma4.py \
      --model Shahin43/gemma4-26b-a4b-pi-warehouse-rl-v3 \
      --split final_b --seeds 42,43,44 --report_to=none

  # Base model comparison under identical settings:
  python3 scripts/eval_submission_gemma4.py \
      --model google/gemma-4-26B-A4B-it \
      --split final_b --seeds 42,43,44 --report_to=none
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import re
import shlex
import shutil
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_REPO = "Shahin43/pi-warehouse-rca-data-v3"

_GEMMA4_THOUGHT_RE = re.compile(r"<\|channel>thought\n?(.*?)<channel\|>", re.DOTALL)
_GEMMA4_CALL_RE = re.compile(r"<\|tool_call>call:([A-Za-z0-9_.-]+)(\{.*?\})<tool_call\|>", re.DOTALL)


def _resolve_dataset(dataset: str | None, split: str, dataset_repo: str) -> Path:
    if dataset:
        p = Path(dataset)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Dataset file not found: {p}")

    filename = f"{split}.jsonl" if not split.endswith(".jsonl") else split
    candidates = [
        REPO_ROOT / "data" / "pi_warehouse_rca_v3" / "release" / filename,
        REPO_ROOT / "data" / "pi_warehouse_rca_v2" / filename,
        Path("/data") / filename,
        Path.cwd() / "data" / "pi_warehouse_rca_v2" / filename,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    from huggingface_hub import hf_hub_download

    print(f"[eval_submission_gemma4] Downloading {filename} from {dataset_repo} ...", flush=True)
    local = hf_hub_download(repo_id=dataset_repo, filename=filename, repo_type="dataset")
    return Path(local)


def _wait_for_health(
    url: str = "http://127.0.0.1:8000/health",
    timeout_s: int = 600,
    proc: subprocess.Popen[Any] | None = None,
) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Local vLLM server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    print(f"[eval_submission_gemma4] Local server ready at {url}", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(3.0)
    raise TimeoutError(f"Local server did not become ready within {timeout_s}s at {url}")


def _parse_gemma4_args(raw_obj: str) -> dict[str, Any]:
    """Parse Gemma 4 tool-call dict syntax (`{key:<|"|>val<|"|>}` or standard JSON)."""
    s = raw_obj.strip()
    try:
        loaded = json.loads(s)
        if isinstance(loaded, dict):
            return loaded
    except json.JSONDecodeError:
        pass
    # Convert Gemma 4 `<|"|>...<|"|>` string delimiters and unquoted keys to JSON
    converted = s.replace('<|"|>', '"')
    converted = re.sub(r'([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)', r'\1"\2"\3', converted)
    try:
        loaded = json.loads(converted)
        if isinstance(loaded, dict):
            return loaded
    except json.JSONDecodeError:
        pass
    return {}


def _parse_gemma4_output(raw_text: str) -> dict[str, Any]:
    """Split Gemma 4 `<|channel>thought...<channel|>` reasoning and `<|tool_call>call:name{...}<tool_call|>` blocks."""
    for tok in ("<turn|>", "<eos>", "<|tool_response>", "<pad>"):
        raw_text = raw_text.replace(tok, "")
    raw_text = raw_text.strip()

    reasoning = ""
    content = raw_text
    m_th = _GEMMA4_THOUGHT_RE.search(content)
    if m_th:
        reasoning = m_th.group(1).strip()
        content = (content[: m_th.start()] + content[m_th.end() :]).strip()
    elif "<|channel>thought" in content:
        reasoning = content.split("<|channel>thought", 1)[-1].strip()
        content = ""

    tool_calls: list[dict[str, Any]] = []
    matches = list(_GEMMA4_CALL_RE.finditer(content))
    if matches:
        for i, m in enumerate(matches):
            fn_name = m.group(1).strip()
            args_dict = _parse_gemma4_args(m.group(2))
            tool_calls.append(
                {
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": json.dumps(args_dict, ensure_ascii=False),
                    },
                }
            )
        content = _GEMMA4_CALL_RE.sub("", content).strip()

    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


def _normalize_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure tool_call.function.arguments is a dict for Gemma 4's chat_template.jinja."""
    out: list[dict[str, Any]] = []
    for m in messages:
        mc = dict(m)
        if mc.get("tool_calls"):
            norm_tcs = []
            for tc in mc["tool_calls"]:
                tcc = dict(tc)
                fn = dict(tcc.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args)
                    except Exception:
                        pass
                tcc["function"] = fn
                norm_tcs.append(tcc)
            mc["tool_calls"] = norm_tcs
        out.append(mc)
    return out


def _start_transformers_server(
    model_id: str,
    port: int = 8000,
    max_model_len: int = 32768,
    max_batch_size: int = 4,
) -> tuple[Any, threading.Thread]:
    """Micro-batched OpenAI-compatible server using stock `transformers` + `torch` (zero extra deps)."""
    import queue
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[eval_submission_gemma4] Loading {model_id} via stock transformers (bfloat16, sdpa) ...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Gemma 4 full-attention layers have global_head_dim=512 -> SDPA is the required backend.
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()
    device = next(model.parameters()).device
    eos_ids = getattr(model.generation_config, "eos_token_id", tokenizer.eos_token_id)
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    elif isinstance(eos_ids, list):
        eos_ids = list(eos_ids)
    else:
        eos_ids = [tokenizer.eos_token_id]
    tool_resp_id = tokenizer.convert_tokens_to_ids("<|tool_response>")
    if isinstance(tool_resp_id, int) and tool_resp_id >= 0 and tool_resp_id not in eos_ids:
        eos_ids.append(tool_resp_id)
    print(f"[eval_submission_gemma4] Model loaded on {device} (eos_ids={eos_ids}) in {time.time() - t0:.1f}s", flush=True)

    req_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
    stop_event = threading.Event()

    def _batch_worker() -> None:
        while not stop_event.is_set():
            try:
                first = req_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if first is None:
                break
            batch = [first]
            deadline = time.monotonic() + 0.04
            while len(batch) < max_batch_size:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                try:
                    nxt = req_queue.get(timeout=rem)
                    if nxt is None:
                        stop_event.set()
                        break
                    batch.append(nxt)
                except queue.Empty:
                    break

            try:
                prompts = [item["prompt_text"] for item in batch]
                enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
                padded_in_len = int(enc["input_ids"].shape[-1])
                avail_new = max(1, min(max(item["max_new"] for item in batch), max_model_len - padded_in_len))
                temp = batch[0]["temp"]
                top_p = batch[0]["top_p"]
                seed = batch[0]["seed"]
                if seed is not None:
                    torch.manual_seed(int(seed) + padded_in_len)

                enc_dev = {k: v.to(device) for k, v in enc.items()}
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": avail_new,
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": eos_ids,
                    "use_cache": True,
                }
                if temp > 0:
                    gen_kwargs.update({"do_sample": True, "temperature": temp, "top_p": top_p})
                else:
                    gen_kwargs["do_sample"] = False

                with torch.inference_mode():
                    out_ids = model.generate(**enc_dev, **gen_kwargs)

                for idx, item in enumerate(batch):
                    new_ids = out_ids[idx][padded_in_len:]
                    pad_id = tokenizer.pad_token_id
                    if pad_id is not None:
                        nz = (new_ids != pad_id).nonzero(as_tuple=False)
                        if len(nz) > 0:
                            new_ids = new_ids[: int(nz[-1].item()) + 1]
                    comp_len = int(new_ids.shape[-1])
                    raw_text = tokenizer.decode(new_ids, skip_special_tokens=False)
                    msg = _parse_gemma4_output(raw_text)
                    finish_reason = "tool_calls" if msg.get("tool_calls") else ("length" if comp_len >= avail_new else "stop")
                    item["result"] = {
                        "id": "chatcmpl-local",
                        "object": "chat.completion",
                        "model": model_id,
                        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                        "usage": {
                            "prompt_tokens": item["prompt_len"],
                            "completion_tokens": comp_len,
                            "total_tokens": item["prompt_len"] + comp_len,
                        },
                    }
                    item["event"].set()
            except Exception as exc:
                for item in batch:
                    item["error"] = exc
                    item["event"].set()

    worker = threading.Thread(target=_batch_worker, daemon=True)
    worker.start()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self.path.endswith("/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = _normalize_messages_for_template(payload.get("messages") or [])
            tools = payload.get("tools")
            ctk = payload.get("chat_template_kwargs") or {}
            enable_thinking = bool(ctk.get("enable_thinking", True))
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            if len(prompt_ids) >= max_model_len - 16:
                self._send_json(400, {"error": f"maximum context length {max_model_len} exceeded ({len(prompt_ids)})"})
                return

            item: dict[str, Any] = {
                "prompt_text": prompt_text,
                "prompt_len": len(prompt_ids),
                "max_new": int(payload.get("max_tokens") or 4096),
                "temp": float(payload.get("temperature", 0.6)),
                "top_p": float(payload.get("top_p", 0.95)),
                "seed": payload.get("seed"),
                "event": threading.Event(),
                "result": None,
                "error": None,
            }
            req_queue.put(item)
            item["event"].wait()
            if item["error"] is not None:
                self._send_json(500, {"error": str(item["error"])})
                return
            self._send_json(200, item["result"])

    class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = _ThreadedServer(("127.0.0.1", port), _Handler)

    def _stop() -> None:
        stop_event.set()
        req_queue.put(None)

    srv._stop_batch_worker = _stop  # type: ignore[attr-defined]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, t


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean-room zero-token Gemma-4 evaluator for Pi-Warehouse-RCA.")
    parser.add_argument("--model", required=True, help="HF Hub model ID or local path.")
    parser.add_argument("--split", default="final_b", help="Split name: val, dev_transfer, final_a, or final_b.")
    parser.add_argument("--dataset", default=None, help="Optional explicit local JSONL dataset path.")
    parser.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--enable-thinking", default="true")
    parser.add_argument("--max-tool-calls", type=int, default=24)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
    parser.add_argument("--output-dir", default="/tmp/pi_warehouse_gemma4_eval")
    parser.add_argument("--report_to", default="none")
    args = parser.parse_args()

    sys.path.insert(0, str(REPO_ROOT))
    from pi_warehouse_rca_v2 import grader_fingerprint

    fp = grader_fingerprint()
    print(f"[eval_submission_gemma4] Locked grader_fingerprint: {fp}", flush=True)

    dataset_path = _resolve_dataset(args.dataset, args.split, args.dataset_repo)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model).strip("_")
    out_jsonl = out_dir / f"{safe_model}_{args.split}.jsonl"
    out_sum = out_dir / f"{safe_model}_{args.split}_summary.json"

    has_vllm = shutil.which("vllm") is not None
    backend = ("vllm" if has_vllm else "transformers") if args.backend == "auto" else args.backend
    concurrency = args.concurrency if args.concurrency is not None else (16 if backend == "vllm" else 4)
    print(
        f"[eval_submission_gemma4] backend={backend} | model={args.model} | dataset={dataset_path} | "
        f"seeds={args.seeds} | concurrency={concurrency}",
        flush=True,
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")

    vllm_proc: subprocess.Popen[Any] | None = None
    vllm_log: Any = None
    tf_srv: Any = None

    try:
        if backend == "vllm":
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
                "--max-model-len",
                str(args.max_model_len),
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
            print(f"[eval_submission_gemma4] Starting vLLM: {' '.join(shlex.quote(c) for c in vllm_cmd)}", flush=True)
            vllm_log = open(out_dir / "vllm_server.log", "w", encoding="utf-8")
            vllm_proc = subprocess.Popen(vllm_cmd, env=env, stdout=vllm_log, stderr=subprocess.STDOUT)
            _wait_for_health(proc=vllm_proc)
        else:
            tf_srv, _ = _start_transformers_server(args.model, port=8000, max_model_len=args.max_model_len)
            _wait_for_health(timeout_s=30)

        eval_cmd = [
            sys.executable,
            "-m",
            "pi_warehouse_rca_v2.eval_runner",
            "--api-base",
            "http://127.0.0.1:8000/v1",
            "--model",
            args.model,
            "--dataset",
            str(dataset_path),
            "--seeds",
            args.seeds,
            "--enable-thinking",
            args.enable_thinking,
            "--temperature",
            str(args.temperature),
            "--top-p",
            str(args.top_p),
            "--max-tool-calls",
            str(args.max_tool_calls),
            "--max-tokens",
            str(args.max_tokens),
            "--concurrency",
            str(concurrency),
            "--no-resume",
            f"--report_to={args.report_to}",
            "--output",
            str(out_jsonl),
            "--summary-out",
            str(out_sum),
        ]
        if args.max_examples > 0:
            eval_cmd.extend(["--max-examples", str(args.max_examples)])

        print(f"[eval_submission_gemma4] Running: {' '.join(shlex.quote(c) for c in eval_cmd)}", flush=True)
        res = subprocess.run(eval_cmd, env=env, check=False)
        if out_sum.is_file():
            print(f"\n=== SUMMARY ({out_sum}) ===", flush=True)
            print(out_sum.read_text(encoding="utf-8"), flush=True)
        return res.returncode
    finally:
        if vllm_proc is not None:
            vllm_proc.terminate()
            try:
                vllm_proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                vllm_proc.kill()
        if vllm_log is not None:
            vllm_log.close()
        if tf_srv is not None:
            stop_fn = getattr(tf_srv, "_stop_batch_worker", None)
            if callable(stop_fn):
                stop_fn()
            tf_srv.shutdown()
            tf_srv.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
