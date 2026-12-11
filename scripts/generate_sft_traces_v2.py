#!/usr/bin/env python3
"""Resumable Multi-Turn Reasoning Teacher Trajectory Generator for Pi-Warehouse-RCA v2.

Implements DATA_V2_BRIEF.md Section 7:
  - Unified 24 tool-call limit (`--max-tool-calls 24`).
  - Captures per-turn `reasoning_content` from native reasoning teachers (GLM-5.4, Qwen3-Thinking, etc.).
  - Appends teacher-only conciseness & file-script guidance to the teacher's system prompt during
    generation, while saving the clean student system prompt in exported `messages` for byte-exact
    SFT / RL / vLLM parity!
  - One-shot malformed tool-call retry via `<tool_response>...</tool_response>`.
  - Supports `--shootout` (5 tasks on 2 hardest bug classes per domain) and `--assisted-from`
    (reruns failed tasks in cells below 60% once with grader error feedback, marked `assisted: true`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_dotenv_from_root(repo_root: Path = REPO_ROOT) -> None:
    env_path = repo_root / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if key not in os.environ and val != "":
            os.environ[key] = val


from pi_warehouse_rca_v2.halo_env import StandaloneWarehouseEpisodeV2  # noqa: E402
from pi_warehouse_rca_v2.prompt import PI_TOOLS_SCHEMA  # noqa: E402

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "baseten": {
        "api_key_env": "BASETEN_API_KEY",
        "base_url_env": "BASETEN_BASE_URL",
        "default_base_url": "https://inference.baseten.co/v1",
        "default_model": "zai-org/GLM-5.4",
    },
    "nebius": {
        "api_key_env": "NEBIUS_API_KEY",
        "base_url_env": "NEBIUS_BASE_URL",
        "default_base_url": "https://api.tokenfactory.nebius.com/v1",
        "default_model": "Qwen/Qwen3-235B-A22B-Thinking-2507",
    },
    "openrouter": {
        "api_key_env": "OPENROUTER_API_KEY",
        "base_url_env": "OPENROUTER_BASE_URL",
        "default_base_url": "https://openrouter.ai/api/v1",
        "default_model": "qwen/qwen3-235b-a22b-thinking-2507",
    },
    "openai": {
        "api_key_env": "OPENAI_API_KEY",
        "base_url_env": "OPENAI_BASE_URL",
        "default_base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o",
    },
}

TEACHER_SYSTEM_ADDENDUM = (
    "\n\nTeacher trajectory guidelines (concise reasoning & clean commands):\n"
    "- Keep your reasoning concise (2 to 4 sentences, strictly under 120 words per turn): "
    "state what the last tool output showed and what your next step checks.\n"
    "- Write SQL or Python inspection scripts to a `.sql` or `.py` file with `write` and run "
    "the file via `bash` (e.g., `python3 inspect.py`), instead of long `python3 -c` one-liners "
    "with nested quotes."
)

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_MALFORMED_RETRY_MSG = (
    "<tool_response>\n"
    "ERROR: Your previous reply contained a malformed tool call that could not be parsed as valid JSON. "
    "Retry with a valid tool call (write SQL/Python to a `.sql`/`.py` file with `write` instead of complex quoting), "
    "or provide your final summary.\n"
    "</tool_response>"
)


def _extract_reasoning(msg: dict[str, Any]) -> tuple[str, str]:
    content = str(msg.get("content") or "")
    reasoning = msg.get("reasoning_content")
    if reasoning is None:
        reasoning = msg.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip(), content
    if "</think>" in content:
        parts = content.split("</think>", 1)
        think_part = parts[0].split("<think>")[-1].strip()
        rest = parts[1].lstrip("\n")
        return think_part, rest
    return "", content


def _parse_tool_calls(msg: dict[str, Any], content: str) -> tuple[list[dict[str, Any]], bool]:
    raw_calls = msg.get("tool_calls") or []
    parsed: list[dict[str, Any]] = []
    had_malformed = False

    if raw_calls:
        for i, tc in enumerate(raw_calls):
            fn = tc.get("function") or {}
            name = fn.get("name")
            args_raw = fn.get("arguments", "{}")
            if not name:
                had_malformed = True
                continue
            if isinstance(args_raw, dict):
                args_dict = args_raw
                args_str = json.dumps(args_raw, ensure_ascii=False)
            else:
                try:
                    loaded = json.loads(str(args_raw))
                    if not isinstance(loaded, dict):
                        had_malformed = True
                        continue
                    args_dict = loaded
                    args_str = json.dumps(loaded, ensure_ascii=False)
                except json.JSONDecodeError:
                    had_malformed = True
                    continue
            parsed.append(
                {
                    "id": str(tc.get("id") or f"call_{i}"),
                    "name": str(name),
                    "arguments": args_dict,
                    "arguments_str": args_str,
                }
            )
        return parsed, had_malformed

    if "<tool_call>" in content:
        matches = _TOOL_CALL_TAG_RE.findall(content)
        if not matches:
            return [], True
        for i, raw_json in enumerate(matches):
            try:
                obj = json.loads(raw_json)
                if not isinstance(obj, dict) or not obj.get("name") or not isinstance(obj.get("arguments", {}), dict):
                    had_malformed = True
                    continue
                args_dict = obj.get("arguments", {})
                parsed.append(
                    {
                        "id": f"call_tag_{i}",
                        "name": str(obj["name"]),
                        "arguments": args_dict,
                        "arguments_str": json.dumps(args_dict, ensure_ascii=False),
                    }
                )
            except json.JSONDecodeError:
                had_malformed = True
        return parsed, had_malformed

    if '"name"' in content and '"arguments"' in content and "{" in content:
        return [], True
    return [], False


def _chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    timeout: int = 120,
    max_retries: int = 6,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": PI_TOOLS_SCHEMA,
        "tool_choice": "auto",
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    last_exc: Exception | None = None
    for retry in range(max_retries):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:400]
            last_exc = RuntimeError(f"HTTP {exc.code}: {body}")
            if exc.code in (400, 401, 403, 404):
                raise last_exc from exc
            delay = min(60.0, 2.5 * (2**retry)) + random.uniform(0.0, 2.0)
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_exc = exc
            delay = min(60.0, 2.5 * (2**retry)) + random.uniform(0.0, 2.0)
            time.sleep(delay)
    raise RuntimeError(f"Teacher API failed after {max_retries} retries: {last_exc}")


def _build_error_feedback(grade: dict[str, Any]) -> str:
    notes: list[str] = []
    if not grade.get("integrity_ok"):
        notes.append(f"Integrity errors: {grade.get('integrity_errors')}")
    if float(grade.get("diagnosis_score", 0.0)) < 1.0:
        notes.append("Diagnosis fields (root_cause_type, affected_entity_id, or key_metric_value) did not match.")
    if grade.get("query_errors"):
        notes.append(f"Query errors: {grade['query_errors']}")
    if grade.get("evidence_sql_error"):
        notes.append(f"Evidence SQL error: {grade['evidence_sql_error']}")
    if not grade.get("skill_discipline_correct"):
        notes.append(
            f"Skill discipline mismatch: missing_required={grade.get('missing_skills')}, "
            f"irrelevant_loaded={grade.get('irrelevant_skills_loaded')}, "
            f"fake_claim={grade.get('fake_skill_claim')}."
        )
    if not notes:
        notes.append("Previous attempt did not pass verification; double-check all requirements.")
    return (
        "\n\n[Grader feedback from a prior failed attempt on this task — fix these issues]:\n- "
        + "\n- ".join(notes)
    )


def run_teacher_episode(
    *,
    row: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    max_tool_calls: int,
    assisted_feedback: str | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    with StandaloneWarehouseEpisodeV2(
        seed=int(row["seed"]),
        domain_id=str(row["domain_id"]),
        bug_class=str(row["bug_class"]),
        clarity_level=row.get("clarity_level"),
        greenfield=row.get("greenfield"),
        grounding_context=row.get("grounding_context"),
        use_bubblewrap=False,
    ) as ep:
        clean_initial = list(ep.initial_messages)
        # Teacher sees addendum in system prompt ONLY (never saved into student training messages!)
        teacher_messages: list[dict[str, Any]] = [
            {"role": "system", "content": clean_initial[0]["content"] + TEACHER_SYSTEM_ADDENDUM},
            {
                "role": "user",
                "content": clean_initial[1]["content"] + (assisted_feedback or ""),
            },
        ]
        # Student messages keep exact clean system prompt (and exact user prompt if unassisted)
        saved_messages: list[dict[str, Any]] = [
            dict(clean_initial[0]),
            dict(clean_initial[1]),
        ]

        prompt_tokens = 0
        completion_tokens = 0
        malformed_retries = 0
        retried_last_turn = False
        max_reasoning_words = 0

        for _ in range(max_tool_calls + 4):
            resp = _chat_completion(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=teacher_messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            usage = resp.get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens") or 0)
            completion_tokens += int(usage.get("completion_tokens") or 0)

            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            reasoning, content = _extract_reasoning(msg)
            if reasoning:
                max_reasoning_words = max(max_reasoning_words, len(reasoning.split()))
            tool_calls, had_malformed = _parse_tool_calls(msg, content)

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning:
                assistant_msg["reasoning_content"] = reasoning
            if tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": tc["arguments_str"]},
                    }
                    for tc in tool_calls
                ]
            teacher_messages.append(assistant_msg)
            saved_messages.append(dict(assistant_msg))

            if not tool_calls:
                if had_malformed and not retried_last_turn and ep.tools.stats.total_calls < max_tool_calls:
                    retried_last_turn = True
                    malformed_retries += 1
                    retry_msg = {"role": "user", "content": _MALFORMED_RETRY_MSG}
                    teacher_messages.append(retry_msg)
                    saved_messages.append(dict(retry_msg))
                    continue
                break

            retried_last_turn = False
            remaining = max_tool_calls - ep.tools.stats.total_calls
            if remaining <= 0:
                break
            for tc in tool_calls[:remaining]:
                res = ep.step_tool(tc["name"], tc["arguments"])
                tool_msg = {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tc["name"],
                    "content": res.format_observation(),
                }
                teacher_messages.append(tool_msg)
                saved_messages.append(dict(tool_msg))
            if ep.tools.stats.total_calls >= max_tool_calls:
                break

        grade = ep.grade()
        elapsed = round(time.monotonic() - t0, 3)
        rec = ep.export_trajectory(
            messages=saved_messages,
            grade_result=grade,
            extra={
                "teacher_model": model,
                "assisted": bool(assisted_feedback),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "malformed_retries": malformed_retries,
                "max_reasoning_words": max_reasoning_words,
                "elapsed_sec": elapsed,
            },
        )
        rec["tools"] = PI_TOOLS_SCHEMA
        return rec


def _select_shootout_rows(
    rows: list[dict[str, Any]],
    bug_classes: list[str],
    per_cell: int,
) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str], int] = defaultdict(int)
    selected: list[dict[str, Any]] = []
    wanted = set(bug_classes)
    for row in rows:
        b = str(row["bug_class"])
        d = str(row["domain_id"])
        if b not in wanted:
            continue
        if counts[(d, b)] < per_cell:
            counts[(d, b)] += 1
            selected.append(row)
    return selected


def main() -> int:
    load_dotenv_from_root()
    parser = argparse.ArgumentParser(description="Generate v2 reasoning teacher traces.")
    parser.add_argument("--input", type=Path, required=True, help="Seed JSONL (e.g., sft_seeds.jsonl or val.jsonl)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provider", choices=list(PROVIDER_DEFAULTS.keys()), default="baseten")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-tool-calls", type=int, default=24)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--shootout", action="store_true", help="Select 5 tasks on the 2 hardest bug classes per domain")
    parser.add_argument(
        "--shootout-bugs",
        nargs="+",
        default=["domain_formula", "join_fanout"],
        help="Hardest bug classes for shootout mode",
    )
    parser.add_argument("--shootout-per-cell", type=int, default=5)
    parser.add_argument(
        "--assisted-from",
        type=Path,
        default=None,
        help="Optional prior JSONL to rerun failed tasks in cells below 60%% verified with grader error feedback",
    )
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    pdef = PROVIDER_DEFAULTS[args.provider]
    api_key = args.api_key or os.environ.get(pdef["api_key_env"], "")
    base_url = args.base_url or os.environ.get(pdef["base_url_env"]) or pdef["default_base_url"]
    model = args.model or pdef["default_model"]
    if not api_key:
        raise RuntimeError(f"Missing API key: set {pdef['api_key_env']} in .env or pass --api-key.")

    all_rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    feedback_by_id: dict[str, str] = {}
    if args.assisted_from is not None:
        prior_records = [
            json.loads(line)
            for line in args.assisted_from.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        by_cell: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for rec in prior_records:
            cell = (rec["scenario"]["domain_id"], rec["scenario"]["bug_class"])
            by_cell[cell].append(rec)
        weak_cells = {
            cell
            for cell, recs in by_cell.items()
            if (sum(1 for r in recs if r["grade"]["verified_success"]) / max(1, len(recs))) < 0.60
        }
        row_by_id = {r["scenario_id"]: r for r in all_rows}
        target_rows: list[dict[str, Any]] = []
        for rec in prior_records:
            cell = (rec["scenario"]["domain_id"], rec["scenario"]["bug_class"])
            sid = rec["scenario"]["scenario_id"]
            if cell in weak_cells and not rec["grade"]["verified_success"] and sid in row_by_id:
                target_rows.append(row_by_id[sid])
                feedback_by_id[sid] = _build_error_feedback(rec["grade"])
        rows = target_rows
        print(f"[assisted] weak_cells={sorted(weak_cells)} -> rerunning {len(rows)} failed tasks", flush=True)
    else:
        rows = all_rows
        if args.shootout:
            rows = _select_shootout_rows(rows, args.shootout_bugs, args.shootout_per_cell)
        if args.max_examples is not None:
            rows = rows[: args.max_examples]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    seen_ids: set[str] = set()
    records: list[dict[str, Any]] = []
    if not args.no_resume and args.output.is_file():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            seen_ids.add(rec["scenario"]["scenario_id"])
            records.append(rec)
    elif args.no_resume and args.output.is_file():
        args.output.unlink()

    pending = [r for r in rows if r["scenario_id"] not in seen_ids]
    print(
        f"[teacher_v2] provider={args.provider} model={model} | total={len(rows)} remaining={len(pending)} "
        f"| concurrency={args.concurrency} | max_tool_calls={args.max_tool_calls}",
        flush=True,
    )

    lock = threading.Lock()
    t0 = time.monotonic()

    def _worker(r: dict[str, Any]) -> dict[str, Any]:
        return run_teacher_episode(
            row=r,
            base_url=base_url,
            api_key=api_key,
            model=model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_tool_calls=args.max_tool_calls,
            assisted_feedback=feedback_by_id.get(r["scenario_id"]),
        )

    errors = 0
    with args.output.open("a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = {pool.submit(_worker, r): r["scenario_id"] for r in pending}
            for fut in concurrent.futures.as_completed(futs):
                sid = futs[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    with lock:
                        errors += 1
                        print(f"  [ERROR] {sid}: {exc}", file=sys.stderr, flush=True)
                    continue
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    records.append(rec)
                    if len(records) % 10 == 0 or len(records) == len(rows):
                        vsr = sum(1 for x in records if x["grade"]["verified_success"]) / len(records)
                        has_r = sum(1 for x in records if x["extra"]["max_reasoning_words"] > 0) / len(records)
                        print(
                            f"  [{len(records)}/{len(rows)}] verified={vsr*100:.1f}% | "
                            f"has_reasoning={has_r*100:.1f}% | errors={errors} | "
                            f"elapsed={time.monotonic()-t0:.1f}s",
                            flush=True,
                        )

    # Print per-(domain, bug_class) cell summary
    by_cell: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_cell[(rec["scenario"]["domain_id"], rec["scenario"]["bug_class"])].append(rec)

    print("\n=== Per-(Domain, Bug Class) Teacher Pass Rates ===")
    below_60 = 0
    for (d, b), recs in sorted(by_cell.items()):
        v = sum(1 for r in recs if r["grade"]["verified_success"])
        rate = v / len(recs)
        avg_calls = sum(r["tool_stats"]["total_calls"] for r in recs) / len(recs)
        avg_rw = sum(r["extra"]["max_reasoning_words"] for r in recs) / len(recs)
        flag = "  <-- BELOW 60%" if rate < 0.60 else ""
        if rate < 0.60:
            below_60 += 1
        print(
            f"  {d:22s} | {b:26s} | {v:3d}/{len(recs):<3d} ({rate*100:5.1f}%) | "
            f"calls={avg_calls:4.1f} | max_think_words={avg_rw:5.1f}{flag}"
        )
    overall_v = sum(1 for r in records if r["grade"]["verified_success"])
    print(
        f"\nTOTAL: {overall_v}/{len(records)} ({overall_v/max(1,len(records))*100:.1f}%) | "
        f"cells_below_60={below_60} | api_errors={errors}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
