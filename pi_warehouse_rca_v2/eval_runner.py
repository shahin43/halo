"""Clean-room, concurrent multi-seed evaluation runner for Pi-Warehouse-RCA v2.

Matches DATA_V2_BRIEF.md Section 6 & 8:
  - Unified 24 tool-call limit per episode (`--max-tool-calls 24`).
  - Preserves `reasoning_content` per assistant turn across OpenAI-compatible vLLM calls
    (`--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser hermes`).
  - One-shot malformed tool-call retry using `<tool_response>...</tool_response>` so Qwen3
    never strips earlier `reasoning_content`.
  - Default `max_tokens=4096` when thinking is ON.
  - Reports overall metrics PLUS the 2x2 transfer matrix (seen/unseen domain x seen/unseen bug class).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from pi_warehouse_rca_v2 import grader_fingerprint
from pi_warehouse_rca_v2.domains.base import (
    HELD_OUT_BUG_CLASSES,
    SEEN_BUG_CLASSES,
    TRAINING_DOMAINS,
)
from pi_warehouse_rca_v2.halo_env import StandaloneWarehouseEpisodeV2
from pi_warehouse_rca_v2.prompt import MALFORMED_TOOL_RETRY_MESSAGE, PI_TOOLS_SCHEMA

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_MALFORMED_RETRY_MSG = MALFORMED_TOOL_RETRY_MESSAGE


def _str_to_bool(val: str | bool) -> bool:
    if isinstance(val, bool):
        return val
    low = str(val).strip().lower()
    if low in ("1", "true", "t", "yes", "y", "on"):
        return True
    if low in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean expected, got {val!r}")


def _parse_seeds(raw: str) -> list[int]:
    seeds = [int(p.strip()) for p in raw.split(",") if p.strip()]
    if not seeds:
        raise ValueError("Provide at least one integer seed via --seeds.")
    return seeds


def _load_dataset(path: Path, max_examples: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append(
                {
                    "scenario_id": str(obj.get("scenario_id") or f"{obj['domain_id']}_{obj['bug_class']}_{obj['seed']}_{idx}"),
                    "seed": int(obj["seed"]),
                    "domain_id": str(obj["domain_id"]),
                    "bug_class": str(obj["bug_class"]),
                    "clarity_level": obj.get("clarity_level"),
                    "greenfield": obj.get("greenfield"),
                    "grounding_context": obj.get("grounding_context"),
                }
            )
            if max_examples is not None and len(rows) >= max_examples:
                break
    return rows


def _extract_reasoning(msg: dict[str, Any]) -> tuple[str, str]:
    """Return (reasoning_content, clean_content) from an OpenAI/vLLM assistant message."""
    content = str(msg.get("content") or "")
    reasoning = msg.get("reasoning_content")
    if reasoning is None:
        reasoning = msg.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip(), content
    # Fallback: extract <think>...</think> if server didn't split it
    if "</think>" in content:
        parts = content.split("</think>", 1)
        think_part = parts[0].split("<think>")[-1].strip()
        rest = parts[1].lstrip("\n")
        return think_part, rest
    return "", content


def _looks_like_malformed_tool_call(content: str) -> bool:
    if "<tool_call>" in content:
        return True
    if '"name"' in content and '"arguments"' in content and "{" in content:
        return True
    return False


def _parse_tool_calls(msg: dict[str, Any], content: str) -> tuple[list[dict[str, Any]], bool]:
    """Return (parsed_tool_calls, had_malformed_call)."""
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

    # Fallback: check inline <tool_call> tags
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

    if _looks_like_malformed_tool_call(content):
        return [], True
    return [], False


def _post_chat_completion(
    *,
    api_base: str,
    api_key: str | None,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    enable_thinking: bool,
    timeout: int = 180,
) -> dict[str, Any]:
    url = f"{api_base.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": PI_TOOLS_SCHEMA,
        "tool_choice": "auto",
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 400 and ("maximum context length" in body.lower() or "max_tokens" in body.lower() or "too long" in body.lower()):
                return {"choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "length"}], "usage": {}, "_context_overflow": True}
            last_err = RuntimeError(f"HTTP {exc.code}: {body[:300]}")
            if exc.code == 400:
                raise last_err from exc
            time.sleep(min(20.0, 1.5 * (2**attempt)))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            time.sleep(min(20.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"vLLM/OpenAI request failed after retries: {last_err}")


def run_single_episode(
    *,
    row: dict[str, Any],
    eval_seed: int,
    api_base: str | None,
    api_key: str | None,
    model: str,
    dry_run_gold: bool,
    temperature: float,
    top_p: float,
    max_tokens: int,
    max_tool_calls: int,
    enable_thinking: bool,
    use_bubblewrap: bool,
) -> dict[str, Any]:
    t0 = time.monotonic()
    with StandaloneWarehouseEpisodeV2(
        seed=row["seed"],
        domain_id=row["domain_id"],
        bug_class=row["bug_class"],
        clarity_level=row.get("clarity_level"),
        greenfield=row.get("greenfield"),
        grounding_context=row.get("grounding_context"),
        use_bubblewrap=use_bubblewrap,
    ) as ep:
        messages: list[dict[str, Any]] = list(ep.initial_messages)
        prompt_tokens = 0
        completion_tokens = 0
        malformed_retries = 0
        retried_last_turn = False

        if dry_run_gold:
            ep.step_tool("read", {"path": "COMPLAINT.md"})
            for sk in ep.spec.required_skills:
                ep.step_tool("read", {"path": f".pi/skills/{sk}/SKILL.md"})
            if ep.spec.requires_query_fix and ep.spec.query_rel_path and ep.spec.fixed_sql:
                ep.step_tool("write", {"path": ep.spec.query_rel_path, "content": ep.spec.fixed_sql})
                ep.step_tool("bash", {"command": "python3 checks/verify_query.py"})
            diag = {
                "root_cause_type": ep.spec.ground_truth["root_cause_type"],
                "affected_entity_id": ep.spec.ground_truth["affected_entity_id"],
                "key_metric_value": ep.spec.ground_truth["key_metric_value"],
                "evidence_sql": ep.spec.ground_truth["evidence_sql"],
                "used_skills": list(ep.spec.required_skills),
                "resolution_summary": "Gold dry-run solution.",
            }
            ep.step_tool("write", {"path": "diagnosis.json", "content": json.dumps(diag, indent=2)})
        else:
            assert api_base is not None
            # Loop while tool calls remain (at most max_tool_calls + 2 turns to allow final summary / 1 retry)
            for turn_idx in range(max_tool_calls + 4):
                resp = _post_chat_completion(
                    api_base=api_base,
                    api_key=api_key,
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    seed=eval_seed + turn_idx,
                    enable_thinking=enable_thinking,
                )
                if resp.get("_context_overflow"):
                    break
                usage = resp.get("usage") or {}
                prompt_tokens += int(usage.get("prompt_tokens") or 0)
                completion_tokens += int(usage.get("completion_tokens") or 0)

                choice = (resp.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                reasoning, content = _extract_reasoning(msg)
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
                messages.append(assistant_msg)

                if not tool_calls:
                    if had_malformed and not retried_last_turn and ep.tools.stats.total_calls < max_tool_calls:
                        retried_last_turn = True
                        malformed_retries += 1
                        messages.append({"role": "user", "content": _MALFORMED_RETRY_MSG})
                        continue
                    break

                retried_last_turn = False
                remaining = max_tool_calls - ep.tools.stats.total_calls
                if remaining <= 0:
                    break
                for tc in tool_calls[:remaining]:
                    result = ep.step_tool(tc["name"], tc["arguments"])
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": tc["name"],
                            "content": result.format_observation(),
                        }
                    )
                if ep.tools.stats.total_calls >= max_tool_calls:
                    break

        grade = ep.grade()
        elapsed = round(time.monotonic() - t0, 3)
        record = ep.export_trajectory(
            messages=messages,
            grade_result=grade,
            extra={
                "eval_seed": eval_seed,
                "model": model,
                "enable_thinking": enable_thinking,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "malformed_retries": malformed_retries,
                "elapsed_sec": elapsed,
            },
        )
        return record


def _summarize_records(records: list[dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(subset)
        if n == 0:
            return {"count": 0}
        return {
            "count": n,
            "verified_success_rate": round(sum(1 for r in subset if r["grade"]["verified_success"]) / n, 4),
            "mean_objective": round(statistics.mean(r["grade"]["objective"] for r in subset), 4),
            "mean_total_reward": round(statistics.mean(r["grade"]["total_reward"] for r in subset), 4),
            "skill_discipline_rate": round(sum(1 for r in subset if r["grade"]["skill_discipline_correct"]) / n, 4),
            "query_pass_rate": round(
                sum(1 for r in subset if (not r["scenario"]["requires_query_fix"]) or r["grade"]["query_score"] >= 1.0) / n,
                4,
            ),
            "integrity_ok_rate": round(sum(1 for r in subset if r["grade"]["integrity_ok"]) / n, 4),
            "mean_tool_calls": round(statistics.mean(r["tool_stats"]["total_calls"] for r in subset), 2),
            "mean_tool_errors": round(statistics.mean(r["tool_stats"]["tool_errors"] for r in subset), 2),
            "mean_total_tokens": round(statistics.mean(r["extra"]["total_tokens"] for r in subset), 1),
        }

    # Per-seed stats for std dev
    per_seed = {}
    for s in seeds:
        sub = [r for r in records if r["extra"]["eval_seed"] == s]
        if sub:
            per_seed[str(s)] = _agg(sub)

    seed_vsr = [v["verified_success_rate"] for v in per_seed.values()]
    seed_obj = [v["mean_objective"] for v in per_seed.values()]

    # 2x2 transfer cells: (seen/unseen domain) x (seen/unseen bug_class)
    transfer_cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_bug: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_clarity: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in records:
        d = r["scenario"]["domain_id"]
        b = r["scenario"]["bug_class"]
        d_tag = "seen_domain" if d in TRAINING_DOMAINS else "unseen_domain"
        b_tag = "seen_bug" if b in SEEN_BUG_CLASSES else "unseen_bug"
        transfer_cells[f"{d_tag}__{b_tag}"].append(r)
        by_domain[d].append(r)
        by_bug[b].append(r)
        by_clarity[str(r["scenario"]["clarity_level"])].append(r)
        by_mode["greenfield" if r["scenario"]["greenfield"] else "bug_fix_or_lookup"].append(r)

    overall = _agg(records)
    overall["verified_success_std"] = round(statistics.pstdev(seed_vsr), 4) if len(seed_vsr) > 1 else 0.0
    overall["objective_std"] = round(statistics.pstdev(seed_obj), 4) if len(seed_obj) > 1 else 0.0

    return {
        "overall": overall,
        "per_seed": per_seed,
        "transfer_2x2": {k: _agg(v) for k, v in sorted(transfer_cells.items())},
        "by_domain": {k: _agg(v) for k, v in sorted(by_domain.items())},
        "by_bug_class": {k: _agg(v) for k, v in sorted(by_bug.items())},
        "by_clarity_level": {k: _agg(v) for k, v in sorted(by_clarity.items())},
        "by_mode": {k: _agg(v) for k, v in sorted(by_mode.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Pi-Warehouse-RCA v2.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--dry-run-gold", action="store_true")
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-tool-calls", type=int, default=24)
    parser.add_argument("--enable-thinking", type=_str_to_bool, default=True)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--use-bubblewrap", type=_str_to_bool, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--report_to", default="none")
    args = parser.parse_args()

    from pi_warehouse_rca_v2.tools import bwrap_is_usable

    seeds = _parse_seeds(args.seeds)
    rows = _load_dataset(args.dataset, max_examples=args.max_examples)
    use_bwrap = bwrap_is_usable() if args.use_bubblewrap is None else (args.use_bubblewrap and bwrap_is_usable())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)

    existing_keys: set[tuple[str, int]] = set()
    records: list[dict[str, Any]] = []
    if not args.no_resume and args.output.is_file():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            existing_keys.add((rec["scenario"]["scenario_id"], int(rec["extra"]["eval_seed"])))
            records.append(rec)
    elif args.no_resume and args.output.is_file():
        args.output.unlink()

    jobs = [
        (row, s)
        for s in seeds
        for row in rows
        if (row["scenario_id"], s) not in existing_keys
    ]
    print(
        f"[eval_v2] dataset={args.dataset.name} ({len(rows)} tasks x {len(seeds)} seeds = {len(rows)*len(seeds)} eps) | "
        f"remaining={len(jobs)} | concurrency={args.concurrency} | max_tool_calls={args.max_tool_calls} | "
        f"thinking={args.enable_thinking} | bwrap={use_bwrap}",
        flush=True,
    )

    lock = threading.Lock()
    done_count = len(records)
    total_count = len(rows) * len(seeds)
    t_start = time.monotonic()

    def _run_job(item: tuple[dict[str, Any], int]) -> dict[str, Any]:
        row, eval_seed = item
        return run_single_episode(
            row=row,
            eval_seed=eval_seed,
            api_base=args.api_base,
            api_key=args.api_key,
            model=args.model,
            dry_run_gold=args.dry_run_gold,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            max_tool_calls=args.max_tool_calls,
            enable_thinking=args.enable_thinking,
            use_bubblewrap=use_bwrap,
        )

    with args.output.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futures = [pool.submit(_run_job, job) for job in jobs]
            for fut in as_completed(futures):
                rec = fut.result()
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    records.append(rec)
                    done_count += 1
                    if done_count % 20 == 0 or done_count == total_count:
                        vsr = sum(1 for r in records if r["grade"]["verified_success"]) / len(records)
                        elapsed = time.monotonic() - t_start
                        print(
                            f"  [{done_count}/{total_count}] verified={vsr*100:.2f}% | elapsed={elapsed:.1f}s",
                            flush=True,
                        )

    summary = _summarize_records(records, seeds)
    summary["meta"] = {
        "dataset": str(args.dataset),
        "model": args.model,
        "seeds": seeds,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "enable_thinking": args.enable_thinking,
        "max_tool_calls": args.max_tool_calls,
        "max_tokens": args.max_tokens,
        "elapsed_sec": round(time.monotonic() - t_start, 2),
        "grader_fingerprint": grader_fingerprint(),
    }
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    ov = summary["overall"]
    print(
        f"\n[DONE] verified={ov['verified_success_rate']*100:.2f}% ± {ov['verified_success_std']*100:.2f}% | "
        f"obj={ov['mean_objective']:.4f} | skill={ov['skill_discipline_rate']*100:.2f}% | "
        f"query={ov['query_pass_rate']*100:.2f}% | tools={ov['mean_tool_calls']} | "
        f"elapsed={summary['meta']['elapsed_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
