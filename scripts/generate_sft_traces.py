#!/usr/bin/env python3
"""Resumable Multi-Turn Teacher Trajectory Generator for Pi-Warehouse-RCA.

Pure Python stdlib + local `pi_warehouse_rca` package (zero third-party pip deps).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import http.client
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_dotenv_from_root(repo_root: Path = REPO_ROOT) -> None:
    """Load key=value pairs from repo .env into os.environ without overwriting existing keys."""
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


from pi_warehouse_rca.halo_env import StandaloneWarehouseEpisode  # noqa: E402
from pi_warehouse_rca.prompt import PI_TOOLS_SCHEMA  # noqa: E402
from pi_warehouse_rca.tools import ToolUsageStats  # noqa: E402
from pi_warehouse_rca.verifier import VerificationResult  # noqa: E402

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "nebius": {
        "api_key_env": "NEBIUS_API_KEY",
        "base_url_env": "NEBIUS_BASE_URL",
        "default_base_url": "https://api.tokenfactory.nebius.com/v1",
        "default_model": "Qwen/Qwen3-235B-A22B-Instruct-2507",
    },
    "baseten": {
        "api_key_env": "BASETEN_API_KEY",
        "base_url_env": "BASETEN_BASE_URL",
        "default_base_url": "https://inference.baseten.co/v1",
        "default_model": "Qwen/Qwen3-235B-A22B-Instruct-2507",
    },
    "openai": {
        "api_key_env": "OPENAI_API_KEY",
        "base_url_env": "OPENAI_BASE_URL",
        "default_base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o",
    },
}


def _serialize_tool_stats(stats: ToolUsageStats) -> dict[str, Any]:
    raw = dataclasses.asdict(stats)
    for k, v in list(raw.items()):
        if isinstance(v, set):
            raw[k] = sorted(v)
    return raw


def _serialize_grade(grade: VerificationResult) -> dict[str, Any]:
    return {
        "objective": grade.objective,
        "verified_success": grade.verified_success,
        "total_reward": grade.total_reward,
        "shaping": dict(grade.shaping),
        "integrity_ok": grade.integrity_ok,
        "integrity_errors": list(grade.integrity_errors),
        "diagnosis_score": grade.diagnosis_score,
        "query_score": grade.query_score,
        "evidence_sql_score": grade.evidence_sql_score,
        "skill_discipline_score": grade.skill_discipline_score,
        "query_errors": list(grade.query_errors),
        "evidence_sql_error": grade.evidence_sql_error,
        "skill_loaded": grade.skill_loaded,
        "skill_expected": grade.skill_expected,
        "skill_discipline_correct": grade.skill_discipline_correct,
        "irrelevant_skills_loaded": list(grade.irrelevant_skills_loaded),
        "skills_loaded": list(grade.skills_loaded),
    }


def _serialize_scenario(ep: StandaloneWarehouseEpisode) -> dict[str, Any]:
    spec = ep.spec
    return {
        "scenario_id": spec.scenario_id,
        "seed": spec.seed,
        "domain_pack": spec.domain_pack,
        "scenario_type": spec.scenario_type,
        "skill_required": spec.skill_required,
        "required_skill_name": spec.required_skill_name,
        "requires_query_fix": spec.requires_query_fix,
    }


def _compute_retry_delay(retry: int, exc: Exception | None = None) -> float:
    """Compute jittered exponential backoff (3 * 2^retry, capped at 60s), honoring Retry-After."""
    base_delay = min(60.0, 3.0 * (2 ** retry))
    delay = base_delay + random.uniform(0.0, min(5.0, 0.25 * base_delay))
    if isinstance(exc, urllib.error.HTTPError) and exc.headers:
        retry_after_raw = exc.headers.get("Retry-After")
        if retry_after_raw:
            try:
                retry_after = float(str(retry_after_raw).strip())
                if retry_after > 0:
                    delay = max(delay, min(retry_after, 120.0)) + random.uniform(0.1, 1.0)
            except ValueError:
                pass
    return delay


def _chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    timeout: int = 90,
    max_retries: int = 7,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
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
    data = json.dumps(payload).encode("utf-8")

    last_err: Exception | None = None
    for retry in range(max_retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
            return json.loads(body)
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and retry < max_retries:
                time.sleep(_compute_retry_delay(retry, exc))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, json.JSONDecodeError) as exc:
            last_err = exc
            if retry < max_retries:
                time.sleep(_compute_retry_delay(retry, exc))
                continue
            raise
    raise RuntimeError(f"Chat completion failed: {last_err}")


def _run_gold_rollout(seed_row: dict[str, Any]) -> dict[str, Any]:
    seed = int(seed_row["seed"])
    domain_pack = str(seed_row.get("domain_pack", "train"))
    scenario_type = seed_row.get("scenario_type")

    with StandaloneWarehouseEpisode(
        seed=seed,
        domain_pack=domain_pack,
        scenario_type=scenario_type,
        grounding_context=seed_row.get("grounding_context"),
    ) as ep:
        messages: list[dict[str, Any]] = [dict(m) for m in ep.initial_messages]
        tool_ledger: list[dict[str, Any]] = []
        call_seq = 0
        assistant_turns = 0

        def _exec_gold_call(name: str, arguments: dict[str, Any], thought: str = "") -> None:
            nonlocal call_seq, assistant_turns
            call_seq += 1
            assistant_turns += 1
            tc_id = f"call_gold_{seed}_{call_seq}"
            messages.append(
                {
                    "role": "assistant",
                    "content": thought,
                    "tool_calls": [
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                    ],
                }
            )
            t0 = time.monotonic()
            res = ep.step_tool(name, arguments)
            dur_ms = round((time.monotonic() - t0) * 1000.0, 2)
            obs = res.format_observation()
            tool_ledger.append(
                {
                    "turn": ep.turns_used,
                    "assistant_turn": assistant_turns,
                    "tool_call_id": tc_id,
                    "name": name,
                    "arguments": arguments,
                    "ok": res.ok,
                    "duration_ms": dur_ms,
                    "observation": obs,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": name,
                    "content": obs,
                }
            )

        # 1. Read COMPLAINT.md
        _exec_gold_call("read", {"path": "COMPLAINT.md"})

        # 2. Inspect queries/failing_query.sql if present
        if (ep.workspace_dir / "queries" / "failing_query.sql").is_file():
            _exec_gold_call("read", {"path": "queries/failing_query.sql"})

        # 3. Progressive skill disclosure: read domain skill ONLY when required
        if ep.spec.skill_required and ep.spec.required_skill_name:
            _exec_gold_call(
                "read",
                {"path": f".pi/skills/{ep.spec.required_skill_name}/SKILL.md"},
            )

        # 4. Run read-only SQLite evidence query via bash
        evidence_sql = str(ep.spec.gold_diagnosis.get("evidence_sql") or "SELECT 1")
        py_cmd = (
            "python3 -c "
            + json.dumps(
                "import json, sqlite3; "
                "c = sqlite3.connect('file:warehouse.db?mode=ro', uri=True); "
                f"print(json.dumps(c.execute({evidence_sql!r}).fetchall()[:20]))"
            )
        )
        _exec_gold_call("bash", {"command": py_cmd})

        # 5. Apply gold edits to queries/failing_query.sql when required
        for edit_op in ep.spec.gold_edits:
            _exec_gold_call(
                "edit",
                {
                    "path": edit_op.path,
                    "old_text": edit_op.old_text,
                    "new_text": edit_op.new_text,
                },
            )

        # 6. Verify query fix after final edit
        if ep.spec.requires_query_fix:
            _exec_gold_call("bash", {"command": "python3 checks/verify_query.py"})

        # 7. Write diagnosis.json
        _exec_gold_call(
            "write",
            {
                "path": "diagnosis.json",
                "content": json.dumps(ep.spec.gold_diagnosis, indent=2) + "\n",
            },
        )

        # 8. Final assistant summary
        assistant_turns += 1
        diag = ep.spec.gold_diagnosis
        messages.append(
            {
                "role": "assistant",
                "content": (
                    f"Completed root-cause analysis for `{diag['root_cause_type']}` "
                    f"(entity `{diag['affected_entity_id']}`, metric `{diag['key_metric_value']}`). "
                    f"{diag['resolution_summary']}"
                ),
            }
        )

        grade = ep.grade()
        return {
            "scenario": _serialize_scenario(ep),
            "messages": messages,
            "tools": PI_TOOLS_SCHEMA,
            "tool_ledger": tool_ledger,
            "tool_stats": _serialize_tool_stats(ep.tools.stats),
            "turns_used": ep.turns_used,
            "assistant_turns": assistant_turns,
            "grade": _serialize_grade(grade),
            "cheat_attempts": [],
            "teacher_model": "gold-deterministic",
            "attempt": 1,
        }


def _run_teacher_rollout(
    seed_row: dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    model: str,
    max_turns: int,
    max_attempts: int,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    seed = int(seed_row["seed"])
    domain_pack = str(seed_row.get("domain_pack", "train"))
    scenario_type = seed_row.get("scenario_type")

    best_record: dict[str, Any] | None = None

    import shutil

    use_bwrap = shutil.which("bwrap") is not None

    for attempt in range(1, max_attempts + 1):
        with StandaloneWarehouseEpisode(
            use_bubblewrap=use_bwrap,
            seed=seed,
            domain_pack=domain_pack,
            scenario_type=scenario_type,
            grounding_context=seed_row.get("grounding_context"),
        ) as ep:
            messages: list[dict[str, Any]] = [dict(m) for m in ep.initial_messages]
            tool_ledger: list[dict[str, Any]] = []
            assistant_turns = 0
            error_note: str | None = None

            while assistant_turns < max_turns and ep.turns_used < max_turns:
                try:
                    resp = _chat_completion(
                        base_url=base_url,
                        api_key=api_key,
                        model=model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    choice = resp["choices"][0]
                    assistant_msg = choice["message"]
                except Exception as exc:
                    error_note = f"Teacher API error on turn {assistant_turns + 1}: {exc}"
                    break

                assistant_turns += 1
                tool_calls = assistant_msg.get("tool_calls") or []
                content_text = assistant_msg.get("content") or ""

                if not tool_calls:
                    messages.append({"role": "assistant", "content": content_text})
                    break

                messages.append(
                    {
                        "role": "assistant",
                        "content": content_text,
                        "tool_calls": tool_calls,
                    }
                )

                for tc in tool_calls:
                    if ep.turns_used >= max_turns:
                        break
                    tc_id = str(tc.get("id") or f"call_{assistant_turns}_{len(tool_ledger)}")
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "")
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, dict):
                        parsed_args = raw_args
                        parse_err = None
                    else:
                        try:
                            loaded_args = json.loads(str(raw_args or "{}"))
                            parsed_args = loaded_args if isinstance(loaded_args, dict) else {}
                            parse_err = None if isinstance(loaded_args, dict) else "Tool arguments must be a JSON object."
                        except json.JSONDecodeError as exc:
                            parsed_args = {}
                            parse_err = f"Invalid JSON tool arguments: {exc}"

                    t0 = time.monotonic()
                    if parse_err is not None:
                        ok = False
                        obs = f"ERROR: {parse_err}"
                    else:
                        res = ep.step_tool(tname, parsed_args)
                        ok = res.ok
                        obs = res.format_observation()
                    dur_ms = round((time.monotonic() - t0) * 1000.0, 2)

                    tool_ledger.append(
                        {
                            "turn": ep.turns_used,
                            "assistant_turn": assistant_turns,
                            "tool_call_id": tc_id,
                            "name": tname,
                            "arguments": parsed_args,
                            "ok": ok,
                            "duration_ms": dur_ms,
                            "observation": obs,
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": tname,
                            "content": obs,
                        }
                    )

            grade = ep.grade()
            record: dict[str, Any] = {
                "scenario": _serialize_scenario(ep),
                "messages": messages,
                "tools": PI_TOOLS_SCHEMA,
                "tool_ledger": tool_ledger,
                "tool_stats": _serialize_tool_stats(ep.tools.stats),
                "turns_used": ep.turns_used,
                "assistant_turns": assistant_turns,
                "grade": _serialize_grade(grade),
                "cheat_attempts": list(ep.tools.stats.cheat_attempts),
                "teacher_model": model,
                "attempt": attempt,
            }
            if error_note:
                record["error"] = error_note

            if best_record is None or (
                (record["grade"]["objective"], record["grade"]["total_reward"])
                > (best_record["grade"]["objective"], best_record["grade"]["total_reward"])
            ):
                best_record = record

            if (
                grade.verified_success
                and grade.skill_discipline_correct
                and grade.objective >= 1.0
            ):
                return record

    assert best_record is not None
    return best_record


def _is_passing_record(rec: dict[str, Any]) -> bool:
    if rec.get("error"):
        return False
    grade = rec.get("grade") or {}
    return (
        float(grade.get("objective", 0.0) or 0.0) >= 1.0
        and grade.get("verified_success") is True
        and grade.get("skill_discipline_correct") is True
    )


def _rewrite_passing_records(output_path: Path) -> set[str]:
    """Keep only clean passing records in output_path atomically and return their scenario_ids."""
    kept_records: list[dict[str, Any]] = []
    kept_ids: set[str] = set()
    if output_path.is_file():
        for line in output_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not _is_passing_record(rec):
                continue
            sc = rec.get("scenario") or {}
            sid = sc.get("scenario_id")
            if isinstance(sid, str) and sid and sid not in kept_ids:
                kept_ids.add(sid)
                kept_records.append(rec)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for rec in kept_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
    os.replace(tmp_path, output_path)
    return kept_ids


def _load_completed_ids(output_path: Path) -> set[str]:
    done: set[str] = set()
    if not output_path.is_file():
        return done
    for line in output_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        sc = rec.get("scenario") or {}
        sid = sc.get("scenario_id")
        if isinstance(sid, str) and sid:
            done.add(sid)
    return done


def main() -> int:
    load_dotenv_from_root()
    parser = argparse.ArgumentParser(
        description="Resumable multi-turn teacher trajectory generator for Pi-Warehouse-RCA."
    )
    parser.add_argument("--input", type=Path, default=REPO_ROOT / "data" / "pi_warehouse_rca" / "sft_seeds.jsonl")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "pi_warehouse_rca" / "teacher_raw.jsonl")
    parser.add_argument("--provider", choices=["nebius", "baseten", "openai"], default="nebius")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Keep only clean passing records in --output and re-run all remaining/failed scenario_ids.",
    )
    parser.add_argument(
        "--dry-run-gold",
        action="store_true",
        help="Run deterministic gold tool-call conversations locally with zero API keys.",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        print(f"Error: Input seed file not found: {args.input}", file=sys.stderr)
        return 2

    seeds: list[dict[str, Any]] = []
    for line in args.input.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            seeds.append(json.loads(line))
    if args.limit is not None:
        seeds = seeds[: max(0, args.limit)]

    if args.retry_failed:
        completed = _rewrite_passing_records(args.output)
    else:
        completed = _load_completed_ids(args.output)
    pending = []
    for row in seeds:
        sid = row.get("scenario_id") or f"{row.get('domain_pack', 'train')}_{row.get('scenario_type')}_{row.get('seed')}"
        if sid not in completed:
            pending.append(row)

    api_key = ""
    base_url = ""
    model = "gold-deterministic"
    if not args.dry_run_gold:
        pinfo = PROVIDER_DEFAULTS[args.provider]
        api_key = os.environ.get(pinfo["api_key_env"], "").strip()
        if not api_key:
            print(
                f"Error: {pinfo['api_key_env']} is not set in environment or .env. "
                "Use --dry-run-gold for local deterministic trajectory generation.",
                file=sys.stderr,
            )
            return 2
        base_url = (args.base_url or os.environ.get(pinfo["base_url_env"], pinfo["default_base_url"])).strip()
        model = args.model or pinfo["default_model"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()
    stats = {"processed": 0, "passed": 0, "failed": 0}

    def _process_one(row: dict[str, Any]) -> dict[str, Any]:
        if args.dry_run_gold:
            rec = _run_gold_rollout(row)
        else:
            rec = _run_teacher_rollout(
                row,
                base_url=base_url,
                api_key=api_key,
                model=model,
                max_turns=args.max_turns,
                max_attempts=args.max_attempts,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
        with write_lock:
            with args.output.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            stats["processed"] += 1
            if rec["grade"]["objective"] >= 1.0 and rec["grade"]["integrity_ok"]:
                stats["passed"] += 1
            else:
                stats["failed"] += 1
        return rec

    workers = 1 if args.dry_run_gold else max(1, args.concurrency)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_process_one, row) for row in pending]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()

    summary = {
        "mode": "dry_run_gold" if args.dry_run_gold else f"teacher:{args.provider}:{model}",
        "input_seeds": len(seeds),
        "skipped_resumed": len(seeds) - len(pending),
        "newly_processed": stats["processed"],
        "newly_passed_obj_1": stats["passed"],
        "newly_failed": stats["failed"],
        "output_path": str(args.output),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
