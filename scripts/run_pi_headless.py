#!/usr/bin/env python3
"""Headless Pi CLI runner and evaluator for `pi_warehouse_rca`.

Supports:
1. Running the real Pi coding agent (`pi --mode json -p ...`) inside a materialized
   or existing scenario workspace, parsing JSON-line events into `ToolUsageStats`,
   and grading with `pi_warehouse_rca.verifier.grade_workspace`.
2. `--dry-run-gold` mode to execute `spec.gold_edits` and `spec.gold_diagnosis`
   directly in bare Python without requiring `pi` on PATH.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pi_warehouse_rca.generator import generate_scenario
from pi_warehouse_rca.schemas import SCENARIO_TYPES
from pi_warehouse_rca.tools import ToolUsageStats
from pi_warehouse_rca.verifier import grade_workspace

DEFAULT_PROMPT = (
    "Investigate and resolve the warehouse reporting issue described in COMPLAINT.md. "
    "Read COMPLAINT.md first, inspect workspace files and .pi/skills/ only if relevant "
    "to the domain task, query warehouse.db read-only via python3 sqlite3, apply any "
    "required SQL fix to queries/failing_query.sql, run `python3 checks/verify_query.py` "
    "after your final edit, and write your structured findings to `diagnosis.json`."
)

_SKILL_PATH_RE = re.compile(
    r"(?:^|[\s'\"=/\\])(?:\./)?\.pi/skills/([A-Za-z0-9_.-]+)/SKILL\.md(?=$|[\s'\"`,;:\n])"
)
_SQL_CMD_RE = re.compile(
    r"(sqlite3|warehouse\.db|\bSELECT\s+|\bEXPLAIN\s+QUERY\s+PLAN\b|\bPRAGMA\s+)",
    re.IGNORECASE,
)


def _normalize_skill_read(path_str: str, workspace_dir: Path) -> str | None:
    cleaned = str(path_str).strip().replace("\\", "/")
    ws_prefix = str(workspace_dir.resolve()).replace("\\", "/").rstrip("/") + "/"
    if cleaned.startswith(ws_prefix):
        cleaned = cleaned[len(ws_prefix) :]
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    m = re.match(r"^(?:.*/)?\.pi/skills/([A-Za-z0-9_.-]+)/SKILL\.md$", cleaned)
    return m.group(1) if m else None


def _extract_skills_from_bash(command: str) -> list[str]:
    return [m.group(1) for m in _SKILL_PATH_RE.finditer(command)]


def _build_tool_usage_stats(
    *,
    skills_loaded: list[str],
    total_calls: int,
    read_calls: int,
    write_calls: int,
    edit_calls: int,
    bash_calls: int,
    tool_errors: int,
    sql_queries_run: int,
    verify_runs_after_last_edit: int,
    files_read: list[str] | None = None,
    files_edited: list[str] | None = None,
    files_written: list[str] | None = None,
    bash_commands: list[str] | None = None,
) -> ToolUsageStats:
    default_instance = ToolUsageStats()
    valid_fields = {f.name for f in dataclasses.fields(ToolUsageStats)}

    unique_skills = list(dict.fromkeys(skills_loaded))
    skills_value: Any = (
        set(unique_skills) if isinstance(default_instance.skills_loaded, set) else unique_skills
    )

    kwargs: dict[str, Any] = {
        "skills_loaded": skills_value,
        "total_calls": total_calls,
        "read_calls": read_calls,
        "write_calls": write_calls,
        "edit_calls": edit_calls,
        "bash_calls": bash_calls,
        "tool_errors": tool_errors,
        "sql_queries_run": sql_queries_run,
        "verify_runs_after_last_edit": verify_runs_after_last_edit,
    }
    optional_collections: dict[str, list[str] | None] = {
        "files_read": files_read,
        "files_edited": files_edited,
        "files_written": files_written,
        "bash_commands": bash_commands,
    }
    for key, val in optional_collections.items():
        if key in valid_fields and val is not None:
            default_val = getattr(default_instance, key)
            kwargs[key] = set(val) if isinstance(default_val, set) else list(val)

    filtered = {k: v for k, v in kwargs.items() if k in valid_fields}
    return ToolUsageStats(**filtered)


def parse_pi_json_events(
    raw_stdout: str, workspace_dir: Path
) -> tuple[ToolUsageStats, int, dict[str, Any], list[str]]:
    """Parse Pi `--mode json` JSONL output into ToolUsageStats, turns, token usage, and parse notes."""
    ordered_call_ids: list[str] = []
    calls_by_id: dict[str, dict[str, Any]] = {}
    tool_results: dict[str, bool] = {}
    parse_warnings: list[str] = []

    turn_end_count = 0
    assistant_msg_count = 0
    usage_seen_keys: set[str] = set()
    token_usage: dict[str, Any] = {
        "input": 0,
        "output": 0,
        "cache_read": 0,
        "cache_write": 0,
        "total": 0,
        "cost_total": 0.0,
    }

    def _register_call(call_id: str, name: str, args: Any) -> None:
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        if call_id not in calls_by_id:
            ordered_call_ids.append(call_id)
            calls_by_id[call_id] = {"name": name, "args": args}
        elif args and not calls_by_id[call_id]["args"]:
            calls_by_id[call_id]["args"] = args

    def _accumulate_usage(msg: dict[str, Any], dedup_key: str) -> None:
        if dedup_key in usage_seen_keys:
            return
        usage = msg.get("usage")
        if not isinstance(usage, dict):
            return
        usage_seen_keys.add(dedup_key)
        token_usage["input"] += int(usage.get("input", usage.get("input_tokens", 0)) or 0)
        token_usage["output"] += int(usage.get("output", usage.get("output_tokens", 0)) or 0)
        token_usage["cache_read"] += int(
            usage.get("cacheRead", usage.get("cache_read_tokens", 0)) or 0
        )
        token_usage["cache_write"] += int(
            usage.get("cacheWrite", usage.get("cache_write_tokens", 0)) or 0
        )
        total = usage.get("totalTokens", usage.get("total_tokens"))
        if total is None:
            total = (
                int(usage.get("input", usage.get("input_tokens", 0)) or 0)
                + int(usage.get("output", usage.get("output_tokens", 0)) or 0)
            )
        token_usage["total"] += int(total or 0)
        cost = usage.get("cost")
        if isinstance(cost, dict):
            token_usage["cost_total"] += float(cost.get("total", 0.0) or 0.0)
        elif isinstance(cost, (int, float)):
            token_usage["cost_total"] += float(cost)

    def _process_message(msg: dict[str, Any], *, count_usage: bool, msg_idx: int) -> None:
        nonlocal assistant_msg_count
        role = msg.get("role")
        if role == "assistant":
            if count_usage:
                assistant_msg_count += 1
                dedup_key = str(msg.get("id") or msg.get("timestamp") or f"msg_{msg_idx}")
                _accumulate_usage(msg, dedup_key)
            for idx, part in enumerate(msg.get("content", []) or []):
                if isinstance(part, dict) and part.get("type") in ("toolCall", "tool_call"):
                    call_id = str(
                        part.get("id")
                        or part.get("toolCallId")
                        or f"msg_{msg_idx}_part_{idx}"
                    )
                    _register_call(
                        call_id,
                        str(part.get("name", "")),
                        part.get("arguments", part.get("args", {})),
                    )
        elif role == "toolResult":
            call_id = msg.get("toolCallId")
            if call_id:
                tool_results[str(call_id)] = bool(msg.get("isError", False))

    for line_no, raw_line in enumerate(raw_stdout.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            parse_warnings.append(f"Skipped non-JSON line {line_no}: {line[:120]}")
            continue
        if not isinstance(event, dict):
            continue

        ev_type = event.get("type")
        if ev_type == "message_update":
            continue
        if ev_type == "turn_end":
            turn_end_count += 1

        if ev_type == "tool_execution_start":
            call_id = str(event.get("toolCallId") or f"exec_{len(ordered_call_ids)}")
            _register_call(
                call_id,
                str(event.get("toolName", "")),
                event.get("args", event.get("arguments", {})),
            )
        elif ev_type == "tool_execution_end":
            call_id = event.get("toolCallId")
            if call_id:
                tool_results[str(call_id)] = bool(event.get("isError", False))

        msg = event.get("message")
        if isinstance(msg, dict):
            _process_message(
                msg,
                count_usage=(ev_type in ("message_end", None)),
                msg_idx=line_no,
            )

        if ev_type == "agent_end" and isinstance(event.get("messages"), list):
            for idx, end_msg in enumerate(event["messages"]):
                if isinstance(end_msg, dict):
                    _process_message(
                        end_msg,
                        count_usage=(assistant_msg_count == 0),
                        msg_idx=100000 + idx,
                    )

    skills_loaded: list[str] = []
    files_read: list[str] = []
    files_edited: list[str] = []
    files_written: list[str] = []
    bash_commands: list[str] = []

    total_calls = 0
    read_calls = 0
    write_calls = 0
    edit_calls = 0
    bash_calls = 0
    tool_errors = 0
    sql_queries_run = 0
    verify_runs_after_last_edit = 0

    for call_id in ordered_call_ids:
        call = calls_by_id[call_id]
        name = call["name"].strip().lower()
        args = call["args"]
        is_error = tool_results.get(call_id, False)

        total_calls += 1
        if is_error:
            tool_errors += 1

        if name == "read":
            read_calls += 1
            path_val = str(args.get("path", ""))
            if path_val and not is_error:
                files_read.append(path_val)
            skill_name = _normalize_skill_read(path_val, workspace_dir)
            if skill_name and not is_error:
                skills_loaded.append(skill_name)
        elif name == "write":
            write_calls += 1
            path_val = str(args.get("path", "")).replace("\\", "/").lstrip("./")
            if path_val and not is_error:
                files_written.append(path_val)
                if path_val != "diagnosis.json" and not path_val.endswith("/diagnosis.json"):
                    verify_runs_after_last_edit = 0
        elif name == "edit":
            edit_calls += 1
            path_val = str(args.get("path", "")).replace("\\", "/").lstrip("./")
            if not is_error:
                if path_val:
                    files_edited.append(path_val)
                verify_runs_after_last_edit = 0
        elif name == "bash":
            bash_calls += 1
            cmd = str(args.get("command", ""))
            bash_commands.append(cmd)
            if not is_error:
                for skill_name in _extract_skills_from_bash(cmd):
                    skills_loaded.append(skill_name)
            if _SQL_CMD_RE.search(cmd):
                sql_queries_run += 1
            if "verify_query.py" in cmd:
                verify_runs_after_last_edit += 1

    turns_used = turn_end_count if turn_end_count > 0 else assistant_msg_count
    token_usage["cost_total"] = round(float(token_usage["cost_total"]), 6)

    stats = _build_tool_usage_stats(
        skills_loaded=skills_loaded,
        total_calls=total_calls,
        read_calls=read_calls,
        write_calls=write_calls,
        edit_calls=edit_calls,
        bash_calls=bash_calls,
        tool_errors=tool_errors,
        sql_queries_run=sql_queries_run,
        verify_runs_after_last_edit=verify_runs_after_last_edit,
        files_read=files_read,
        files_edited=files_edited,
        files_written=files_written,
        bash_commands=bash_commands,
    )
    return stats, turns_used, token_usage, parse_warnings


def _run_gold_dry_run(workspace_dir: Path, spec: Any) -> tuple[ToolUsageStats, int]:
    """Execute gold edits and gold diagnosis directly in Python without Pi CLI."""
    read_calls = 1  # Reading COMPLAINT.md
    write_calls = 0
    edit_calls = 0
    bash_calls = 0
    tool_errors = 0
    sql_queries_run = 0
    verify_runs_after_last_edit = 0
    skills_loaded: list[str] = []
    files_read: list[str] = ["COMPLAINT.md"]
    files_edited: list[str] = []
    files_written: list[str] = []
    bash_commands: list[str] = []

    complaint_path = workspace_dir / "COMPLAINT.md"
    if complaint_path.exists():
        complaint_path.read_text(encoding="utf-8")

    if spec.skill_required and spec.required_skill_name:
        skill_rel = f".pi/skills/{spec.required_skill_name}/SKILL.md"
        skill_path = workspace_dir / skill_rel
        if skill_path.exists():
            skill_path.read_text(encoding="utf-8")
        skills_loaded.append(spec.required_skill_name)
        files_read.append(skill_rel)
        read_calls += 1

    db_path = workspace_dir / "warehouse.db"
    evidence_sql = None
    if isinstance(spec.gold_diagnosis, dict):
        evidence_sql = spec.gold_diagnosis.get("evidence_sql")
    if db_path.exists():
        sql_to_run = evidence_sql or "SELECT 1"
        bash_calls += 1
        sql_queries_run += 1
        bash_commands.append(f"python3 sqlite3 ro: {sql_to_run}")
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            conn.execute(sql_to_run).fetchall()
            conn.close()
        except sqlite3.Error:
            tool_errors += 1

    for edit_op in spec.gold_edits:
        if isinstance(edit_op, dict):
            rel_path = edit_op["path"]
            old_text = edit_op["old_text"]
            new_text = edit_op["new_text"]
        else:
            rel_path = edit_op.path
            old_text = edit_op.old_text
            new_text = edit_op.new_text

        target = workspace_dir / rel_path
        text = target.read_text(encoding="utf-8")
        if old_text not in text:
            raise RuntimeError(f"Gold edit old_text not found in {rel_path}")
        target.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        edit_calls += 1
        files_edited.append(rel_path)
        verify_runs_after_last_edit = 0

    diag_path = workspace_dir / "diagnosis.json"
    diag_path.write_text(json.dumps(spec.gold_diagnosis, indent=2) + "\n", encoding="utf-8")
    write_calls += 1
    files_written.append("diagnosis.json")

    verify_script = workspace_dir / "checks" / "verify_query.py"
    if verify_script.exists():
        bash_calls += 1
        bash_commands.append("python3 checks/verify_query.py")
        proc = subprocess.run(
            [sys.executable, "checks/verify_query.py"],
            cwd=str(workspace_dir),
            capture_output=True,
            text=True,
            timeout=30,
        )
        verify_runs_after_last_edit += 1
        if proc.returncode != 0:
            tool_errors += 1

    total_calls = read_calls + write_calls + edit_calls + bash_calls
    stats = _build_tool_usage_stats(
        skills_loaded=skills_loaded,
        total_calls=total_calls,
        read_calls=read_calls,
        write_calls=write_calls,
        edit_calls=edit_calls,
        bash_calls=bash_calls,
        tool_errors=tool_errors,
        sql_queries_run=sql_queries_run,
        verify_runs_after_last_edit=verify_runs_after_last_edit,
        files_read=files_read,
        files_edited=files_edited,
        files_written=files_written,
        bash_commands=bash_commands,
    )
    return stats, total_calls


def _serialize_result(
    *,
    spec: Any,
    grade: Any,
    tool_stats: ToolUsageStats,
    turns_used: int,
    workspace_dir: Path,
    mode: str,
    token_usage: dict[str, Any] | None = None,
    pi_exit_code: int | None = None,
    timed_out: bool = False,
    parse_warnings: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "scenario": {
            "scenario_id": spec.scenario_id,
            "seed": spec.seed,
            "domain_pack": spec.domain_pack,
            "scenario_type": spec.scenario_type,
            "skill_required": spec.skill_required,
            "required_skill_name": spec.required_skill_name,
            "requires_query_fix": spec.requires_query_fix,
        },
        "mode": mode,
        "workspace": str(workspace_dir),
        "grade": {
            "objective": grade.objective,
            "total_reward": grade.total_reward,
            "shaping": dict(grade.shaping),
            "integrity_ok": grade.integrity_ok,
            "integrity_errors": list(grade.integrity_errors),
            "skill_discipline_correct": grade.skill_discipline_correct,
            "skill_loaded": list(grade.skill_loaded)
            if isinstance(grade.skill_loaded, (set, list, tuple))
            else grade.skill_loaded,
            "skill_expected": grade.skill_expected,
            "irrelevant_skills_loaded": list(grade.irrelevant_skills_loaded),
            "diagnosis_score": grade.diagnosis_score,
            "query_fix_score": grade.query_score,
            "evidence_sql_score": grade.evidence_sql_score,
            "skill_score": grade.skill_discipline_score,
            "patch_errors": list(grade.query_errors),
        },
        "tool_usage": {
            "total_calls": tool_stats.total_calls,
            "read_calls": tool_stats.read_calls,
            "write_calls": tool_stats.write_calls,
            "edit_calls": tool_stats.edit_calls,
            "bash_calls": tool_stats.bash_calls,
            "tool_errors": tool_stats.tool_errors,
            "sql_queries_run": tool_stats.sql_queries_run,
            "verify_runs_after_last_edit": tool_stats.verify_runs_after_last_edit,
            "skills_loaded": sorted(tool_stats.skills_loaded)
            if isinstance(tool_stats.skills_loaded, set)
            else list(tool_stats.skills_loaded),
        },
        "turns_used": turns_used,
        "token_usage": token_usage or {},
        "pi_exit_code": pi_exit_code,
        "timed_out": timed_out,
        "parse_warnings": parse_warnings or [],
    }


def _print_scorecard(payload: dict[str, Any], output_path: Path) -> None:
    sc = payload["scenario"]
    gr = payload["grade"]
    tu = payload["tool_usage"]
    lines = [
        "=== Pi Warehouse RCA Scorecard ===",
        f"scenario_id             : {sc['scenario_id']} ({sc['scenario_type']} | {sc['domain_pack']} | seed={sc['seed']})",
        f"mode                    : {payload['mode']}",
        f"objective               : {gr['objective']:.4f} (total_reward={gr['total_reward']:.4f}, integrity_ok={gr['integrity_ok']})",
        f"skill_discipline_correct: {gr['skill_discipline_correct']} (expected={gr['skill_expected']}, loaded={tu['skills_loaded']})",
        f"skills_loaded           : {tu['skills_loaded']}",
        f"tool_calls              : {tu['total_calls']} (read={tu['read_calls']}, write={tu['write_calls']}, edit={tu['edit_calls']}, bash={tu['bash_calls']}, errors={tu['tool_errors']})",
        f"query_fix_score         : {gr['query_fix_score']:.4f}",
        f"diagnosis_score         : {gr['diagnosis_score']:.4f}",
        f"evidence_sql_score      : {gr['evidence_sql_score']:.4f}",
        f"skill_score             : {gr['skill_score']:.4f}",
        f"turns_used              : {payload['turns_used']}",
        f"eval_result             : {output_path}",
    ]
    if gr["integrity_errors"]:
        lines.append(f"integrity_errors        : {gr['integrity_errors']}")
    if gr["patch_errors"]:
        lines.append(f"patch_errors            : {gr['patch_errors']}")
    print("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="Scenario generator seed (default: 0).")
    parser.add_argument(
        "--domain-pack",
        choices=("train", "eval_heldout", "eval_ood"),
        default="train",
        help="Domain pack split (default: train).",
    )
    parser.add_argument(
        "--scenario-type",
        choices=SCENARIO_TYPES,
        default=None,
        help="Optional scenario type; inferred deterministically from seed if omitted.",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="Workspace directory. Uses an existing workspace if populated, else materializes here (or uses a temp dir if omitted).",
    )
    parser.add_argument(
        "--existing",
        action="store_true",
        help="Treat --workspace as an already-materialized workspace (do not overwrite it).",
    )
    parser.add_argument(
        "--keep-workspace",
        action="store_true",
        help="Keep temporary workspace directory when --workspace is omitted.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output path for eval_result.json (default: <workspace>/eval_result.json or ./eval_result.json).",
    )
    parser.add_argument("--provider", type=str, default=None, help="Optional Pi --provider flag.")
    parser.add_argument("--model", type=str, default=None, help="Optional Pi --model flag.")
    parser.add_argument(
        "--extra-args",
        action="append",
        default=[],
        help="Extra flags forwarded to `pi` (can be repeated or quoted string).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Subprocess timeout in seconds for `pi` (default: 300).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_PROMPT,
        help="Prompt string passed to `pi --mode json -p`.",
    )
    parser.add_argument(
        "--dry-run-gold",
        action="store_true",
        help="Execute gold reference edits and diagnosis directly in Python without invoking `pi`.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if args.workspace is None:
        if args.keep_workspace:
            workspace_dir = Path(tempfile.mkdtemp(prefix="pi_warehouse_rca_")).resolve()
        else:
            temp_ctx = tempfile.TemporaryDirectory(prefix="pi_warehouse_rca_")
            workspace_dir = Path(temp_ctx.name).resolve()
        spec = generate_scenario(
            workspace_dir,
            seed=args.seed,
            domain_pack=args.domain_pack,
            scenario_type=args.scenario_type,
        )
    else:
        workspace_dir = args.workspace.resolve()
        is_existing = args.existing or (
            (workspace_dir / "COMPLAINT.md").exists() and (workspace_dir / "warehouse.db").exists()
        )
        if is_existing:
            with tempfile.TemporaryDirectory(prefix="pi_warehouse_ref_") as ref_dir:
                spec = generate_scenario(
                    ref_dir,
                    seed=args.seed,
                    domain_pack=args.domain_pack,
                    scenario_type=args.scenario_type,
                )
        else:
            workspace_dir.mkdir(parents=True, exist_ok=True)
            spec = generate_scenario(
                workspace_dir,
                seed=args.seed,
                domain_pack=args.domain_pack,
                scenario_type=args.scenario_type,
            )

    try:
        if args.dry_run_gold:
            tool_stats, turns_used = _run_gold_dry_run(workspace_dir, spec)
            token_usage: dict[str, Any] = {}
            pi_exit_code: int | None = None
            timed_out = False
            parse_warnings: list[str] = []
            mode = "dry_run_gold"
            raw_trace = ""
        else:
            pi_bin = shutil.which("pi")
            if pi_bin is None:
                print(
                    "ERROR: `pi` CLI not found on PATH. Run inside docker/Dockerfile.pi-local "
                    "or pass `--dry-run-gold` to smoke-test without Pi installed.",
                    file=sys.stderr,
                )
                return 2

            cmd = [pi_bin, "--mode", "json", "-p", args.prompt]
            if args.provider:
                cmd.extend(["--provider", args.provider])
            if args.model:
                cmd.extend(["--model", args.model])
            for extra in args.extra_args:
                cmd.extend(shlex.split(extra))

            timed_out = False
            raw_trace = ""
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(workspace_dir),
                    capture_output=True,
                    text=True,
                    timeout=args.timeout,
                )
                raw_trace = proc.stdout or ""
                pi_exit_code = proc.returncode
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                pi_exit_code = None
                if isinstance(exc.stdout, bytes):
                    raw_trace = exc.stdout.decode("utf-8", errors="replace")
                else:
                    raw_trace = exc.stdout or ""

            tool_stats, turns_used, token_usage, parse_warnings = parse_pi_json_events(
                raw_trace, workspace_dir
            )
            mode = "pi_headless"

        grade = grade_workspace(
            workspace_dir,
            spec,
            tool_stats=tool_stats,
            turns_used=turns_used,
        )

        if args.output is not None:
            output_path = args.output.resolve()
        elif args.workspace is not None or args.keep_workspace:
            output_path = workspace_dir / "eval_result.json"
        else:
            output_path = (Path.cwd() / "eval_result.json").resolve()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        if raw_trace and (args.workspace is not None or args.keep_workspace):
            (workspace_dir / "pi_trace.jsonl").write_text(raw_trace, encoding="utf-8")

        payload = _serialize_result(
            spec=spec,
            grade=grade,
            tool_stats=tool_stats,
            turns_used=turns_used,
            workspace_dir=workspace_dir,
            mode=mode,
            token_usage=token_usage,
            pi_exit_code=pi_exit_code,
            timed_out=timed_out,
            parse_warnings=parse_warnings,
        )
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        _print_scorecard(payload, output_path)
        return 0 if grade.objective == 1.0 else 1
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
