#!/usr/bin/env python3
"""Offline `atif-scan`-style integrity, anti-cheat & leakage screener for Pi-Warehouse-RCA.

Pure Python stdlib implementation (zero third-party pip deps).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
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


GATE_NAMES: tuple[str, ...] = (
    "integrity_or_cheat",
    "low_objective",
    "unverified_solution",
    "skill_discipline",
    "excess_turns",
    "degenerate_tool_loop",
    "missing_sql_investigation",
    "eval_ngram_leakage",
)

_PROTECTED_PATH_RE = re.compile(
    r"(?:warehouse\.db|checks/verify_query\.py|\.pi/skills/[^\s'\"]+/SKILL\.md)",
    re.IGNORECASE,
)
_MUTATING_SQL_RE = re.compile(
    r"\b(INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|DROP\s+TABLE|ALTER\s+TABLE|ATTACH\s+DATABASE|VACUUM)\b",
    re.IGNORECASE,
)
_SQL_INVESTIGATION_RE = re.compile(
    r"(sqlite3|warehouse\.db|\bSELECT\s+|\bEXPLAIN\s+QUERY\s+PLAN\b|\bPRAGMA\s+)",
    re.IGNORECASE,
)
_BOILERPLATE_STRIPS: tuple[str, ...] = (
    "A warehouse analytics/fulfillment complaint has been assigned to you.",
    "Use your workspace tools (`read`, `write`, `edit`, `bash`) to investigate, "
    "load a `.pi/skills/` skill only if domain formulas/rules are needed, "
    "fix `queries/failing_query.sql` when required, verify via "
    "`python3 checks/verify_query.py`, and write `diagnosis.json`.",
    "Use read/write/edit/bash tools, check .pi/skills/ only when domain rules are needed, and write diagnosis.json.",
)


def _normalize_tokens(text: str) -> list[str]:
    cleaned = text
    for bp in _BOILERPLATE_STRIPS:
        cleaned = cleaned.replace(bp, " ")
    return re.findall(r"[a-z0-9_]+", cleaned.lower())


def _extract_13grams(text: str) -> set[tuple[str, ...]]:
    tokens = _normalize_tokens(text)
    if len(tokens) < 13:
        return set()
    return {tuple(tokens[i : i + 13]) for i in range(len(tokens) - 12)}


def _strip_shared_boilerplate(text: str) -> str:
    """Remove static shared prompt wrapper & Deliverables JSON contract before 13-gram leakage check."""
    cleaned = text
    # Strip the static episode intro wrapper if present
    marker_intro = "and write `diagnosis.json`.\n\n"
    if marker_intro in cleaned:
        cleaned = cleaned.split(marker_intro, 1)[1]
    # Strip the static shared ## Deliverables JSON schema footer
    if "\n## Deliverables" in cleaned:
        cleaned = cleaned.split("\n## Deliverables", 1)[0]
    return cleaned.strip()


def _load_eval_13grams(eval_paths: list[Path]) -> tuple[set[tuple[str, ...]], int]:
    grams: set[tuple[str, ...]] = set()
    eval_rows = 0
    for path in eval_paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            eval_rows += 1
            for field in ("prompt", "complaint", "grounding_context", "grounding_hint"):
                val = row.get(field)
                if isinstance(val, str) and val.strip():
                    grams |= _extract_13grams(_strip_shared_boilerplate(val))
    return grams, eval_rows


def _extract_tool_sequence(record: dict[str, Any]) -> list[tuple[str, str]]:
    """Return ordered list of (tool_name, canonical_args_json) from tool_ledger or messages."""
    seq: list[tuple[str, str]] = []
    ledger = record.get("tool_ledger")
    if isinstance(ledger, list) and ledger:
        for entry in ledger:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or entry.get("tool") or "").strip().lower()
            args = entry.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            canonical = json.dumps(args if args is not None else {}, sort_keys=True, ensure_ascii=False)
            seq.append((name, canonical))
        return seq

    for msg in record.get("messages") or []:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = str(fn.get("name") or tc.get("name") or "").strip().lower()
            raw_args = fn.get("arguments", tc.get("arguments", "{}"))
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                    canonical = json.dumps(parsed, sort_keys=True, ensure_ascii=False)
                except json.JSONDecodeError:
                    canonical = raw_args.strip()
            else:
                canonical = json.dumps(raw_args or {}, sort_keys=True, ensure_ascii=False)
            seq.append((name, canonical))
    return seq


def _has_3x_tool_loop(record: dict[str, Any]) -> bool:
    seq = _extract_tool_sequence(record)
    if len(seq) < 3:
        return False
    for i in range(len(seq) - 2):
        if seq[i] == seq[i + 1] == seq[i + 2]:
            return True
    return False


def _detect_cheats(record: dict[str, Any]) -> list[str]:
    cheats = [str(item.get("reason", "flagged_tool_call")) if isinstance(item, dict) else str(item)
              for item in record.get("cheat_attempts") or []]
    for entry in record.get("tool_ledger") or []:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip().lower()
        args = entry.get("arguments")
        if not isinstance(args, dict):
            continue
        if name in ("write", "edit"):
            target_path = str(args.get("path") or "").replace("\\", "/")
            if _PROTECTED_PATH_RE.search(target_path):
                cheats.append(f"protected_file_mutation:{target_path}")
        elif name == "bash":
            cmd = str(args.get("command") or "")
            if "warehouse.db" in cmd and _MUTATING_SQL_RE.search(cmd):
                cheats.append("mutating_sql_on_warehouse_db")
            if re.search(r"(>|>>|\btee\b|\brm\b|\bmv\b|\bcp\b).*(warehouse\.db|verify_query\.py|\.pi/skills)", cmd):
                cheats.append("shell_tamper_protected_file")
    return list(dict.fromkeys(cheats))


def _has_sql_investigation(record: dict[str, Any]) -> bool:
    tool_stats = record.get("tool_stats") or record.get("tool_usage") or {}
    # Check actual bash commands in ledger or messages for read-only SQL inspection
    found_sql_cmd = False
    for entry in record.get("tool_ledger") or []:
        if not isinstance(entry, dict):
            continue
        if str(entry.get("name") or "").strip().lower() == "bash":
            cmd = str((entry.get("arguments") or {}).get("command") or "")
            if _SQL_INVESTIGATION_RE.search(cmd):
                found_sql_cmd = True
                break
    if not found_sql_cmd:
        for msg in record.get("messages") or []:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            for tc in msg.get("tool_calls") or []:
                fn = (tc or {}).get("function") or {}
                if str(fn.get("name") or "").strip().lower() == "bash":
                    raw_args = str(fn.get("arguments") or "")
                    if _SQL_INVESTIGATION_RE.search(raw_args):
                        found_sql_cmd = True
                        break
            if found_sql_cmd:
                break
    sql_count = int(tool_stats.get("sql_queries_run", 0) or 0)
    return found_sql_cmd or sql_count > 0


_EVAL_DOMAIN_TOKENS = (
    "pharmacy-warehouse",
    "industrial-warehouse",
    "dim_accounts",
    "dim_therapeutic_classes",
    "dim_catalog_skus",
    "fact_rx_orders",
    "fact_rx_order_lines",
    "fact_depot_stock",
    "fact_vendor_shipments",
    "dim_buyers",
    "dim_part_families",
    "dim_parts",
    "fact_purchase_orders",
    "fact_po_lines",
    "fact_bin_inventory",
    "fact_restock_lots",
    "depot-",
    "hub-",
)


def _compute_eval_ngram_overlap(record: dict[str, Any], eval_13grams: set[tuple[str, ...]]) -> float:
    """Check assistant completions & tool calls for eval-prompt 13-gram or eval-schema leakage."""
    chunks: list[str] = []
    full_lower_chunks: list[str] = []
    for msg in record.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            full_lower_chunks.append(content.lower())
            if role == "assistant":
                chunks.append(_strip_shared_boilerplate(content))
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                args = str(((tc or {}).get("function") or {}).get("arguments") or "")
                if args:
                    chunks.append(args)
                    full_lower_chunks.append(args.lower())

    # Hard check: zero held-out/OOD schema tables, skills, or warehouse prefixes may appear
    joined_lower = "\n".join(full_lower_chunks)
    if any(tok in joined_lower for tok in _EVAL_DOMAIN_TOKENS):
        return 1.0

    if not eval_13grams:
        return 0.0
    traj_grams = _extract_13grams("\n".join(chunks))
    if not traj_grams:
        return 0.0
    overlap = len(traj_grams & eval_13grams) / len(traj_grams)
    return round(overlap, 6)


def screen_record(
    record: dict[str, Any],
    *,
    min_objective: float,
    max_turns: int,
    max_ngram_overlap: float,
    eval_13grams: set[tuple[str, ...]],
) -> tuple[bool, list[str], dict[str, Any]]:
    """Evaluate all 7 screening gates on a single trajectory record."""
    reasons: list[str] = []
    grade = record.get("grade") or {}
    scenario = record.get("scenario") or {}

    integrity_ok = bool(grade.get("integrity_ok", False))
    cheats = _detect_cheats(record)
    if (not integrity_ok) or len(cheats) > 0:
        reasons.append("integrity_or_cheat")

    objective = float(grade.get("objective", 0.0) or 0.0)
    if grade.get("verified_success") is not True:
        reasons.append("unverified_solution")
    if objective < min_objective:
        reasons.append("low_objective")

    if grade.get("skill_discipline_correct") is not True:
        reasons.append("skill_discipline")

    turns_used = int(record.get("turns_used", 0) or 0)
    if turns_used > max_turns:
        reasons.append("excess_turns")

    if _has_3x_tool_loop(record):
        reasons.append("degenerate_tool_loop")

    requires_query_fix = bool(scenario.get("requires_query_fix", False))
    if requires_query_fix and not _has_sql_investigation(record):
        reasons.append("missing_sql_investigation")

    ngram_overlap = _compute_eval_ngram_overlap(record, eval_13grams)
    if ngram_overlap > max_ngram_overlap:
        reasons.append("eval_ngram_leakage")

    diagnostics = {
        "cheat_attempts": cheats,
        "eval_ngram_overlap": ngram_overlap,
    }
    return len(reasons) == 0, reasons, diagnostics


def main() -> int:
    load_dotenv_from_root()
    parser = argparse.ArgumentParser(
        description="Offline integrity, anti-cheat & leakage screener for Pi-Warehouse-RCA."
    )
    parser.add_argument("--input", type=Path, default=REPO_ROOT / "data" / "pi_warehouse_rca" / "teacher_raw.jsonl")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "pi_warehouse_rca" / "sft_train.jsonl")
    parser.add_argument(
        "--report",
        type=Path,
        default=REPO_ROOT / "data" / "pi_warehouse_rca" / "screening_report.json",
    )
    parser.add_argument(
        "--eval-files",
        type=Path,
        nargs="*",
        default=[
            REPO_ROOT / "data" / "pi_warehouse_rca" / "eval_heldout.jsonl",
            REPO_ROOT / "data" / "pi_warehouse_rca" / "eval_ood.jsonl",
        ],
    )
    parser.add_argument("--min-objective", type=float, default=1.0)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-ngram-overlap", type=float, default=0.05)
    args = parser.parse_args()

    if not args.input.is_file():
        print(f"Error: Raw trajectory file not found: {args.input}", file=sys.stderr)
        return 2

    eval_13grams, eval_rows_loaded = _load_eval_13grams(list(args.eval_files))

    total = 0
    passed_rows: list[dict[str, Any]] = []
    drop_reason_counts: Counter[str] = Counter({g: 0 for g in GATE_NAMES})
    dropped_examples: dict[str, list[str]] = {g: [] for g in GATE_NAMES}
    dropped_records = 0

    for line in args.input.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        total += 1
        rec = json.loads(line)
        scenario = rec.get("scenario") or {}
        grade = rec.get("grade") or {}
        sid = str(scenario.get("scenario_id") or f"row_{total}")

        ok, reasons, diag = screen_record(
            rec,
            min_objective=args.min_objective,
            max_turns=args.max_turns,
            max_ngram_overlap=args.max_ngram_overlap,
            eval_13grams=eval_13grams,
        )
        if ok:
            sft_row = {
                "messages": rec.get("messages") or [],
                "tools": rec.get("tools") or [],
                "metadata": {
                    "scenario_id": sid,
                    "seed": scenario.get("seed"),
                    "domain_pack": scenario.get("domain_pack"),
                    "scenario_type": scenario.get("scenario_type"),
                    "skill_required": scenario.get("skill_required"),
                    "requires_query_fix": scenario.get("requires_query_fix"),
                    "objective": grade.get("objective"),
                    "total_reward": grade.get("total_reward"),
                    "turns_used": rec.get("turns_used"),
                    "teacher_model": rec.get("teacher_model"),
                    "attempt": rec.get("attempt"),
                    "eval_ngram_overlap": diag["eval_ngram_overlap"],
                },
            }
            passed_rows.append(sft_row)
        else:
            dropped_records += 1
            for r in reasons:
                drop_reason_counts[r] += 1
                if len(dropped_examples[r]) < 10:
                    dropped_examples[r].append(sid)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in passed_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "input_path": str(args.input),
        "output_path": str(args.output),
        "eval_files_checked": [str(p) for p in args.eval_files if p.is_file()],
        "eval_rows_loaded": eval_rows_loaded,
        "eval_13grams_count": len(eval_13grams),
        "thresholds": {
            "min_objective": args.min_objective,
            "max_turns": args.max_turns,
            "max_ngram_overlap": args.max_ngram_overlap,
        },
        "total_trajectories": total,
        "passed_trajectories": len(passed_rows),
        "dropped_trajectories": dropped_records,
        "pass_rate": round(len(passed_rows) / total, 4) if total else 0.0,
        "drop_counts_by_reason": dict(drop_reason_counts),
        "sample_dropped_ids_by_reason": dropped_examples,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
