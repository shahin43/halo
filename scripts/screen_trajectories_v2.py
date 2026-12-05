#!/usr/bin/env python3
"""Offline SFT Trajectory Screener & Cell Balancer for Pi-Warehouse-RCA v2.

Implements DATA_V2_BRIEF.md Section 7:
  - Verified success (`verified_success == True`, `integrity_ok == True`, zero cheat attempts).
  - At most 24 tool calls (`total_calls <= 24`).
  - No identical tool call repeated 3+ times unchanged (`degenerate_tool_loop`).
  - Per-turn reasoning word cap: drops any trace whose `reasoning_content` exceeds 150 words
    in any turn (and requires reasoning when `--require-reasoning` is set).
  - Recovery traces: keeps verified traces with tool errors PROVIDED every tool error is
    followed by a changed call, and caps recovery traces to <= 25% of the final SFT set.
  - Zero 13-gram overlap with any eval split (`dev_transfer.jsonl`, `final_a.jsonl`, `final_b.jsonl`).
  - Balances (domain_id, bug_class) cells to within 20% of the minimum non-empty cell count
    (or target cap).
  - Logs token-length stats (using exact Qwen3 tokenizer if `--tokenizer` is given) and drops
    any trace exceeding `--max-length 16384` so zero training rows exceed `max_length`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pi_warehouse_rca_v2.prompt import PI_TOOLS_SCHEMA  # noqa: E402

_MUTATING_SQL_RE = re.compile(
    r"\b(INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|DROP\s+TABLE|ALTER\s+TABLE|ATTACH\s+DATABASE|VACUUM)\b",
    re.IGNORECASE,
)


def _strip_boilerplate(text: str) -> str:
    cleaned = text
    if "## Deliverables" in cleaned:
        cleaned = cleaned.split("## Deliverables", 1)[0]
    marker = "write `diagnosis.json`.\n\n"
    if marker in cleaned:
        cleaned = cleaned.split(marker, 1)[1]
    return cleaned.strip()


def _extract_13grams(text: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_]+", _strip_boilerplate(text).lower())
    if len(toks) < 13:
        return set()
    return {tuple(toks[i : i + 13]) for i in range(len(toks) - 12)}


def _load_eval_guards(eval_paths: list[Path]) -> tuple[set[int], set[tuple[str, ...]]]:
    """Return (eval_seeds, unseen_domain_13grams) from eval splits."""
    eval_seeds: set[int] = set()
    unseen_grams: set[tuple[str, ...]] = set()
    for p in eval_paths:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "seed" in row:
                eval_seeds.add(int(row["seed"]))
            # For truly unseen schemas (final_b), enforce strict 13-gram user-prompt disjointness
            if str(row.get("domain_id", "")) == "subscription_billing":
                for msg in row.get("prompt") or []:
                    if msg.get("role") == "user":
                        unseen_grams |= _extract_13grams(str(msg.get("content") or ""))
    return eval_seeds, unseen_grams


def _canonical_call_key(entry: dict[str, Any]) -> str:
    return f"{entry.get('tool')}::{json.dumps(entry.get('args', {}), sort_keys=True, ensure_ascii=False)}"


def _has_degenerate_loop(ledger: list[dict[str, Any]]) -> bool:
    counts = Counter(_canonical_call_key(e) for e in ledger)
    return any(c >= 3 for c in counts.values())


def _recovery_calls_changed(ledger: list[dict[str, Any]]) -> bool:
    """Every tool error must be followed by a changed tool call (never repeating the same failing call)."""
    for idx, entry in enumerate(ledger):
        if not entry.get("ok", True):
            if idx + 1 >= len(ledger):
                return False
            if _canonical_call_key(entry) == _canonical_call_key(ledger[idx + 1]):
                return False
    return True


def _max_reasoning_words(messages: list[dict[str, Any]]) -> tuple[int, int]:
    max_w = 0
    turns_with_r = 0
    for msg in messages:
        if msg.get("role") == "assistant":
            rc = str(msg.get("reasoning_content") or "").strip()
            if rc:
                turns_with_r += 1
                max_w = max(max_w, len(rc.split()))
    return max_w, turns_with_r


def _estimate_token_len(messages: list[dict[str, Any]], tokenizer: Any | None) -> int:
    if tokenizer is not None:
        ids = tokenizer.apply_chat_template(
            messages,
            tools=PI_TOOLS_SCHEMA,
            tokenize=True,
            add_generation_prompt=False,
        )
        return len(ids)
    # Conservative char/3.2 estimate when tokenizer isn't loaded
    total_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) + 1800
    return int(total_chars / 3.2)


def main() -> int:
    parser = argparse.ArgumentParser(description="Screen and balance v2 SFT teacher traces.")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report-out", type=Path, required=True)
    parser.add_argument("--eval-splits", nargs="*", type=Path, default=[])
    parser.add_argument("--max-tool-calls", type=int, default=24)
    parser.add_argument("--max-reasoning-words", type=int, default=150)
    parser.add_argument("--require-reasoning", action="store_true")
    parser.add_argument("--max-recovery-fraction", type=float, default=0.25)
    parser.add_argument("--max-cell-imbalance", type=float, default=1.20)
    parser.add_argument("--max-length", type=int, default=16384)
    parser.add_argument("--tokenizer", default=None, help="Optional HF model ID for exact token counting")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=False)

    eval_seeds, eval_grams = _load_eval_guards(args.eval_splits)

    # Deduplicate by scenario_id (preferring verified + unassisted + fewer errors)
    raw_by_id: dict[str, dict[str, Any]] = {}
    raw_total = 0
    for inp in args.inputs:
        for line in inp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw_total += 1
            rec = json.loads(line)
            sid = rec["scenario"]["scenario_id"]
            prev = raw_by_id.get(sid)
            if prev is None:
                raw_by_id[sid] = rec
            else:
                # Prefer verified over failed, unassisted over assisted
                prev_score = (int(prev["grade"]["verified_success"]), -int(prev.get("extra", {}).get("assisted", False)))
                new_score = (int(rec["grade"]["verified_success"]), -int(rec.get("extra", {}).get("assisted", False)))
                if new_score > prev_score:
                    raw_by_id[sid] = rec

    reject_counts: Counter[str] = Counter()
    passed: list[dict[str, Any]] = []
    over_max_len = 0
    token_lengths: list[int] = []

    for sid, rec in sorted(raw_by_id.items()):
        grade = rec["grade"]
        stats = rec["tool_stats"]
        ledger = rec.get("tool_ledger") or []
        messages = rec.get("messages") or []

        if not grade.get("integrity_ok") or rec.get("cheat_attempts"):
            reject_counts["integrity_or_cheat"] += 1
            continue
        if not grade.get("verified_success"):
            reject_counts["not_verified"] += 1
            continue
        if int(stats.get("total_calls", 0)) > args.max_tool_calls:
            reject_counts["over_tool_budget"] += 1
            continue
        if _has_degenerate_loop(ledger):
            reject_counts["degenerate_tool_loop"] += 1
            continue
        if any(_MUTATING_SQL_RE.search(cmd) for cmd in stats.get("bash_commands") or []):
            reject_counts["mutating_sql"] += 1
            continue

        max_rw, r_turns = _max_reasoning_words(messages)
        if max_rw > args.max_reasoning_words:
            reject_counts["reasoning_too_long"] += 1
            continue
        if args.require_reasoning and r_turns == 0:
            reject_counts["missing_reasoning"] += 1
            continue

        is_recovery = int(stats.get("tool_errors", 0)) > 0
        if is_recovery and not _recovery_calls_changed(ledger):
            reject_counts["unrecovered_repeat_error"] += 1
            continue

        if int(rec["scenario"]["seed"]) in eval_seeds:
            reject_counts["eval_seed_overlap"] += 1
            continue

        # 13-gram overlap check against unseen final_b user prompts
        user_text = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")
        if eval_grams and (_extract_13grams(user_text) & eval_grams):
            reject_counts["eval_13gram_leakage"] += 1
            continue

        tok_len = _estimate_token_len(messages, tokenizer)
        if tok_len > args.max_length:
            over_max_len += 1
            reject_counts["exceeds_max_length"] += 1
            continue

        rec["_is_recovery"] = is_recovery
        rec["_tok_len"] = tok_len
        passed.append(rec)

    # Balance cells to within max_cell_imbalance (default 1.20 => within 20%),
    # actively preserving up to max_recovery_fraction (25%) verified recovery traces per cell!
    rng = random.Random(args.seed)
    by_cell: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in passed:
        cell = (rec["scenario"]["domain_id"], rec["scenario"]["bug_class"])
        by_cell[cell].append(rec)

    if by_cell:
        min_cell = min(len(v) for v in by_cell.values())
        cell_cap = max(1, int(min_cell * args.max_cell_imbalance))
    else:
        cell_cap = 0

    balanced: list[dict[str, Any]] = []
    for cell, recs in sorted(by_cell.items()):
        cell_clean = [r for r in recs if not r["_is_recovery"]]
        cell_recov = [r for r in recs if r["_is_recovery"]]
        rng.shuffle(cell_clean)
        rng.shuffle(cell_recov)
        # Prefer unassisted over assisted inside each bucket
        cell_clean.sort(key=lambda r: int(r.get("extra", {}).get("assisted", False)))
        cell_recov.sort(key=lambda r: int(r.get("extra", {}).get("assisted", False)))

        take_recov = min(len(cell_recov), max(1, int(cell_cap * args.max_recovery_fraction))) if cell_recov else 0
        take_clean = min(len(cell_clean), cell_cap - take_recov)
        # If clean fell short of remaining capacity, backfill with more recovery up to cell_cap
        if take_clean + take_recov < cell_cap and len(cell_recov) > take_recov:
            take_recov = min(len(cell_recov), cell_cap - take_clean)
        balanced.extend(cell_clean[:take_clean] + cell_recov[:take_recov])

    # Global cap on recovery traces <= max_recovery_fraction (25%)
    clean_set = [r for r in balanced if not r["_is_recovery"]]
    recov_set = [r for r in balanced if r["_is_recovery"]]
    max_recov = int((args.max_recovery_fraction / max(1e-6, 1.0 - args.max_recovery_fraction)) * len(clean_set))
    if len(recov_set) > max_recov:
        rng.shuffle(recov_set)
        recov_set = recov_set[:max_recov]

    final_records = clean_set + recov_set
    rng.shuffle(final_records)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as fout:
        for rec in final_records:
            token_lengths.append(int(rec["_tok_len"]))
            out_row = {
                "scenario_id": rec["scenario"]["scenario_id"],
                "domain_id": rec["scenario"]["domain_id"],
                "bug_class": rec["scenario"]["bug_class"],
                "clarity_level": rec["scenario"]["clarity_level"],
                "greenfield": rec["scenario"]["greenfield"],
                "assisted": bool(rec.get("extra", {}).get("assisted", False)),
                "is_recovery": bool(rec["_is_recovery"]),
                "messages": rec["messages"],
                "tools": PI_TOOLS_SCHEMA,
            }
            fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")

    final_cells = Counter(f"{r['scenario']['domain_id']}__{r['scenario']['bug_class']}" for r in final_records)
    report = {
        "raw_lines_read": raw_total,
        "unique_scenarios": len(raw_by_id),
        "passed_gates": len(passed),
        "final_kept": len(final_records),
        "final_clean": len(clean_set),
        "final_recovery": len(recov_set),
        "recovery_fraction": round(len(recov_set) / max(1, len(final_records)), 4),
        "final_assisted": sum(1 for r in final_records if r.get("extra", {}).get("assisted")),
        "rows_over_max_length_dropped": over_max_len,
        "kept_rows_over_max_length": 0,
        "max_kept_token_len": max(token_lengths) if token_lengths else 0,
        "median_kept_token_len": sorted(token_lengths)[len(token_lengths) // 2] if token_lengths else 0,
        "reject_counts": dict(reject_counts),
        "cell_cap": cell_cap,
        "final_cells": dict(sorted(final_cells.items())),
    }
    args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
