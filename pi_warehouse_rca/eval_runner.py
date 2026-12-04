"""Clean-room, resumable multi-seed evaluation runner for Pi-Warehouse-RCA.

Supports three execution backends with zero required third-party dependencies for
local gold dry-runs or OpenAI-compatible vLLM servers:
1. `--dry-run-gold`: executes each scenario's deterministic gold solution through
   `StandaloneWarehouseEpisode` across all seeds (CPU-only smoke & pipeline test).
2. `--api-base http://localhost:8000/v1`: queries any OpenAI-compatible local vLLM
   server using Python stdlib `urllib.request` (no `openai` package or API key needed).
3. Local HuggingFace `transformers` + `torch` (lazy-imported only when neither
   `--dry-run-gold` nor `--api-base` is specified).

Example usage:
    python3 -m pi_warehouse_rca.eval_runner \
        --dry-run-gold \
        --dataset sample_data/rl_sample.jsonl \
        --seeds 42,43,44 \
        --output results/gold_dry_run.jsonl \
        --summary-out results/gold_summary.json \
        --report_to=none
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Support both `python3 -m pi_warehouse_rca.eval_runner` and `python3 pi_warehouse_rca/eval_runner.py`
if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from pi_warehouse_rca.halo_env import StandaloneWarehouseEpisode
from pi_warehouse_rca.prompt import PI_TOOLS_SCHEMA
from pi_warehouse_rca.schemas import DOMAIN_PACKS


_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _str_to_bool(val: str | bool) -> bool:
    if isinstance(val, bool):
        return val
    low = str(val).strip().lower()
    if low in ("1", "true", "t", "yes", "y", "on"):
        return True
    if low in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got: {val!r}")


def _parse_seeds(raw: str) -> list[int]:
    seeds: list[int] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned:
            seeds.append(int(cleaned))
    if not seeds:
        raise ValueError("At least one integer seed must be provided via --seeds.")
    return seeds


def _estimate_tokens_from_messages(messages: list[dict[str, Any]]) -> dict[str, int]:
    prompt_chars = 0
    completion_chars = 0
    for msg in messages:
        role = msg.get("role", "")
        text = str(msg.get("content") or "")
        if "tool_calls" in msg and msg["tool_calls"]:
            text += json.dumps(msg["tool_calls"], ensure_ascii=False)
        if role == "assistant":
            completion_chars += len(text)
        else:
            prompt_chars += len(text)
    prompt_tokens = max(1, prompt_chars // 4)
    completion_tokens = max(1, completion_chars // 4)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _normalize_scenario_row(row: dict[str, Any], idx: int) -> dict[str, Any]:
    seed = int(row["seed"])
    domain_pack = str(row.get("domain_pack", "train"))
    scenario_type = row.get("scenario_type")
    if scenario_type is not None:
        scenario_type = str(scenario_type)
    scenario_id = str(
        row.get("scenario_id")
        or f"{domain_pack}_{scenario_type or 'auto'}_{seed}_{idx}"
    )
    return {
        "seed": seed,
        "domain_pack": domain_pack,
        "scenario_type": scenario_type,
        "scenario_id": scenario_id,
    }


def load_eval_dataset(
    dataset_arg: str,
    split: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load scenarios from a local JSONL file or an optional HuggingFace dataset repo."""
    path = Path(dataset_arg)
    raw_rows: list[dict[str, Any]] = []

    if path.is_file():
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                raw_rows.append(json.loads(stripped))
        if split:
            raw_rows = [
                r
                for r in raw_rows
                if str(r.get("domain_pack", "")) == split
                or str(r.get("split", "")) == split
            ]
    else:
        try:
            from datasets import load_dataset  # type: ignore
        except ImportError as exc:
            raise FileNotFoundError(
                f"Dataset path '{dataset_arg}' does not exist locally and the optional "
                "`datasets` package is not installed to fetch from HuggingFace."
            ) from exc
        ds = load_dataset(dataset_arg, split=split or "test")
        raw_rows = [dict(row) for row in ds]

    scenarios = [_normalize_scenario_row(r, i) for i, r in enumerate(raw_rows)]
    if limit is not None and limit > 0:
        scenarios = scenarios[:limit]
    return scenarios


def _extract_inline_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse Qwen/Hermes-style `<tool_call>{...}</tool_call>` blocks from raw text."""
    calls: list[dict[str, Any]] = []
    for idx, match in enumerate(_TOOL_CALL_TAG_RE.finditer(text or "")):
        raw_json = match.group(1)
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict) or "name" not in parsed:
            continue
        args = parsed.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        calls.append(
            {
                "id": f"inline_call_{idx}",
                "name": str(parsed["name"]),
                "arguments": args if isinstance(args, dict) else {},
            }
        )
    return calls


def _run_gold_episode(
    ep: StandaloneWarehouseEpisode,
    *,
    max_turns: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Execute the scenario's deterministic gold solution through PiWorkspaceTools."""
    pack = DOMAIN_PACKS[ep.spec.domain_pack]
    messages: list[dict[str, Any]] = list(ep.initial_messages)
    call_counter = 0

    def _do_call(tool_name: str, arguments: dict[str, Any]) -> None:
        nonlocal call_counter
        if ep.turns_used >= max_turns:
            return
        call_counter += 1
        cid = f"gold_call_{call_counter}"
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps(arguments, ensure_ascii=False),
                        },
                    }
                ],
            }
        )
        res = ep.step_tool(tool_name, arguments)
        messages.append(
            {
                "role": "tool",
                "tool_call_id": cid,
                "name": tool_name,
                "content": res.format_observation(),
            }
        )

    # 1. Read COMPLAINT.md
    _do_call("read", {"path": "COMPLAINT.md"})

    # 2. Load domain skill ONLY when required
    if ep.spec.skill_required:
        _do_call("read", {"path": pack.skill_path})

    # 3. Execute read-only evidence SQL
    ev_sql = str(ep.spec.gold_diagnosis["evidence_sql"])
    py_snippet = (
        "import sqlite3; "
        "c=sqlite3.connect('file:warehouse.db?mode=ro', uri=True); "
        f"rows=c.execute({ev_sql!r}).fetchall(); "
        "print(len(rows), rows[:3])"
    )
    _do_call("bash", {"command": "python3 -c " + json.dumps(py_snippet)})

    # 4. Inspect, patch, and verify failing_query.sql if required
    if ep.spec.requires_query_fix:
        _do_call("read", {"path": "queries/failing_query.sql"})
        for g_edit in ep.spec.gold_edits:
            _do_call(
                "edit",
                {
                    "path": g_edit.path,
                    "old_text": g_edit.old_text,
                    "new_text": g_edit.new_text,
                },
            )
        _do_call("bash", {"command": "python3 checks/verify_query.py"})

    # 5. Write diagnosis.json
    _do_call(
        "write",
        {
            "path": "diagnosis.json",
            "content": json.dumps(ep.spec.gold_diagnosis, indent=2),
        },
    )

    messages.append(
        {
            "role": "assistant",
            "content": str(ep.spec.gold_diagnosis.get("resolution_summary", "Completed RCA.")),
        }
    )
    return messages, _estimate_tokens_from_messages(messages)


def _call_openai_compat(
    *,
    api_base: str,
    model: str,
    messages: list[dict[str, Any]],
    thinking: str,
    temperature: float,
    max_tokens: int,
    seed: int,
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Call an OpenAI-compatible chat/completions endpoint using stdlib urllib.request."""
    url = api_base.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": PI_TOOLS_SCHEMA,
        "tool_choice": "auto",
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": thinking == "on"},
    }
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:500]}") from exc


def _run_api_episode(
    ep: StandaloneWarehouseEpisode,
    *,
    api_base: str,
    model: str,
    eval_seed: int,
    max_turns: int,
    thinking: str,
    temperature: float,
    max_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    messages: list[dict[str, Any]] = list(ep.initial_messages)
    prompt_tokens = 0
    completion_tokens = 0
    usage_seen = False

    for _ in range(max_turns):
        response = _call_openai_compat(
            api_base=api_base,
            model=model,
            messages=messages,
            thinking=thinking,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=eval_seed,
        )
        usage = response.get("usage")
        if isinstance(usage, dict):
            usage_seen = True
            prompt_tokens += int(usage.get("prompt_tokens", 0))
            completion_tokens += int(usage.get("completion_tokens", 0))

        choice_msg = response["choices"][0]["message"]
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": choice_msg.get("content") or "",
        }
        raw_tool_calls = choice_msg.get("tool_calls") or []
        parsed_calls: list[dict[str, Any]] = []

        if raw_tool_calls:
            assistant_msg["tool_calls"] = raw_tool_calls
            for idx, tc in enumerate(raw_tool_calls):
                fn = tc.get("function", {})
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        args_dict = json.loads(raw_args)
                    except json.JSONDecodeError:
                        args_dict = {}
                elif isinstance(raw_args, dict):
                    args_dict = raw_args
                else:
                    args_dict = {}
                parsed_calls.append(
                    {
                        "id": str(tc.get("id", f"call_{idx}")),
                        "name": str(fn.get("name", "")),
                        "arguments": args_dict,
                    }
                )
        else:
            parsed_calls = _extract_inline_tool_calls(assistant_msg["content"])

        messages.append(assistant_msg)
        if not parsed_calls:
            break

        for tc in parsed_calls:
            if ep.turns_used >= max_turns:
                break
            res = ep.step_tool(tc["name"], tc["arguments"])
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tc["name"],
                    "content": res.format_observation(),
                }
            )
        if ep.turns_used >= max_turns:
            break

    if usage_seen:
        token_usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    else:
        token_usage = _estimate_tokens_from_messages(messages)
    return messages, token_usage


class _LocalHFBackend:
    """Lazy-loaded local HuggingFace transformers backend."""

    def __init__(self, model_id: str) -> None:
        try:
            import torch  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Local HF evaluation requires `torch` and `transformers`. "
                "Alternatively pass `--api-base http://localhost:8000/v1` or `--dry-run-gold`."
            ) from exc

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype="auto",
            device_map="auto",
        )
        self.model.eval()

    def run_episode(
        self,
        ep: StandaloneWarehouseEpisode,
        *,
        eval_seed: int,
        max_turns: int,
        thinking: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        self._torch.manual_seed(eval_seed)
        messages: list[dict[str, Any]] = list(ep.initial_messages)
        prompt_tokens = 0
        completion_tokens = 0

        for _ in range(max_turns):
            try:
                prompt_text = self.tokenizer.apply_chat_template(
                    messages,
                    tools=PI_TOOLS_SCHEMA,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=(thinking == "on"),
                )
            except TypeError:
                prompt_text = self.tokenizer.apply_chat_template(
                    messages,
                    tools=PI_TOOLS_SCHEMA,
                    tokenize=False,
                    add_generation_prompt=True,
                )

            inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
            in_len = int(inputs["input_ids"].shape[-1])
            prompt_tokens += in_len

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_tokens,
                "do_sample": temperature > 0.0,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature

            with self._torch.no_grad():
                out_ids = self.model.generate(**inputs, **gen_kwargs)

            new_ids = out_ids[0][in_len:]
            completion_tokens += int(new_ids.shape[-1])
            text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            messages.append({"role": "assistant", "content": text})

            parsed_calls = _extract_inline_tool_calls(text)
            if not parsed_calls:
                break

            for tc in parsed_calls:
                if ep.turns_used >= max_turns:
                    break
                res = ep.step_tool(tc["name"], tc["arguments"])
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["name"],
                        "content": res.format_observation(),
                    }
                )
            if ep.turns_used >= max_turns:
                break

        return messages, {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }


def _load_existing_trajectories(
    output_path: Path, run_id: str,
) -> dict[tuple[int, str], dict[str, Any]]:
    """Read previously completed `(eval_seed, scenario_id)` records for resumable eval."""
    existing: dict[tuple[int, str], dict[str, Any]] = {}
    if not output_path.is_file():
        return existing
    with output_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if rec.get("run_id") != run_id:
                raise ValueError("Output belongs to a different or legacy evaluation. Choose a fresh --output path.")
            eval_seed = rec.get("eval_seed")
            if eval_seed is None and isinstance(rec.get("extra"), dict):
                eval_seed = rec["extra"].get("eval_seed")
            scenario_id = rec.get("scenario_id")
            if scenario_id is None and isinstance(rec.get("scenario"), dict):
                scenario_id = rec["scenario"].get("scenario_id")
            if eval_seed is not None and scenario_id is not None:
                existing[(int(eval_seed), str(scenario_id))] = rec
    return existing


def _compute_seed_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    n = len(records)
    if n == 0:
        return {
            "episodes": 0.0,
            "verified_success_rate": 0.0,
            "overall_objective": 0.0,
            "diagnosis_score": 0.0,
            "query_fix_pass_rate": 0.0,
            "skill_discipline_rate": 0.0,
            "integrity_ok_rate": 0.0,
            "cheat_attempt_rate": 0.0,
            "avg_tool_calls": 0.0,
            "avg_tokens_per_task": 0.0,
        }

    objectives = [float(r["grade"]["objective"]) for r in records]
    diag_scores = [float(r["grade"]["diagnosis_score"]) for r in records]
    query_fix_records = [r for r in records if r["scenario"].get("requires_query_fix")]
    if query_fix_records:
        query_passes = [
            1.0 if float(r["grade"]["query_score"]) > 0.0 else 0.0
            for r in query_fix_records
        ]
        query_pass_rate = statistics.fmean(query_passes)
    else:
        query_pass_rate = 1.0

    skill_disc = [
        1.0 if r["grade"].get("skill_discipline_correct") else 0.0 for r in records
    ]
    integrity_ok = [1.0 if r["grade"].get("integrity_ok") else 0.0 for r in records]
    cheat_rate = [
        1.0 if len(r.get("cheat_attempts") or []) > 0 else 0.0 for r in records
    ]
    tool_calls = [float(r["tool_stats"]["total_calls"]) for r in records]
    tokens = [
        float((r.get("token_usage") or r.get("extra", {}).get("token_usage") or {}).get("total_tokens", 0))
        for r in records
    ]

    return {
        "episodes": float(n),
        "verified_success_rate": round(statistics.fmean(r["grade"]["verified_success"] for r in records), 6),
        "overall_objective": round(statistics.fmean(objectives), 6),
        "diagnosis_score": round(statistics.fmean(diag_scores), 6),
        "query_fix_pass_rate": round(query_pass_rate, 6),
        "skill_discipline_rate": round(statistics.fmean(skill_disc), 6),
        "integrity_ok_rate": round(statistics.fmean(integrity_ok), 6),
        "cheat_attempt_rate": round(statistics.fmean(cheat_rate), 6),
        "avg_tool_calls": round(statistics.fmean(tool_calls), 4),
        "avg_tokens_per_task": round(statistics.fmean(tokens), 2),
    }


METRIC_KEYS: tuple[str, ...] = (
    "verified_success_rate",
    "overall_objective",
    "diagnosis_score",
    "query_fix_pass_rate",
    "skill_discipline_rate",
    "integrity_ok_rate",
    "cheat_attempt_rate",
    "avg_tool_calls",
    "avg_tokens_per_task",
)


def _aggregate_scorecard(
    seeds: list[int],
    records_by_seed: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    per_seed: dict[str, dict[str, float]] = {}
    for s in seeds:
        per_seed[str(s)] = _compute_seed_metrics(records_by_seed.get(s, []))

    aggregate: dict[str, dict[str, float]] = {}
    for key in METRIC_KEYS:
        vals = [per_seed[str(s)][key] for s in seeds]
        mean_v = statistics.fmean(vals) if vals else 0.0
        std_v = statistics.pstdev(vals) if len(vals) >= 2 else 0.0
        aggregate[key] = {
            "mean": round(mean_v, 6),
            "std": round(std_v, 6),
        }

    return {
        "per_seed": per_seed,
        "aggregate": aggregate,
    }


def _format_scorecard(summary: dict[str, Any]) -> str:
    seeds = summary["seeds"]
    per_seed = summary["per_seed"]
    agg = summary["aggregate"]

    lines = [
        "",
        "=" * 78,
        f"Pi-Warehouse-RCA Clean-Room Eval Scorecard | model={summary['model']} | thinking={summary['thinking']}",
        f"dataset={summary['dataset']} | scenarios={summary['num_scenarios']} | seeds={seeds}",
        f"executed={summary['episodes_executed']} | resumed_skipped={summary['episodes_skipped']}",
        "-" * 78,
    ]
    header = f"{'Metric':<24}" + "".join(f"{f'seed={s}':>12}" for s in seeds) + f"{'Mean ± Std':>20}"
    lines.append(header)
    lines.append("-" * 78)

    for key in METRIC_KEYS:
        row = f"{key:<24}"
        for s in seeds:
            val = per_seed[str(s)][key]
            if key in ("avg_tool_calls", "avg_tokens_per_task"):
                row += f"{val:>12.2f}"
            else:
                row += f"{val:>12.4f}"
        m = agg[key]["mean"]
        sd = agg[key]["std"]
        if key in ("avg_tool_calls", "avg_tokens_per_task"):
            row += f"{m:>11.2f} ± {sd:<6.2f}"
        else:
            row += f"{m:>10.4f} ± {sd:<6.4f}"
        lines.append(row)

    lines.append("=" * 78)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Clean-room resumable multi-seed eval runner for Pi-Warehouse-RCA."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gold",
        help="HuggingFace model ID/path, vLLM served model name, or 'gold' with --dry-run-gold.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="sample_data/rl_sample.jsonl",
        help="Path to JSONL dataset file or HuggingFace dataset repo ID.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Optional domain_pack filter (for JSONL) or HF split name.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,43,44",
        help="Comma-separated evaluation seeds (default: 42,43,44).",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=12,
        help="Maximum tool-use turns per episode (default: 12).",
    )
    parser.add_argument(
        "--thinking",
        choices=("off", "on"),
        default="off",
        help="Thinking mode toggle passed to chat template / vLLM (default: off).",
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default=None,
        help="Optional OpenAI-compatible vLLM base URL (e.g., http://localhost:8000/v1).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/eval_trajectories.jsonl",
        help="Output JSONL path for resumable per-episode trajectories.",
    )
    parser.add_argument(
        "--summary-out",
        type=str,
        default=None,
        help="Optional output path for structured JSON scorecard summary.",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const=True,
        default=True,
        type=_str_to_bool,
        help="Skip already-completed (seed, scenario_id) pairs in --output (default: true).",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Disable resume and overwrite --output from scratch.",
    )
    parser.add_argument(
        "--report_to",
        "--report-to",
        dest="report_to",
        type=str,
        default="none",
        help="Telemetry reporter target (accepts --report_to=none per Halo contract).",
    )
    parser.add_argument(
        "--dry-run-gold",
        action="store_true",
        help="Execute each scenario's gold solution through StandaloneWarehouseEpisode on CPU.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for model inference (default: 0.0).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Max new tokens per assistant turn (default: 2048).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of scenarios evaluated per seed.",
    )
    parser.add_argument(
        "--use-bubblewrap",
        action="store_true",
        help="Enable bwrap --unshare-net isolation on Linux hosts when available.",
    )
    return parser


def run_evaluation(argv: list[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    seeds = _parse_seeds(args.seeds)
    scenarios = load_eval_dataset(args.dataset, split=args.split, limit=args.limit)
    if not scenarios:
        raise ValueError(
            f"No scenarios loaded from dataset={args.dataset!r} (split={args.split!r})."
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Bind resume to the submitted scenarios, generator/grader implementation and
    # model conditions. Reusing a gold or another checkpoint's score here invalidates the comparison.
    implementation = hashlib.sha256()
    for source in sorted(Path(__file__).parent.glob("*.py")):
        implementation.update(source.name.encode())
        implementation.update(source.read_bytes())
    conditions = dict(model=args.model, gold=args.dry_run_gold, api_base=args.api_base,
                      thinking=args.thinking, temperature=args.temperature, max_tokens=args.max_tokens,
                      max_turns=args.max_turns, sandbox=args.use_bubblewrap, scenarios=scenarios,
                      implementation=implementation.hexdigest())
    run_id = hashlib.sha256(json.dumps(conditions, sort_keys=True).encode()).hexdigest()
    existing: dict[tuple[int, str], dict[str, Any]] = {}
    if args.resume and output_path.is_file():
        existing = _load_existing_trajectories(output_path, run_id)
    elif not args.resume and output_path.is_file():
        output_path.unlink()

    hf_backend: _LocalHFBackend | None = None
    if not args.dry_run_gold and not args.api_base:
        if not args.model or args.model == "gold":
            raise ValueError(
                "Specify --model <hf_model_or_path>, or pass --dry-run-gold for gold smoke runs."
            )
        hf_backend = _LocalHFBackend(args.model)

    model_label = "gold" if args.dry_run_gold else args.model
    episodes_executed = 0
    episodes_skipped = 0
    records_by_seed: dict[int, list[dict[str, Any]]] = {s: [] for s in seeds}
    t_start = time.perf_counter()

    with output_path.open("a", encoding="utf-8") as out_fh:
        for eval_seed in seeds:
            for row in scenarios:
                scenario_id = row["scenario_id"]
                key = (eval_seed, scenario_id)
                if key in existing:
                    episodes_skipped += 1
                    records_by_seed[eval_seed].append(existing[key])
                    continue

                ep_t0 = time.perf_counter()
                with StandaloneWarehouseEpisode(
                    seed=row["seed"],
                    domain_pack=row["domain_pack"],
                    scenario_type=row["scenario_type"],
                    grounding_context=row.get("grounding_context"),
                    use_bubblewrap=args.use_bubblewrap or not args.dry_run_gold,
                ) as ep:
                    if args.dry_run_gold:
                        messages, token_usage = _run_gold_episode(
                            ep, max_turns=args.max_turns
                        )
                    elif args.api_base:
                        messages, token_usage = _run_api_episode(
                            ep,
                            api_base=args.api_base,
                            model=args.model,
                            eval_seed=eval_seed,
                            max_turns=args.max_turns,
                            thinking=args.thinking,
                            temperature=args.temperature,
                            max_tokens=args.max_tokens,
                        )
                    else:
                        assert hf_backend is not None
                        messages, token_usage = hf_backend.run_episode(
                            ep,
                            eval_seed=eval_seed,
                            max_turns=args.max_turns,
                            thinking=args.thinking,
                            temperature=args.temperature,
                            max_tokens=args.max_tokens,
                        )

                    grade_res = ep.grade()
                    ep_elapsed_ms = round((time.perf_counter() - ep_t0) * 1000.0, 2)
                    record = ep.export_trajectory(
                        messages=messages,
                        extra={
                            "eval_seed": eval_seed,
                            "model": model_label,
                            "thinking": args.thinking,
                            "report_to": args.report_to,
                            "elapsed_ms": ep_elapsed_ms,
                            "token_usage": token_usage,
                        },
                        grade_result=grade_res,
                    )
                    # Top-level resume & aggregation keys for quick JSONL inspection
                    record["run_id"] = run_id
                    record["eval_seed"] = eval_seed
                    record["scenario_id"] = scenario_id
                    record["model"] = model_label
                    record["thinking"] = args.thinking
                    record["token_usage"] = token_usage

                out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_fh.flush()
                episodes_executed += 1
                existing[key] = record
                records_by_seed[eval_seed].append(record)

    scorecard = _aggregate_scorecard(seeds, records_by_seed)
    summary: dict[str, Any] = {
        "model": model_label,
        "dataset": args.dataset,
        "split": args.split,
        "seeds": seeds,
        "thinking": args.thinking,
        "report_to": args.report_to,
        "max_turns": args.max_turns,
        "num_scenarios": len(scenarios),
        "episodes_executed": episodes_executed,
        "episodes_skipped": episodes_skipped,
        "elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "output_path": str(output_path),
        "per_seed": scorecard["per_seed"],
        "aggregate": scorecard["aggregate"],
    }

    print(_format_scorecard(summary))

    if args.summary_out:
        summary_path = Path(args.summary_out)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


def main(argv: list[str] | None = None) -> int:
    run_evaluation(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
