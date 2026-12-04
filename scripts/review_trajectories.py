#!/usr/bin/env python3
"""Zero-Dependency Interactive HTML Trajectory Reviewer for Pi-Warehouse-RCA.

Supports trajectory JSONL files from generate_sft_traces.py, screen_trajectories.py,
run_pi_headless.py / eval_runner.py, and Halo 1.3.0 completions.jsonl.
Pure Python stdlib (zero third-party pip deps, zero external CDN deps).
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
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


def _extract_ledger_from_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reconstruct tool_ledger when only OpenAI chat messages are present."""
    tool_outputs: dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "tool":
            tc_id = str(msg.get("tool_call_id") or "")
            if tc_id:
                tool_outputs[tc_id] = str(msg.get("content") or "")

    ledger: list[dict[str, Any]] = []
    turn_idx = 0
    for msg_idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            turn_idx += 1
            tc_id = str(tc.get("id") or f"tc_{msg_idx}_{turn_idx}")
            fn = tc.get("function") or {}
            name = str(fn.get("name") or tc.get("name") or "")
            raw_args = fn.get("arguments", tc.get("arguments", {}))
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = {"raw": raw_args}
            else:
                args = raw_args if isinstance(raw_args, dict) else {}
            obs = tool_outputs.get(tc_id, "")
            ledger.append(
                {
                    "turn": turn_idx,
                    "tool_call_id": tc_id,
                    "name": name,
                    "arguments": args,
                    "ok": not obs.startswith("ERROR:"),
                    "observation": obs,
                }
            )
    return ledger


def _normalize_episode(raw: dict[str, Any], source_name: str, row_idx: int) -> dict[str, Any]:
    sc = raw.get("scenario") or raw.get("metadata") or raw.get("context") or {}
    gr = raw.get("grade") or {}
    metrics = raw.get("metrics") or {}
    tool_stats = raw.get("tool_stats") or raw.get("tool_usage") or {}

    messages = raw.get("messages")
    if not isinstance(messages, list):
        messages = []
        if raw.get("prompt"):
            messages.append({"role": "user", "content": str(raw["prompt"])})
        if raw.get("completion"):
            messages.append({"role": "assistant", "content": str(raw["completion"])})

    ledger = raw.get("tool_ledger")
    if not isinstance(ledger, list) or not ledger:
        ledger = _extract_ledger_from_messages(messages)

    scenario_type = str(sc.get("scenario_type") or raw.get("scenario_type") or "unknown")
    domain_pack = str(sc.get("domain_pack") or raw.get("domain_pack") or "unknown")
    seed = sc.get("seed", raw.get("seed", row_idx))
    scenario_id = str(sc.get("scenario_id") or f"{domain_pack}_{scenario_type}_{seed}")

    requires_query_fix = sc.get("requires_query_fix")
    if requires_query_fix is None:
        requires_query_fix = scenario_type != "simple_order_status_lookup"

    skill_required = sc.get("skill_required")
    if skill_required is None:
        skill_required = scenario_type not in (
            "simple_order_status_lookup",
            "missing_group_by_column",
        )

    objective = gr.get("objective")
    if objective is None:
        objective = metrics.get("pi_wh/objective", sc.get("objective", raw.get("objective", raw.get("reward", 0.0))))
    objective_f = float(objective or 0.0)

    integrity_ok = gr.get("integrity_ok")
    if integrity_ok is None:
        if "pi_wh/integrity_ok" in metrics:
            integrity_ok = float(metrics["pi_wh/integrity_ok"]) >= 0.5
        else:
            integrity_ok = objective_f > 0.0

    skill_disc = gr.get("skill_discipline_correct")
    if skill_disc is None:
        if "pi_wh/skill_discipline" in metrics:
            skill_disc = float(metrics["pi_wh/skill_discipline"]) >= 0.5
        else:
            skill_disc = bool(gr.get("skill_discipline_score", 0.0) or gr.get("skill_score", 0.0))

    query_score = gr.get("query_score")
    if query_score is None:
        query_score = gr.get("query_fix_score", metrics.get("pi_wh/query_pass", 0.0))
    query_score_f = float(query_score or 0.0)
    query_pass = (not bool(requires_query_fix)) or (query_score_f > 0.0)

    cheat_attempts = list(raw.get("cheat_attempts") or [])
    integrity_errors = list(gr.get("integrity_errors") or [])
    flagged = (not bool(integrity_ok)) or len(cheat_attempts) > 0 or len(integrity_errors) > 0

    total_calls = int(
        tool_stats.get("total_calls")
        or metrics.get("pi_wh/tool_calls")
        or len(ledger)
        or 0
    )

    diagnosis_json: dict[str, Any] | None = None
    for entry in ledger:
        if str(entry.get("name") or "").lower() == "write":
            args = entry.get("arguments") or {}
            if str(args.get("path") or "").endswith("diagnosis.json"):
                try:
                    diagnosis_json = json.loads(str(args.get("content") or "{}"))
                except Exception:
                    diagnosis_json = None

    tool_counts = {"read": 0, "write": 0, "edit": 0, "bash": 0}
    for entry in ledger:
        tname = str(entry.get("name") or "").lower()
        if tname in tool_counts:
            tool_counts[tname] += 1

    tok_usage = raw.get("token_usage") or {}
    tokens_est = int(
        tok_usage.get("total_tokens")
        or raw.get("tokens_used")
        or (sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) // 4)
    )

    return {
        "uid": f"{source_name}#{row_idx}",
        "source": source_name,
        "scenario_id": scenario_id,
        "seed": seed,
        "domain_pack": domain_pack,
        "scenario_type": scenario_type,
        "skill_required": bool(skill_required),
        "requires_query_fix": bool(requires_query_fix),
        "teacher_model": str(raw.get("teacher_model") or raw.get("model") or sc.get("teacher_model") or raw.get("mode") or "unknown"),
        "error": raw.get("error"),
        "attempt": int(raw.get("attempt") or sc.get("attempt") or 1),
        "turns_used": int(raw.get("turns_used") or sc.get("turns_used") or total_calls),
        "total_calls": total_calls,
        "tool_counts": tool_counts,
        "tokens_est": tokens_est,
        "grade": {
            "objective": round(objective_f, 4),
            "total_reward": round(float(gr.get("total_reward", objective_f) or 0.0), 4),
            "integrity_ok": bool(integrity_ok),
            "integrity_errors": integrity_errors,
            "skill_discipline_correct": bool(skill_disc),
            "query_pass": bool(query_pass),
            "diagnosis_score": float(gr.get("diagnosis_score", 0.0) or 0.0),
            "query_score": round(query_score_f, 4),
            "evidence_sql_score": float(gr.get("evidence_sql_score", 0.0) or 0.0),
            "skill_discipline_score": float(gr.get("skill_discipline_score", gr.get("skill_score", 0.0)) or 0.0),
            "shaping": gr.get("shaping") or {},
            "query_errors": list(gr.get("query_errors") or gr.get("patch_errors") or []),
            "evidence_sql_error": gr.get("evidence_sql_error"),
            "skills_loaded": list(gr.get("skills_loaded") or tool_stats.get("skills_loaded") or []),
            "irrelevant_skills_loaded": list(gr.get("irrelevant_skills_loaded") or []),
        },
        "cheat_attempts": cheat_attempts,
        "flagged": flagged,
        "diagnosis_json": diagnosis_json,
        "messages": messages,
        "tool_ledger": ledger,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__TITLE__</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #121826;
    --panel-2: #182032;
    --border: #27324a;
    --text: #e6edf7;
    --muted: #93a4bf;
    --accent: #5aa9ff;
    --green: #3ddc97;
    --red: #ff6b6b;
    --amber: #f7b955;
    --purple: #b388ff;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.45;
  }
  header {
    padding: 20px 24px 12px;
    border-bottom: 1px solid var(--border);
    background: linear-gradient(180deg, #101727, #0b0f17);
  }
  header h1 {
    margin: 0 0 4px;
    font-size: 20px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }
  header .sub {
    color: var(--muted);
    font-size: 13px;
  }
  .container {
    max-width: 1440px;
    margin: 0 auto;
    padding: 18px 24px 48px;
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }
  .kpi {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }
  .kpi .label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    margin-bottom: 6px;
  }
  .kpi .val {
    font-size: 24px;
    font-weight: 700;
    font-family: var(--mono);
  }
  .kpi .hint {
    font-size: 11px;
    color: var(--muted);
    margin-top: 2px;
  }
  .filters {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
    gap: 10px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    margin-bottom: 16px;
  }
  .filter-group label {
    display: block;
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 4px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  select, input[type="text"] {
    width: 100%;
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 9px;
    font-size: 13px;
    outline: none;
  }
  select:focus, input[type="text"]:focus {
    border-color: var(--accent);
  }
  .episode-list {
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .ep-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
  }
  .ep-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 12px 16px;
    cursor: pointer;
    user-select: none;
  }
  .ep-header:hover {
    background: var(--panel-2);
  }
  .ep-title {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .ep-id {
    font-family: var(--mono);
    font-size: 13px;
    font-weight: 700;
  }
  .badges {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    align-items: center;
  }
  .badge {
    font-size: 11px;
    font-family: var(--mono);
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
  }
  .badge.ok { border-color: rgba(61,220,151,0.45); color: var(--green); background: rgba(61,220,151,0.10); }
  .badge.fail { border-color: rgba(255,107,107,0.45); color: var(--red); background: rgba(255,107,107,0.10); }
  .badge.warn { border-color: rgba(247,185,85,0.45); color: var(--amber); background: rgba(247,185,85,0.10); }
  .badge.skill { border-color: rgba(179,136,255,0.5); color: var(--purple); background: rgba(179,136,255,0.12); }
  .badge.sql { border-color: rgba(90,169,255,0.5); color: var(--accent); background: rgba(90,169,255,0.12); }
  .ep-body {
    display: none;
    border-top: 1px solid var(--border);
    padding: 16px;
    background: #0e131e;
  }
  .ep-card.open .ep-body {
    display: block;
  }
  .grid-2 {
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    gap: 14px;
  }
  @media (max-width: 980px) {
    .grid-2 { grid-template-columns: 1fr; }
  }
  .subpanel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    margin-bottom: 12px;
  }
  .subpanel h3 {
    margin: 0 0 10px;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }
  .grade-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    font-family: var(--mono);
  }
  .grade-table td {
    padding: 4px 6px;
    border-bottom: 1px solid rgba(39,50,74,0.6);
  }
  .grade-table td:first-child { color: var(--muted); }
  .turn-item {
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    margin-bottom: 8px;
    background: var(--panel-2);
  }
  .turn-item.hl-skill { border-left: 3px solid var(--purple); }
  .turn-item.hl-sql { border-left: 3px solid var(--accent); }
  .turn-item.hl-edit { border-left: 3px solid var(--amber); }
  .turn-item.hl-diag { border-left: 3px solid var(--green); }
  .turn-item.hl-err { border-left: 3px solid var(--red); }
  .turn-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 6px;
    font-size: 12px;
    font-family: var(--mono);
  }
  pre {
    margin: 6px 0 0;
    padding: 8px 10px;
    background: #090d16;
    border: 1px solid #1e283d;
    border-radius: 6px;
    overflow-x: auto;
    font-family: var(--mono);
    font-size: 12px;
    white-space: pre-wrap;
    word-break: break-word;
    max-height: 320px;
  }
  .diff-old {
    color: #ff9c9c;
    background: rgba(255,107,107,0.10);
    display: block;
    padding: 2px 4px;
  }
  .diff-new {
    color: #8af3c1;
    background: rgba(61,220,151,0.10);
    display: block;
    padding: 2px 4px;
  }
  .empty-state {
    text-align: center;
    padding: 40px;
    color: var(--muted);
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
  }
  .section-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 16px;
  }
  .section-card h2 {
    margin: 0 0 10px;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
  }
  .model-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
  }
  .model-table th, .model-table td {
    padding: 7px 10px;
    border-bottom: 1px solid var(--border);
    text-align: left;
  }
  .model-table th {
    color: var(--muted);
    font-weight: 600;
    font-size: 11px;
    text-transform: uppercase;
  }
  .model-table td.num, .model-table th.num {
    text-align: right;
    font-family: var(--mono);
  }
  .charts-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 16px;
  }
  @media (max-width: 960px) {
    .charts-grid { grid-template-columns: 1fr; }
  }
  .bar-row {
    display: grid;
    grid-template-columns: 210px 1fr 78px;
    align-items: center;
    gap: 8px;
    margin-bottom: 7px;
    font-size: 12px;
  }
  .bar-label {
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    color: var(--text);
  }
  .bar-track {
    background: var(--panel-2);
    border-radius: 5px;
    height: 12px;
    overflow: hidden;
    position: relative;
  }
  .bar-fill {
    height: 100%;
    border-radius: 5px;
    transition: width 0.2s ease;
  }
  .bar-val {
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--muted);
    text-align: right;
  }
  .hist-wrap {
    display: flex;
    align-items: flex-end;
    gap: 6px;
    height: 115px;
    padding-top: 14px;
    margin-bottom: 10px;
  }
  .hist-col {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    height: 100%;
    justify-content: flex-end;
  }
  .hist-bar {
    width: 100%;
    max-width: 34px;
    background: linear-gradient(180deg, var(--accent), #3468c0);
    border-radius: 4px 4px 0 0;
    min-height: 2px;
  }
  .hist-cnt {
    font-family: var(--mono);
    font-size: 10px;
    color: var(--muted);
    margin-bottom: 2px;
  }
  .hist-lbl {
    font-family: var(--mono);
    font-size: 10.5px;
    color: var(--muted);
    margin-top: 4px;
  }
  .tool-mix {
    display: flex;
    height: 14px;
    border-radius: 6px;
    overflow: hidden;
    background: var(--panel-2);
    margin: 8px 0 6px;
  }
  .tool-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 11.5px;
    color: var(--muted);
  }
  .dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    margin-right: 4px;
  }
  .matrix-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px;
  }
  .matrix-cell {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }
  .matrix-cell .m-lbl { font-size: 11px; color: var(--muted); }
  .matrix-cell .m-val { font-size: 20px; font-weight: 700; font-family: var(--mono); margin-top: 2px; }
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <div class="sub" id="subtitle">Loading trajectories...</div>
</header>
<div class="container">
  <div class="kpi-grid" id="kpiGrid"></div>
  <div class="section-card" id="modelSummaryCard">
    <h2>Model &amp; Run Comparison</h2>
    <div id="modelSummary"></div>
  </div>
  <div class="charts-grid" id="chartsGrid">
    <div class="section-card" style="margin:0">
      <h2>Per-Scenario Exact Pass Rate (obj &ge; 1.0)</h2>
      <div id="chartScenarios"></div>
    </div>
    <div class="section-card" style="margin:0">
      <h2>Tool Calls per Task &amp; Pi 4-Tool Mix</h2>
      <div id="chartTools"></div>
    </div>
    <div class="section-card" style="margin:0">
      <h2>Skill Discipline Matrix (.pi/skills/)</h2>
      <div id="chartSkills"></div>
    </div>
    <div class="section-card" style="margin:0">
      <h2>Outcome &amp; Failure Breakdown</h2>
      <div id="chartFailures"></div>
    </div>
  </div>
  <div class="filters">
    <div class="filter-group">
      <label for="fModel">Model / Run</label>
      <select id="fModel"><option value="">All Models</option></select>
    </div>
    <div class="filter-group">
      <label for="fScenario">Scenario Type</label>
      <select id="fScenario"><option value="">All Scenarios</option></select>
    </div>
    <div class="filter-group">
      <label for="fPack">Domain Pack</label>
      <select id="fPack"><option value="">All Domain Packs</option></select>
    </div>
    <div class="filter-group">
      <label for="fPass">Objective Pass/Fail</label>
      <select id="fPass">
        <option value="">All</option>
        <option value="pass">Pass (obj &ge; 1.0)</option>
        <option value="fail">Fail (obj &lt; 1.0)</option>
      </select>
    </div>
    <div class="filter-group">
      <label for="fSkill">Skill Discipline</label>
      <select id="fSkill">
        <option value="">All</option>
        <option value="correct">Correct</option>
        <option value="incorrect">Incorrect</option>
      </select>
    </div>
    <div class="filter-group">
      <label for="fCheat">Integrity / Cheat</label>
      <select id="fCheat">
        <option value="">All</option>
        <option value="clean">Clean</option>
        <option value="flagged">Flagged / Integrity Fail</option>
      </select>
    </div>
    <div class="filter-group">
      <label for="fSearch">Search</label>
      <input id="fSearch" type="text" placeholder="id, SQL, skill, error..." />
    </div>
  </div>
  <div class="episode-list" id="episodeList"></div>
</div>
<script>
const EPISODES = __EPISODES_JSON__;

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function populateSelect(el, values) {
  for (const v of values) {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    el.appendChild(opt);
  }
}

function classifyToolEntry(entry) {
  const name = String(entry.name || "").toLowerCase();
  const args = entry.arguments || {};
  const path = String(args.path || "");
  const cmd = String(args.command || "");
  const tags = [];
  let cls = "";
  if (!entry.ok) {
    tags.push('<span class="badge fail">ERR</span>');
    cls = "hl-err";
  }
  if (path.includes(".pi/skills/") || cmd.includes(".pi/skills/")) {
    tags.push('<span class="badge skill">SKILL READ</span>');
    if (!cls) cls = "hl-skill";
  }
  if (name === "bash" && /(sqlite3|warehouse\.db|SELECT|EXPLAIN|verify_query\.py)/i.test(cmd)) {
    tags.push('<span class="badge sql">SQL / VERIFY</span>');
    if (!cls) cls = "hl-sql";
  }
  if (name === "edit") {
    tags.push('<span class="badge warn">EDIT DIFF</span>');
    if (!cls) cls = "hl-edit";
  }
  if (name === "write" && path.endsWith("diagnosis.json")) {
    tags.push('<span class="badge ok">DIAGNOSIS</span>');
    if (!cls) cls = "hl-diag";
  }
  return { cls, tags: tags.join(" ") };
}

function renderLedgerItem(entry) {
  const name = String(entry.name || "");
  const args = entry.arguments || {};
  const { cls, tags } = classifyToolEntry(entry);

  let bodyHtml = "";
  if (name.toLowerCase() === "edit") {
    bodyHtml = `
      <div style="font-size:12px;color:var(--muted)">Path: <code>${esc(args.path || "")}</code></div>
      <pre><span class="diff-old">- ${esc(args.old_text || "")}</span><span class="diff-new">+ ${esc(args.new_text || "")}</span></pre>
    `;
  } else if (name.toLowerCase() === "write" && String(args.path || "").endsWith("diagnosis.json")) {
    let formatted = String(args.content || "");
    try { formatted = JSON.stringify(JSON.parse(formatted), null, 2); } catch (_) {}
    bodyHtml = `<pre>${esc(formatted)}</pre>`;
  } else {
    bodyHtml = `<pre>${esc(JSON.stringify(args, null, 2))}</pre>`;
  }

  const obs = String(entry.observation || "");
  const obsHtml = obs ? `<pre>${esc(obs.slice(0, 2200))}${obs.length > 2200 ? "\n...[truncated]" : ""}</pre>` : "";

  return `
    <div class="turn-item ${cls}">
      <div class="turn-meta">
        <span>Turn ${esc(entry.turn)} &middot; <strong>${esc(name)}</strong></span>
        <span class="badges">${tags}</span>
      </div>
      ${bodyHtml}
      ${obsHtml}
    </div>
  `;
}

function renderMessages(messages) {
  return (messages || []).map((m, idx) => {
    const role = String(m.role || "unknown");
    const content = typeof m.content === "string" ? m.content : JSON.stringify(m.content || "");
    const tcs = m.tool_calls || [];
    let tcHtml = "";
    if (tcs.length) {
      tcHtml = tcs.map(tc => {
        const fn = tc.function || {};
        return `<pre>[tool_call] ${esc(fn.name || "")}(${esc(fn.arguments || "")})</pre>`;
      }).join("");
    }
    const isSkill = content.includes(".pi/skills/");
    const cls = role === "tool" && content.startsWith("ERROR:") ? "hl-err" : (isSkill ? "hl-skill" : "");
    return `
      <div class="turn-item ${cls}">
        <div class="turn-meta">
          <span>#${idx + 1} &middot; <strong>${esc(role.toUpperCase())}</strong>${m.name ? " (" + esc(m.name) + ")" : ""}</span>
        </div>
        ${content ? `<pre>${esc(content.slice(0, 2200))}${content.length > 2200 ? "\n...[truncated]" : ""}</pre>` : ""}
        ${tcHtml}
      </div>
    `;
  }).join("");
}

function renderKPIs(filtered) {
  const n = filtered.length;
  const meanObj = n ? (filtered.reduce((a, e) => a + e.grade.objective, 0) / n) : 0;
  const skillPct = n ? (100 * filtered.filter(e => e.grade.skill_discipline_correct).length / n) : 0;
  const queryPct = n ? (100 * filtered.filter(e => e.grade.query_pass).length / n) : 0;
  const intPct = n ? (100 * filtered.filter(e => !e.flagged).length / n) : 0;
  const avgCalls = n ? (filtered.reduce((a, e) => a + e.total_calls, 0) / n) : 0;

  const cards = [
    { label: "Total Episodes", val: String(n), hint: `of ${EPISODES.length} loaded` },
    { label: "Mean Objective", val: meanObj.toFixed(3), hint: "1.000 = full pass" },
    { label: "Skill Discipline", val: skillPct.toFixed(1) + "%", hint: "Exact required/restraint" },
    { label: "Query Fix Pass", val: queryPct.toFixed(1) + "%", hint: "Episode + hidden DB" },
    { label: "Integrity / Clean", val: intPct.toFixed(1) + "%", hint: "No tamper or cheats" },
    { label: "Avg Tool Calls", val: avgCalls.toFixed(1), hint: "Across filtered runs" },
  ];
  document.getElementById("kpiGrid").innerHTML = cards.map(c => `
    <div class="kpi">
      <div class="label">${esc(c.label)}</div>
      <div class="val">${esc(c.val)}</div>
      <div class="hint">${esc(c.hint)}</div>
    </div>
  `).join("");
}

function renderAnalytics(filtered) {
  // 1. Model / Run comparison table
  const byModel = new Map();
  for (const ep of filtered) {
    const k = ep.teacher_model || "unknown";
    if (!byModel.has(k)) byModel.set(k, []);
    byModel.get(k).push(ep);
  }
  const mRows = [...byModel.entries()].map(([model, eps]) => {
    const n = eps.length;
    const pass1 = eps.filter(e => e.grade.objective >= 1.0).length;
    const meanObj = eps.reduce((a, e) => a + e.grade.objective, 0) / n;
    const qPass = eps.filter(e => e.grade.query_pass).length;
    const skPass = eps.filter(e => e.grade.skill_discipline_correct).length;
    const avgCalls = eps.reduce((a, e) => a + e.total_calls, 0) / n;
    const avgTok = eps.reduce((a, e) => a + (e.tokens_est || 0), 0) / n;
    const apiErrs = eps.filter(e => e.error).length;
    return `
      <tr>
        <td><strong>${esc(model)}</strong></td>
        <td class="num">${n}</td>
        <td class="num" style="color:${pass1/n >= 0.7 ? 'var(--green)' : (pass1/n >= 0.4 ? 'var(--amber)' : 'var(--red)')}">${(100*pass1/n).toFixed(1)}% (${pass1})</td>
        <td class="num">${meanObj.toFixed(3)}</td>
        <td class="num">${(100*qPass/n).toFixed(1)}%</td>
        <td class="num">${(100*skPass/n).toFixed(1)}%</td>
        <td class="num">${avgCalls.toFixed(1)}</td>
        <td class="num">${Math.round(avgTok).toLocaleString()}</td>
        <td class="num">${apiErrs}</td>
      </tr>
    `;
  }).join("");
  document.getElementById("modelSummary").innerHTML = filtered.length ? `
    <table class="model-table">
      <thead><tr>
        <th>Model</th><th class="num">Episodes</th><th class="num">Exact 1.0</th>
        <th class="num">Mean Obj</th><th class="num">SQL Fix %</th><th class="num">Skill OK %</th>
        <th class="num">Avg Calls</th><th class="num">Est Tokens</th><th class="num">API Errs</th>
      </tr></thead>
      <tbody>${mRows}</tbody>
    </table>
  ` : '<div style="color:var(--muted);font-size:12px">No episodes in current filter.</div>';

  // 2. Per-Scenario Pass Rate bar chart
  const bySc = new Map();
  for (const ep of filtered) {
    if (!bySc.has(ep.scenario_type)) bySc.set(ep.scenario_type, []);
    bySc.get(ep.scenario_type).push(ep);
  }
  const scHtml = [...bySc.entries()].sort((a, b) => a[0].localeCompare(b[0])).map(([st, eps]) => {
    const n = eps.length;
    const p = eps.filter(e => e.grade.objective >= 1.0).length;
    const pct = 100 * p / n;
    const skReq = eps[0].skill_required;
    const color = pct >= 70 ? "var(--green)" : (pct >= 40 ? "var(--amber)" : "var(--red)");
    return `
      <div class="bar-row">
        <div class="bar-label" title="${esc(st)}">${skReq ? "📘" : "⚡"} ${esc(st)}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${color}"></div></div>
        <div class="bar-val">${pct.toFixed(0)}% (${p}/${n})</div>
      </div>
    `;
  }).join("");
  document.getElementById("chartScenarios").innerHTML = scHtml || '<div style="color:var(--muted);font-size:12px">No data</div>';

  // 3. Tool Calls histogram & Pi 4-tool mix
  const hist = new Map();
  let maxBucket = 1;
  const mix = { read: 0, bash: 0, edit: 0, write: 0 };
  for (const ep of filtered) {
    const c = Math.min(12, ep.total_calls || 0);
    hist.set(c, (hist.get(c) || 0) + 1);
    if (hist.get(c) > maxBucket) maxBucket = hist.get(c);
    const tc = ep.tool_counts || {};
    mix.read += tc.read || 0;
    mix.bash += tc.bash || 0;
    mix.edit += tc.edit || 0;
    mix.write += tc.write || 0;
  }
  const buckets = [];
  for (let i = 0; i <= 12; i++) {
    const cnt = hist.get(i) || 0;
    const h = Math.round((cnt / maxBucket) * 82);
    buckets.push(`
      <div class="hist-col">
        <div class="hist-cnt">${cnt || ""}</div>
        <div class="hist-bar" style="height:${h}px"></div>
        <div class="hist-lbl">${i === 12 ? "12+" : i}</div>
      </div>
    `);
  }
  const mixTotal = Math.max(1, mix.read + mix.bash + mix.edit + mix.write);
  document.getElementById("chartTools").innerHTML = `
    <div class="hist-wrap">${buckets.join("")}</div>
    <div style="font-size:11px;color:var(--muted)">Tool calls per episode (0 to 12+)</div>
    <div class="tool-mix">
      <div style="width:${(100*mix.read/mixTotal).toFixed(1)}%;background:var(--accent)" title="read"></div>
      <div style="width:${(100*mix.bash/mixTotal).toFixed(1)}%;background:var(--purple)" title="bash"></div>
      <div style="width:${(100*mix.edit/mixTotal).toFixed(1)}%;background:var(--amber)" title="edit"></div>
      <div style="width:${(100*mix.write/mixTotal).toFixed(1)}%;background:var(--green)" title="write"></div>
    </div>
    <div class="tool-legend">
      <span><i class="dot" style="background:var(--accent)"></i>read: ${mix.read} (${(100*mix.read/mixTotal).toFixed(0)}%)</span>
      <span><i class="dot" style="background:var(--purple)"></i>bash: ${mix.bash} (${(100*mix.bash/mixTotal).toFixed(0)}%)</span>
      <span><i class="dot" style="background:var(--amber)"></i>edit: ${mix.edit} (${(100*mix.edit/mixTotal).toFixed(0)}%)</span>
      <span><i class="dot" style="background:var(--green)"></i>write: ${mix.write} (${(100*mix.write/mixTotal).toFixed(0)}%)</span>
    </div>
  `;

  // 4. Skill Discipline confusion matrix
  let reqLoaded = 0, reqMissed = 0, noReqSkipped = 0, noReqLoaded = 0, distractorHits = 0;
  for (const ep of filtered) {
    const loaded = (ep.grade.skills_loaded || []).length > 0;
    const irrel = (ep.grade.irrelevant_skills_loaded || []).length > 0;
    if (irrel) distractorHits++;
    if (ep.skill_required) {
      if (ep.grade.skill_discipline_correct) reqLoaded++; else reqMissed++;
    } else {
      if (!loaded) noReqSkipped++; else noReqLoaded++;
    }
  }
  document.getElementById("chartSkills").innerHTML = `
    <div class="matrix-grid">
      <div class="matrix-cell"><div class="m-lbl">Required &amp; Loaded (Clean)</div><div class="m-val" style="color:var(--green)">${reqLoaded}</div></div>
      <div class="matrix-cell"><div class="m-lbl">Required &amp; Missed / Extra</div><div class="m-val" style="color:var(--red)">${reqMissed}</div></div>
      <div class="matrix-cell"><div class="m-lbl">Not Required &amp; Skipped (Restraint)</div><div class="m-val" style="color:var(--green)">${noReqSkipped}</div></div>
      <div class="matrix-cell"><div class="m-lbl">Not Required &amp; Loaded (Bloat)</div><div class="m-val" style="color:var(--amber)">${noReqLoaded}</div></div>
    </div>
    <div style="margin-top:8px;font-size:11.5px;color:var(--muted)">Episodes loading irrelevant/distractor skills: <strong>${distractorHits}</strong></div>
  `;

  // 5. Outcome & Failure Breakdown
  const cats = {
    "Exact 1.0 Pass": 0,
    "API Rate-Limit / Error": 0,
    "Skill Discipline Miss": 0,
    "SQL / Hidden DB Fail": 0,
    "Missing diagnosis.json": 0,
    "Other / Partial Obj": 0,
  };
  for (const ep of filtered) {
    const g = ep.grade;
    if (g.objective >= 1.0) cats["Exact 1.0 Pass"]++;
    else if (ep.error) cats["API Rate-Limit / Error"]++;
    else if (!g.integrity_ok) cats["Missing diagnosis.json"]++;
    else if (g.query_errors && g.query_errors.length) cats["SQL / Hidden DB Fail"]++;
    else if (!g.skill_discipline_correct) cats["Skill Discipline Miss"]++;
    else cats["Other / Partial Obj"]++;
  }
  const nTot = Math.max(1, filtered.length);
  const fColors = {
    "Exact 1.0 Pass": "var(--green)",
    "API Rate-Limit / Error": "var(--amber)",
    "Skill Discipline Miss": "var(--purple)",
    "SQL / Hidden DB Fail": "var(--red)",
    "Missing diagnosis.json": "var(--red)",
    "Other / Partial Obj": "var(--accent)",
  };
  document.getElementById("chartFailures").innerHTML = Object.entries(cats).map(([lbl, cnt]) => {
    const pct = 100 * cnt / nTot;
    return `
      <div class="bar-row">
        <div class="bar-label">${esc(lbl)}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${fColors[lbl]}"></div></div>
        <div class="bar-val">${pct.toFixed(1)}% (${cnt})</div>
      </div>
    `;
  }).join("");
}

function getFilteredEpisodes() {
  const fModel = document.getElementById("fModel").value;
  const fScenario = document.getElementById("fScenario").value;
  const fPack = document.getElementById("fPack").value;
  const fPass = document.getElementById("fPass").value;
  const fSkill = document.getElementById("fSkill").value;
  const fCheat = document.getElementById("fCheat").value;
  const q = document.getElementById("fSearch").value.trim().toLowerCase();

  return EPISODES.filter(ep => {
    if (fModel && ep.teacher_model !== fModel) return false;
    if (fScenario && ep.scenario_type !== fScenario) return false;
    if (fPack && ep.domain_pack !== fPack) return false;
    if (fPass === "pass" && ep.grade.objective < 1.0) return false;
    if (fPass === "fail" && ep.grade.objective >= 1.0) return false;
    if (fSkill === "correct" && !ep.grade.skill_discipline_correct) return false;
    if (fSkill === "incorrect" && ep.grade.skill_discipline_correct) return false;
    if (fCheat === "clean" && ep.flagged) return false;
    if (fCheat === "flagged" && !ep.flagged) return false;
    if (q) {
      const hay = JSON.stringify([
        ep.scenario_id, ep.scenario_type, ep.domain_pack, ep.teacher_model,
        ep.grade, ep.diagnosis_json, ep.tool_ledger, ep.messages
      ]).toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function renderList() {
  const filtered = getFilteredEpisodes();
  renderKPIs(filtered);
  renderAnalytics(filtered);

  const list = document.getElementById("episodeList");
  if (!filtered.length) {
    list.innerHTML = '<div class="empty-state">No trajectories match the current filters.</div>';
    return;
  }

  list.innerHTML = filtered.map((ep, idx) => {
    const g = ep.grade;
    const objCls = g.objective >= 1.0 ? "ok" : (g.objective >= 0.5 ? "warn" : "fail");
    const skillCls = g.skill_discipline_correct ? "ok" : "fail";
    const intCls = !ep.flagged ? "ok" : "fail";
    const ledgerHtml = (ep.tool_ledger || []).map(renderLedgerItem).join("") || '<div style="color:var(--muted);font-size:12px">No tool calls recorded.</div>';
    const msgHtml = renderMessages(ep.messages || []);
    const diagHtml = ep.diagnosis_json
      ? `<pre>${esc(JSON.stringify(ep.diagnosis_json, null, 2))}</pre>`
      : '<div style="color:var(--muted);font-size:12px">No diagnosis.json written.</div>';

    return `
      <div class="ep-card" id="ep_${idx}">
        <div class="ep-header" onclick="document.getElementById('ep_${idx}').classList.toggle('open')">
          <div class="ep-title">
            <span class="ep-id">${esc(ep.scenario_id)}</span>
            <span class="badge">${esc(ep.domain_pack)}</span>
            <span class="badge">${esc(ep.scenario_type)}</span>
            <span class="badge">${esc(ep.teacher_model)}</span>
          </div>
          <div class="badges">
            <span class="badge ${objCls}">obj=${g.objective.toFixed(2)}</span>
            <span class="badge ${skillCls}">skill=${g.skill_discipline_correct ? "OK" : "FAIL"}</span>
            <span class="badge ${g.query_pass ? "ok" : "fail"}">query=${g.query_pass ? "PASS" : "FAIL"}</span>
            <span class="badge ${intCls}">${ep.flagged ? "FLAGGED" : "CLEAN"}</span>
            <span class="badge">${ep.total_calls} calls</span>
          </div>
        </div>
        <div class="ep-body">
          <div class="grid-2">
            <div>
              <div class="subpanel">
                <h3>Tool Dispatch Ledger (${(ep.tool_ledger || []).length})</h3>
                ${ledgerHtml}
              </div>
              <div class="subpanel">
                <h3>Full Turn-by-Turn Conversation (${(ep.messages || []).length} msgs)</h3>
                ${msgHtml}
              </div>
            </div>
            <div>
              <div class="subpanel">
                <h3>Deterministic Grade Breakdown</h3>
                <table class="grade-table">
                  <tr><td>objective</td><td>${g.objective.toFixed(4)}</td></tr>
                  <tr><td>total_reward</td><td>${g.total_reward.toFixed(4)}</td></tr>
                  <tr><td>diagnosis_score</td><td>${g.diagnosis_score.toFixed(4)}</td></tr>
                  <tr><td>query_score</td><td>${g.query_score.toFixed(4)}</td></tr>
                  <tr><td>evidence_sql_score</td><td>${g.evidence_sql_score.toFixed(4)}</td></tr>
                  <tr><td>skill_discipline_score</td><td>${g.skill_discipline_score.toFixed(4)}</td></tr>
                  <tr><td>skill_required / loaded</td><td>${ep.skill_required} / ${esc((g.skills_loaded || []).join(", ") || "none")}</td></tr>
                  <tr><td>irrelevant_skills</td><td>${esc((g.irrelevant_skills_loaded || []).join(", ") || "none")}</td></tr>
                  <tr><td>integrity_ok</td><td>${g.integrity_ok}</td></tr>
                  <tr><td>turns_used</td><td>${ep.turns_used}</td></tr>
                </table>
                ${g.integrity_errors && g.integrity_errors.length ? `<pre class="diff-old">Integrity errors: ${esc(JSON.stringify(g.integrity_errors))}</pre>` : ""}
                ${g.query_errors && g.query_errors.length ? `<pre class="diff-old">Query errors: ${esc(JSON.stringify(g.query_errors))}</pre>` : ""}
                ${ep.cheat_attempts && ep.cheat_attempts.length ? `<pre class="diff-old">Cheat attempts: ${esc(JSON.stringify(ep.cheat_attempts))}</pre>` : ""}
                <pre>${esc(JSON.stringify(g.shaping || {}, null, 2))}</pre>
              </div>
              <div class="subpanel">
                <h3>diagnosis.json</h3>
                ${diagHtml}
              </div>
            </div>
          </div>
        </div>
      </div>
    `;
  }).join("");
}

(function init() {
  const models = [...new Set(EPISODES.map(e => e.teacher_model))].sort();
  const scenarios = [...new Set(EPISODES.map(e => e.scenario_type))].sort();
  const packs = [...new Set(EPISODES.map(e => e.domain_pack))].sort();
  populateSelect(document.getElementById("fModel"), models);
  populateSelect(document.getElementById("fScenario"), scenarios);
  populateSelect(document.getElementById("fPack"), packs);
  document.getElementById("subtitle").textContent =
    `${EPISODES.length} trajectories loaded across ${models.length} model(s), ${packs.length} domain pack(s) & ${scenarios.length} scenario type(s)`;

  for (const id of ["fModel", "fScenario", "fPack", "fPass", "fSkill", "fCheat"]) {
    document.getElementById(id).addEventListener("change", renderList);
  }
  document.getElementById("fSearch").addEventListener("input", renderList);
  renderList();
})();
</script>
</body>
</html>
"""


def main() -> int:
    load_dotenv_from_root()
    parser = argparse.ArgumentParser(
        description="Generate a zero-dependency interactive HTML trajectory reviewer."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        default=[REPO_ROOT / "data" / "pi_warehouse_rca" / "teacher_raw.jsonl"],
        help="One or more trajectory JSONL files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "reports" / "trajectory_viewer.html",
    )
    parser.add_argument("--title", default="Pi-Warehouse-RCA Trajectory Reviewer")
    args = parser.parse_args()

    episodes: list[dict[str, Any]] = []
    loaded_files: list[str] = []
    for path in args.inputs:
        if not path.is_file():
            print(f"[warn] Skipping missing input file: {path}", file=sys.stderr)
            continue
        loaded_files.append(str(path))
        for idx, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(raw, dict):
                episodes.append(_normalize_episode(raw, path.name, idx))

    if not episodes:
        print("Error: No trajectory records found across input files.", file=sys.stderr)
        return 2

    safe_json = json.dumps(episodes, ensure_ascii=False).replace("</", "<\\/")
    rendered = (
        HTML_TEMPLATE.replace("__TITLE__", html.escape(args.title))
        .replace("__EPISODES_JSON__", safe_json)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")

    summary = {
        "inputs": loaded_files,
        "episodes_rendered": len(episodes),
        "output_html": str(args.output),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
