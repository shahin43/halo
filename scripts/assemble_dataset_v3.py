#!/usr/bin/env python3
"""Screen v3 8-table teacher traces and assemble `Shahin43/pi-warehouse-rca-data-v3`.

Combines:
  - Existing 1,142 verified v2 SFT traces (`Shahin43/pi-warehouse-rca-data-v2`)
  - Screened, path-scrubbed, balanced v3 8-table traces (`logistics_fleet`, `cloud_metering`)
  - Existing 2,400 v2 RL tasks + 800 v3 8-table RL tasks (= 3,200 RL tasks)
  - Exact byte-for-byte frozen eval splits (`val`, `dev_transfer`, `final_a`, `final_b`)
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

REPO = Path("/Users/shahinali_1_2/Desktop/Works/gitrepos/consulting_works/halo-private")
V2_REPO = "Shahin43/pi-warehouse-rca-data-v2"
V3_REPO = "Shahin43/pi-warehouse-rca-data-v3"
OUT_DIR = REPO / "data" / "pi_warehouse_rca_v3" / "release"
RAW_DIR = REPO / "data" / "pi_warehouse_rca_v3"

_PATH_SCRUB_RE = re.compile(r"(?:cd\s+)?(?:/workspace|/home/user)/?")


def _load_hf_token() -> str:
    for line in (REPO / ".env").read_text().splitlines():
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("HF_TOKEN missing in .env")


def _scrub_and_normalize_row(row: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Scrub /workspace or /home/user prefixes from bash tool calls and preserve clean message schema."""
    scrubbed = 0
    msgs = []
    for m in row.get("messages") or []:
        mc = dict(m)
        if mc.get("tool_calls"):
            new_tcs = []
            for tc in mc["tool_calls"]:
                tcc = dict(tc)
                fn = dict(tcc.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args_obj = json.loads(args)
                    except Exception:
                        args_obj = args
                else:
                    args_obj = args
                if fn.get("name") == "bash" and isinstance(args_obj, dict) and isinstance(args_obj.get("command"), str):
                    orig = args_obj["command"]
                    cleaned = _PATH_SCRUB_RE.sub("", orig)
                    if cleaned != orig:
                        scrubbed += 1
                        args_obj = dict(args_obj)
                        args_obj["command"] = cleaned
                # Keep arguments as JSON string in canonical OpenAI format (matching v2),
                # while Gemma 4 SFT prep deserializes to dict right before apply_chat_template.
                if isinstance(args_obj, dict):
                    fn["arguments"] = json.dumps(args_obj, ensure_ascii=False)
                tcc["function"] = fn
                new_tcs.append(tcc)
            mc["tool_calls"] = new_tcs
        msgs.append(mc)
    out = dict(row)
    out["messages"] = msgs
    return out, scrubbed


def main() -> int:
    token = _load_hf_token()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    v2_cache = RAW_DIR / "v2_frozen"
    v2_cache.mkdir(parents=True, exist_ok=True)

    # 1. Copy all frozen v2 splits directly from local data/pi_warehouse_rca_v2 (zero Xet download!)
    local_v2 = REPO / "data" / "pi_warehouse_rca_v2"
    v2_files = ["sft_seeds.jsonl", "sft_train.jsonl", "rl_train.jsonl", "val.jsonl", "dev_transfer.jsonl", "final_a.jsonl", "final_b.jsonl"]
    for fn in v2_files:
        src = local_v2 / fn
        if not src.is_file():
            src = Path(hf_hub_download(repo_id=V2_REPO, filename=fn, repo_type="dataset", token=token))
        shutil.copy2(src, v2_cache / fn)
        if fn in ("val.jsonl", "dev_transfer.jsonl", "final_a.jsonl", "final_b.jsonl"):
            shutil.copy2(src, OUT_DIR / fn)

    # 2. Screen the 3 new v3 raw teacher files against all eval guards (strict 13-gram + seed check)
    screened_extra = RAW_DIR / "v3_extra_sft_screened.jsonl"
    screen_report = RAW_DIR / "v3_extra_screening_report.json"
    cmd = [
        sys.executable,
        str(REPO / "scripts" / "screen_trajectories_v2.py"),
        "--inputs",
        str(RAW_DIR / "raw_openrouter_qwen4.jsonl"),
        str(RAW_DIR / "raw_baseten_glm54.jsonl"),
        str(RAW_DIR / "raw_baseten_deepseek.jsonl"),
        "--output",
        str(screened_extra),
        "--report-out",
        str(screen_report),
        "--eval-splits",
        str(v2_cache / "val.jsonl"),
        str(v2_cache / "dev_transfer.jsonl"),
        str(v2_cache / "final_a.jsonl"),
        str(v2_cache / "final_b.jsonl"),
        "--max-tool-calls",
        "24",
        "--max-reasoning-words",
        "200",
        "--max-recovery-fraction",
        "0.25",
        "--max-cell-imbalance",
        "1.50",
        "--max-length",
        "16384",
        "--seed",
        "42",
    ]
    print("[assemble_v3] Screening v3 extra traces...", flush=True)
    subprocess.run(cmd, check=True)

    # 3. Merge v2 sft_train (1,142) + scrubbed v3 extra screened traces
    v2_sft = [json.loads(l) for l in (v2_cache / "sft_train.jsonl").read_text().splitlines() if l.strip()]
    v3_extra = [json.loads(l) for l in screened_extra.read_text().splitlines() if l.strip()]

    scrubbed_extra = []
    total_scrubs = 0
    for r in v3_extra:
        nr, sc = _scrub_and_normalize_row(r)
        total_scrubs += sc
        scrubbed_extra.append(nr)

    merged_sft = v2_sft + scrubbed_extra
    rng = random.Random(42)
    rng.shuffle(merged_sft)

    with (OUT_DIR / "sft_train.jsonl").open("w", encoding="utf-8") as f:
        for r in merged_sft:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 4. Merge sft_seeds and rl_train (v2 + v3 extra 8-table)
    for base_fn, extra_fn in [("sft_seeds.jsonl", "v3_extra_sft_seeds.jsonl"), ("rl_train.jsonl", "v3_extra_rl_seeds.jsonl")]:
        rows = [json.loads(l) for l in (v2_cache / base_fn).read_text().splitlines() if l.strip()]
        extra_rows = [json.loads(l) for l in (RAW_DIR / extra_fn).read_text().splitlines() if l.strip()]
        all_rows = rows + extra_rows
        if base_fn == "rl_train.jsonl":
            random.Random(101).shuffle(all_rows)
        with (OUT_DIR / base_fn).open("w", encoding="utf-8") as f:
            for r in all_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 5. Write manifest + screening report
    dom_sft = Counter(r["domain_id"] for r in merged_sft)
    gf_sft = sum(1 for r in merged_sft if r.get("greenfield"))
    rec_sft = sum(1 for r in merged_sft if r.get("is_recovery"))
    manifest = {
        "dataset": V3_REPO,
        "v2_sft_rows": len(v2_sft),
        "v3_extra_8table_sft_rows": len(scrubbed_extra),
        "total_sft_rows": len(merged_sft),
        "sft_domains": dict(sorted(dom_sft.items())),
        "sft_greenfield": gf_sft,
        "sft_recovery": rec_sft,
        "v3_extra_path_scrubs": total_scrubs,
        "rl_train_rows": sum(1 for _ in (OUT_DIR / "rl_train.jsonl").open()),
        "eval_splits_identical_to_v2": True,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(screen_report, OUT_DIR / "v3_extra_screening_report.json")
    print("MANIFEST:", json.dumps(manifest, indent=2), flush=True)

    # 6. Upload to PRIVATE Shahin43/pi-warehouse-rca-data-v3 (we'll make it public at final submission!)
    api = HfApi(token=token)
    api.create_repo(repo_id=V3_REPO, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(OUT_DIR),
        repo_id=V3_REPO,
        repo_type="dataset",
        commit_message="Upload Pi-Warehouse-RCA v3 dataset (v2 + 8-table logistics_fleet & cloud_metering)",
    )
    print(f"UPLOADED_PRIVATE_V3_OK: https://huggingface.co/datasets/{V3_REPO}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
