#!/usr/bin/env python3
"""Wrapper around `generate_sft_traces_v2` that registers v3 8-table training domains first."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pi_warehouse_rca_v3_domains import register_v3_training_domains  # noqa: E402
from scripts import generate_sft_traces_v2  # noqa: E402

if __name__ == "__main__":
    register_v3_training_domains()
    raise SystemExit(generate_sft_traces_v2.main())
