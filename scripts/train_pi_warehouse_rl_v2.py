#!/usr/bin/env python3
"""Halo 1.3.0 custom grpo/environmental wrapper that registers `pi_warehouse_rca_v2`."""

from __future__ import annotations

import pi_warehouse_rca_v2.halo_env  # noqa: F401  # Registers "pi_warehouse_rca_v2" before Ray actors spawn
from halo.entrypoints.script import with_distributed_teardown  # type: ignore
from scripts.training.grpo.environmental import main  # type: ignore


if __name__ == "__main__":
    with_distributed_teardown(main)()
