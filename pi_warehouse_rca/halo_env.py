"""Halo 1.3.0 custom environment wrapper and standalone episode harness for Pi-Warehouse-RCA.

Works in two modes:
1. Standalone (CPU unit tests, teacher rollouts, evaluation scripts):
   Use `StandaloneWarehouseEpisode` with zero external dependencies.
2. Halo 1.3.0 `grpo/environmental` RL training:
   Importing this module inside Halo registers `"pi_warehouse_rca"` in
   `halo.environments.registry` backed by `NativeToolUseEnvironment`.
"""

from __future__ import annotations

import dataclasses
import shutil
import tempfile
from pathlib import Path
from typing import Any

from pi_warehouse_rca.generator import ScenarioSpec, generate_scenario
from pi_warehouse_rca.prompt import build_system_prompt
from pi_warehouse_rca.tools import PiWorkspaceTools, ToolResult
from pi_warehouse_rca.verifier import VerificationResult, grade_workspace


class StandaloneWarehouseEpisode:
    """Self-contained multi-turn Pi 4-tool warehouse RCA episode with automatic workspace cleanup."""

    def __init__(
        self,
        *,
        seed: int,
        domain_pack: str = "train",
        scenario_type: str | None = None,
        grounding_context: str | None = None,
        max_observation_chars: int = 12000,
        bash_timeout: int = 15,
        use_bubblewrap: bool = False,
    ) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix=f"pi_wh_rca_{seed}_"))
        try:
            self.spec: ScenarioSpec = generate_scenario(
                self._tmpdir,
                seed=seed,
                domain_pack=domain_pack,
                scenario_type=scenario_type,
                grounding_context=grounding_context,
            )
            self.tools = PiWorkspaceTools(
                workspace_dir=self._tmpdir,
                max_observation_chars=max_observation_chars,
                default_bash_timeout=bash_timeout,
                use_bubblewrap=use_bubblewrap,
            )
        except BaseException:
            self.close()
            raise
        self.turns_used: int = 0

    @property
    def workspace_dir(self) -> Path:
        return self._tmpdir

    @property
    def initial_messages(self) -> list[dict[str, str]]:
        complaint_text = (self._tmpdir / "COMPLAINT.md").read_text(encoding="utf-8")
        sys_prompt = build_system_prompt(self.spec.domain_pack)
        return [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": (
                    "A warehouse analytics/fulfillment complaint has been assigned to you. "
                    "Use your workspace tools (`read`, `write`, `edit`, `bash`) to investigate, "
                    "load a `.pi/skills/` skill only if domain formulas/rules are needed, "
                    "fix `queries/failing_query.sql` when required, verify via "
                    "`python3 checks/verify_query.py`, and write `diagnosis.json`.\n\n"
                    + complaint_text
                ),
            },
        ]

    def step_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        self.turns_used += 1
        return self.tools.execute_tool(name, arguments)

    def grade(self) -> VerificationResult:
        return grade_workspace(
            self._tmpdir,
            self.spec,
            tool_stats=self.tools.stats,
            turns_used=self.turns_used,
        )

    def export_trajectory(
        self,
        messages: list[dict[str, Any]] | None = None,
        extra: dict[str, Any] | None = None,
        *,
        grade_result: VerificationResult | None = None,
    ) -> dict[str, Any]:
        """Return a standardized, JSON-serializable episode trajectory record."""
        res = grade_result if grade_result is not None else self.grade()
        stats = self.tools.stats
        tool_stats_dict: dict[str, Any] = {
            "skills_loaded": list(stats.skills_loaded),
            "total_calls": stats.total_calls,
            "read_calls": stats.read_calls,
            "write_calls": stats.write_calls,
            "edit_calls": stats.edit_calls,
            "bash_calls": stats.bash_calls,
            "tool_errors": stats.tool_errors,
            "sql_queries_run": stats.sql_queries_run,
            "verify_runs": stats.verify_runs,
            "verify_runs_after_last_edit": stats.verify_runs_after_last_edit,
            "files_read": sorted(stats.files_read),
            "files_edited": sorted(stats.files_edited),
            "files_written": sorted(stats.files_written),
            "bash_commands": list(stats.bash_commands),
            "cheat_attempts_count": len(stats.cheat_attempts),
        }
        grade_dict = dataclasses.asdict(res)
        grade_dict["total_reward"] = res.total_reward

        record: dict[str, Any] = {
            "scenario": {
                "scenario_id": self.spec.scenario_id,
                "seed": self.spec.seed,
                "domain_pack": self.spec.domain_pack,
                "scenario_type": self.spec.scenario_type,
                "skill_required": self.spec.skill_required,
                "required_skill_name": self.spec.required_skill_name,
                "requires_query_fix": self.spec.requires_query_fix,
            },
            "messages": list(messages) if messages is not None else self.initial_messages,
            "tool_ledger": list(stats.tool_ledger),
            "tool_stats": tool_stats_dict,
            "grade": grade_dict,
            "cheat_attempts": list(stats.cheat_attempts),
        }
        if extra is not None:
            record["extra"] = dict(extra)
        return record

    def close(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def __enter__(self) -> "StandaloneWarehouseEpisode":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _try_register_halo_environment() -> None:
    try:
        from halo.environments.registry import register_environment
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing in {"halo", "torch", "ray", "transformers", "trl", "accelerate", "peft"} or missing.startswith("halo."):
            return  # Standalone CPU tools do not require Halo or GPU runtime packages.
        raise
    from pi_warehouse_rca.halo_adapter import build_warehouse_environment

    register_environment("pi_warehouse_rca", build_warehouse_environment, override=True)


_try_register_halo_environment()
