"""Halo 1.3.0 custom environment wrapper and standalone episode harness for Pi-Warehouse-RCA v2.

Works in two modes:
1. Standalone (CPU unit tests, teacher rollouts, evaluation scripts):
   Use `StandaloneWarehouseEpisodeV2` with zero external dependencies.
2. Halo 1.3.0 `grpo/environmental` RL training:
   Importing this module inside Halo registers `"pi_warehouse_rca_v2"` in
   `halo.environments.registry` backed by `PiWarehouseRCAv2Environment`.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from pi_warehouse_rca_v2.domains.base import ScenarioSpecV2, SkillDoc
from pi_warehouse_rca_v2.generator import generate_scenario_v2
from pi_warehouse_rca_v2.prompt import build_system_prompt_v2
from pi_warehouse_rca_v2.tools import PiWorkspaceToolsV2, ToolResult
from pi_warehouse_rca_v2.verifier import VerificationResultV2, grade_workspace_v2


def _parse_skill_description(content: str, fallback_name: str) -> str:
    """Extract the `description:` field from SKILL.md YAML frontmatter (or first heading)."""
    lines = content.splitlines()
    if lines and lines[0].strip() == "---":
        for line in lines[1:]:
            stripped = line.strip()
            if stripped == "---":
                break
            if stripped.lower().startswith("description:"):
                desc = stripped.split(":", 1)[1].strip()
                if len(desc) >= 2 and (
                    (desc[0] == '"' and desc[-1] == '"')
                    or (desc[0] == "'" and desc[-1] == "'")
                ):
                    desc = desc[1:-1]
                if desc:
                    return desc
    for line in lines:
        cleaned = line.strip().lstrip("#").strip()
        if cleaned and cleaned != "---":
            return cleaned
    return f"Domain rules and conventions for {fallback_name}."


def _load_workspace_skill_docs(ws: Path, workspace_skills: tuple[str, ...]) -> list[SkillDoc]:
    """Read materialized `.pi/skills/*/SKILL.md` files in the exact order of `workspace_skills`."""
    docs: list[SkillDoc] = []
    for name in workspace_skills:
        rel_path = f".pi/skills/{name}/SKILL.md"
        fpath = ws / rel_path
        content = fpath.read_text(encoding="utf-8") if fpath.is_file() else ""
        description = _parse_skill_description(content, name)
        docs.append(
            SkillDoc(
                name=name,
                rel_path=rel_path,
                description=description,
                content=content,
            )
        )
    return docs


class StandaloneWarehouseEpisodeV2:
    """Self-contained multi-turn Pi 4-tool RCA v2 episode with automatic workspace cleanup."""

    def __init__(
        self,
        *,
        seed: int,
        domain_id: str = "retail",
        bug_class: str | None = None,
        clarity_level: int | None = None,
        greenfield: bool | None = None,
        grounding_context: str | None = None,
        max_observation_chars: int = 12000,
        bash_timeout: int = 15,
        use_bubblewrap: bool = False,
    ) -> None:
        # Place per-episode directories outside /tmp (under /var/tmp/pi_wh_episodes when root
        # in Linux containers) inside a 0o711 non-listable parent so concurrent unprivileged
        # episode UIDs can traverse their own workspace without colliding with or listing siblings.
        is_root = hasattr(os, "geteuid") and os.geteuid() == 0
        if is_root and Path("/var/tmp").is_dir():
            episodes_parent = Path("/var/tmp") / "pi_wh_episodes"
        else:
            episodes_parent = Path(tempfile.gettempdir()) / "pi_wh_episodes"
        episodes_parent.mkdir(parents=True, exist_ok=True)
        if is_root:
            try:
                os.chmod(episodes_parent, 0o711)
            except OSError:
                pass
        self._tmpdir = Path(
            tempfile.mkdtemp(prefix=f"pi_wh_rca_v2_{seed}_", dir=str(episodes_parent))
        )
        try:
            self.spec: ScenarioSpecV2 = generate_scenario_v2(
                self._tmpdir,
                seed=seed,
                domain_id=domain_id,
                bug_class=bug_class,
                clarity_level=clarity_level,
                greenfield=greenfield,
                grounding_context=grounding_context,
            )
            self.tools = PiWorkspaceToolsV2(
                workspace_dir=self._tmpdir,
                max_observation_chars=max_observation_chars,
                default_bash_timeout=bash_timeout,
                use_bubblewrap=use_bubblewrap,
                target_query_rel_path=self.spec.query_rel_path,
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
        skills = _load_workspace_skill_docs(self._tmpdir, self.spec.workspace_skills)
        sys_prompt = build_system_prompt_v2(skills)
        return [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": (
                    "An analytics/database complaint has been assigned to you. "
                    "Use your workspace tools (`read`, `write`, `edit`, `bash`) to investigate, "
                    "load a `.pi/skills/` skill only when needed, "
                    "create or fix the required query file and verify via "
                    "`python3 checks/verify_query.py` when applicable, "
                    "and write `diagnosis.json`.\n\n"
                    + complaint_text
                ),
            },
        ]

    def step_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        self.turns_used += 1
        return self.tools.execute_tool(name, arguments)

    def grade(self) -> VerificationResultV2:
        return grade_workspace_v2(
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
        grade_result: VerificationResultV2 | None = None,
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
                "domain_id": self.spec.domain_id,
                "bug_class": self.spec.bug_class,
                "clarity_level": self.spec.clarity_level,
                "greenfield": self.spec.greenfield,
                "requires_query_fix": self.spec.requires_query_fix,
                "query_rel_path": self.spec.query_rel_path,
                "required_skills": list(self.spec.required_skills),
                "workspace_skills": list(self.spec.workspace_skills),
                "distractor_skills": list(self.spec.distractor_skills),
                "domain_skill_name": self.spec.domain_skill_name,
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

    def __enter__(self) -> "StandaloneWarehouseEpisodeV2":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _try_register_halo_environment_v2() -> None:
    try:
        from halo.environments.registry import register_environment
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if (
            missing in {"halo", "torch", "ray", "transformers", "trl", "accelerate", "peft"}
            or missing.startswith("halo.")
        ):
            return  # Standalone CPU tools do not require Halo or GPU runtime packages.
        raise
    from pi_warehouse_rca_v2.halo_adapter import build_warehouse_v2_environment

    register_environment("pi_warehouse_rca_v2", build_warehouse_v2_environment, override=True)


_try_register_halo_environment_v2()


__all__ = [
    "StandaloneWarehouseEpisodeV2",
]
