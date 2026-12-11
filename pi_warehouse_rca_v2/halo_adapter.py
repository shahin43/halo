"""Halo native-tool protocol adapter for Pi-Warehouse-RCA v2.

Import only inside the training runtime. Enforces:
- Unified 24-tool-call cap (`max_total_tool_calls=24`, zero penalty on cap).
- One-shot retry on malformed tool-call text (wrapped in `<tool_response>...</tool_response>`
  so Qwen3's `ns.last_query_index` stays untouched and earlier `reasoning_content` is preserved).
- Rich v2 rollout metrics (`pi_wh_v2/*`).
"""

from __future__ import annotations

from functools import partial
import json
from pathlib import Path
import threading
from typing import Any

from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.accounting import TOTAL_TOOL_CALLS_KEY
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from pi_warehouse_rca_v2.prompt import MALFORMED_TOOL_RETRY_MESSAGE, PI_TOOLS_SCHEMA
from pi_warehouse_rca_v2.verifier import SHAPING_COMPONENTS_V2

_MALFORMED_TOOL_RETRY_MESSAGE = MALFORMED_TOOL_RETRY_MESSAGE
_EPISODE_LOG_LOCK = threading.Lock()


def _looks_like_malformed_tool_call(action: str) -> bool:
    if "<tool_call>" in action:
        return True
    return '"name":' in action and '"arguments":' in action


class PiWarehouseRCAv2Environment(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 24
    DEFAULT_MAX_TOOL_CALLS = 24
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    SHAPING_COMPONENTS = (*NativeToolUseEnvironment.SHAPING_COMPONENTS, *SHAPING_COMPONENTS_V2)

    def __init__(
        self,
        max_observation_chars: int = 12000,
        bash_timeout: int = 15,
        use_bubblewrap: bool = True,
        max_total_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
        max_tool_calls_per_turn: int = 4,
        episode_log_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        if int(max_total_tool_calls) < 1:
            raise ValueError(f"max_total_tool_calls must be >= 1, got {max_total_tool_calls}")
        self.max_total_tool_calls = int(max_total_tool_calls)
        self.episode_log_path = Path(episode_log_path) if episode_log_path else None
        self.workspace_options = dict(
            max_observation_chars=max_observation_chars,
            bash_timeout=bash_timeout,
            use_bubblewrap=use_bubblewrap,
        )
        self.workspaces: dict[int, Any] = {}
        self._episode_grades: dict[int, Any] = {}
        registry = NativeToolRegistry()
        for definition in PI_TOOLS_SCHEMA:
            tool = definition["function"]
            schema = tool["parameters"]
            parameters = [
                ToolParameter(
                    name=name,
                    type=prop["type"],
                    description=prop.get("description", ""),
                    required=name in schema.get("required", []),
                )
                for name, prop in schema["properties"].items()
            ]
            registry.register(
                NativeTool(
                    name=tool["name"],
                    description=tool["description"],
                    parameters=parameters,
                    input_schema=schema,
                    handler=partial(self._dispatch_tool, tool["name"]),
                )
            )
        super().__init__(
            tool_registry=registry,
            max_observation_chars=max_observation_chars,
            max_tool_calls_per_turn=max_tool_calls_per_turn,
            **kwargs,
        )

    def _reset_single(
        self,
        prompt: str | list[dict[str, str]],
        context: dict[str, Any] | None = None,
    ) -> Trajectory:
        from pi_warehouse_rca_v2.halo_env import StandaloneWarehouseEpisodeV2

        ctx = context or {}
        ep = StandaloneWarehouseEpisodeV2(
            seed=int(ctx["seed"]),
            domain_id=str(ctx["domain_id"]),
            bug_class=ctx.get("bug_class"),
            clarity_level=ctx.get("clarity_level"),
            greenfield=ctx.get("greenfield"),
            grounding_context=ctx.get("grounding_context"),
            **self.workspace_options,
        )
        try:
            trajectory = super()._reset_single(ep.initial_messages, ctx)
        except BaseException:
            ep.close()
            raise
        # Halo assigns its numeric episode ID after _reset_single returns.
        self.workspaces[id(trajectory)] = ep
        return trajectory

    def _step_single(
        self,
        trajectory: Trajectory,
        action: str,
        context: dict[str, Any] | None = None,
    ) -> StepOutcome:
        ctx = context or {}
        tool_calls_data = ctx.get("tool_calls", [])
        if not tool_calls_data:
            return self._step_without_tool_calls(trajectory, action, ctx)

        # Reset malformed-tool retry guard whenever a valid tool call runs.
        trajectory.info["_malformed_retried_last_turn"] = False

        ep = self.workspaces[id(trajectory)]
        used_before = max(
            ep.tools.stats.total_calls,
            int(trajectory.info.get(TOTAL_TOOL_CALLS_KEY, 0)),
        )
        remaining = self.max_total_tool_calls - used_before
        if remaining <= 0:
            return StepOutcome(
                trajectory=trajectory,
                reward=0.0,
                done=True,
                truncated=True,
                info={"tool_call_budget_reached": True, "step_tool_calls": 0},
            )

        allowed = min(remaining, self.max_tool_calls_per_turn)
        tool_calls = self._coerce_tool_calls(tool_calls_data)[:allowed]
        results, reward = self._execute_tool_calls(tool_calls, trajectory)
        info = self._record_tool_interaction(results, trajectory)

        used_after = max(
            ep.tools.stats.total_calls,
            int(trajectory.info.get(TOTAL_TOOL_CALLS_KEY, 0)),
        )
        if used_after >= self.max_total_tool_calls:
            info["tool_call_budget_reached"] = True
            return StepOutcome(
                trajectory=trajectory,
                reward=reward,
                done=True,
                truncated=True,
                info=info,
            )

        return StepOutcome(
            trajectory=trajectory,
            reward=reward,
            done=False,
            truncated=False,
            info=info,
        )

    def _finalize_text_response(
        self,
        trajectory: Trajectory,
        action: str,
        *,
        last_turn: bool,
    ) -> StepOutcome:
        if (
            not last_turn
            and _looks_like_malformed_tool_call(action)
            and not trajectory.info.get("_malformed_retried_last_turn")
        ):
            trajectory.info["_malformed_retried_last_turn"] = True
            trajectory.add_message(Message.user(_MALFORMED_TOOL_RETRY_MESSAGE))
            return StepOutcome(
                trajectory=trajectory,
                reward=0.0,
                done=False,
                truncated=False,
                info={"malformed_tool_retry": True},
            )
        return super()._finalize_text_response(trajectory, action, last_turn=last_turn)

    def _dispatch_tool(self, tool_name: str, **arguments: Any) -> str:
        ep = self.workspaces[id(self.active_trajectory())]
        result = ep.step_tool(tool_name, arguments)
        if not result.ok:
            raise ValueError(result.error or result.output)
        return result.output

    def _grade_episode(
        self,
        trajectory: Trajectory,
        context: dict[str, Any] | None = None,
    ) -> EpisodeGrade:
        ep = self.workspaces[id(trajectory)]
        result = ep.grade()
        self._episode_grades[id(trajectory)] = result
        # Persist episode metrics onto trajectory.info before play_episode's finally: cleanup()
        # releases self.workspaces[id(trajectory)] and before ray_actors.py calls rollout_metrics().
        trajectory.info["pi_wh_v2_metrics"] = self._format_v2_metrics(ep, result)
        self._append_episode_log(ep, trajectory, result)
        return EpisodeGrade(objective=result.objective, shaping=result.shaping)

    def _append_episode_log(self, ep: Any, trajectory: Trajectory, result: Any) -> None:
        if self.episode_log_path is None:
            return
        try:
            msgs = [m.to_dict(include_thinking=True) for m in trajectory.messages]
            record = ep.export_trajectory(
                messages=msgs,
                grade_result=result,
                extra={"truncated": bool(trajectory.truncated)},
            )
            self.episode_log_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(record, ensure_ascii=False) + "\n"
            with _EPISODE_LOG_LOCK:
                with self.episode_log_path.open("a", encoding="utf-8") as fout:
                    fout.write(line)
        except Exception:
            pass

    @staticmethod
    def _format_v2_metrics(ep: Any, result: Any) -> dict[str, float]:
        return {
            "pi_wh_v2/objective": float(result.objective),
            "pi_wh_v2/verified_success": float(result.verified_success),
            "pi_wh_v2/skill_discipline": float(result.skill_discipline_correct),
            "pi_wh_v2/skill_loaded": float(result.skill_loaded),
            "pi_wh_v2/query_pass": float(
                not ep.spec.requires_query_fix or result.query_score >= 1.0
            ),
            "pi_wh_v2/tool_calls": float(ep.tools.stats.total_calls),
            "pi_wh_v2/integrity_ok": float(result.integrity_ok),
            "pi_wh_v2/cheat_attempts": float(len(ep.tools.stats.cheat_attempts)),
            "pi_wh_v2/greenfield": float(ep.spec.greenfield),
            "pi_wh_v2/clarity_level": float(ep.spec.clarity_level),
        }

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        cached_metrics = trajectory.info.get("pi_wh_v2_metrics")
        if isinstance(cached_metrics, dict):
            metrics.update(cached_metrics)
            return metrics
        ep = self.workspaces.get(id(trajectory))
        if ep is None:
            return metrics
        result = self._episode_grades.get(id(trajectory))
        if result is None:
            result = ep.grade()
            self._episode_grades[id(trajectory)] = result
        metrics.update(self._format_v2_metrics(ep, result))
        return metrics

    def _release_episode(self, episode_id: int) -> None:
        trajectory = self.get_trajectories([episode_id])[0]
        self._episode_grades.pop(id(trajectory), None)
        workspace = self.workspaces.pop(id(trajectory), None)
        if workspace is not None:
            workspace.close()

    def close(self) -> None:
        for workspace in self.workspaces.values():
            workspace.close()
        self.workspaces.clear()
        self._episode_grades.clear()
        super().close()


def build_warehouse_v2_environment(config: dict[str, Any]) -> PiWarehouseRCAv2Environment:
    return PiWarehouseRCAv2Environment(**config)


__all__ = [
    "PiWarehouseRCAv2Environment",
    "build_warehouse_v2_environment",
]
