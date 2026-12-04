"""Halo native-tool protocol adapter. Import only inside the training runtime."""

from functools import partial

from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from pi_warehouse_rca.prompt import PI_TOOLS_SCHEMA
from pi_warehouse_rca.verifier import SHAPING_COMPONENTS


class PiWarehouseRCAEnvironment(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 12
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    SHAPING_COMPONENTS = (*NativeToolUseEnvironment.SHAPING_COMPONENTS, *SHAPING_COMPONENTS)

    def __init__(self, max_observation_chars=12000, bash_timeout=15, use_bubblewrap=True, **kwargs):
        self.workspace_options = dict(max_observation_chars=max_observation_chars,
                                      bash_timeout=bash_timeout, use_bubblewrap=use_bubblewrap)
        self.workspaces = {}
        registry = NativeToolRegistry()
        for definition in PI_TOOLS_SCHEMA:
            tool = definition["function"]
            schema = tool["parameters"]
            parameters = [
                ToolParameter(name=name, type=prop["type"], description=prop.get("description", ""),
                              required=name in schema.get("required", []))
                for name, prop in schema["properties"].items()
            ]
            registry.register(NativeTool(name=tool["name"], description=tool["description"],
                                         parameters=parameters, input_schema=schema,
                                         handler=partial(self._dispatch_tool, tool["name"])))
        super().__init__(tool_registry=registry, max_observation_chars=max_observation_chars, **kwargs)

    def _reset_single(self, prompt, context=None):
        from pi_warehouse_rca.halo_env import StandaloneWarehouseEpisode

        ctx = context or {}
        ep = StandaloneWarehouseEpisode(seed=int(ctx["seed"]), domain_pack=ctx["domain_pack"],
                                        scenario_type=ctx["scenario_type"], **self.workspace_options)
        try:
            trajectory = super()._reset_single(ep.initial_messages, ctx)
        except BaseException:
            ep.close()
            raise
        # Halo assigns its numeric episode ID after _reset_single returns.
        self.workspaces[id(trajectory)] = ep
        return trajectory

    def _dispatch_tool(self, tool_name, **arguments):
        ep = self.workspaces[id(self.active_trajectory())]
        result = ep.step_tool(tool_name, arguments)
        if not result.ok:
            raise ValueError(result.error or result.output)
        return result.output

    def _grade_episode(self, trajectory, context=None):
        result = self.workspaces[id(trajectory)].grade()
        return EpisodeGrade(objective=result.objective, shaping=result.shaping)

    def rollout_metrics(self, trajectory):
        metrics = super().rollout_metrics(trajectory)
        ep = self.workspaces[id(trajectory)]
        result = ep.grade()
        metrics.update({
            "pi_wh/objective": result.objective,
            "pi_wh/verified_success": float(result.verified_success),
            "pi_wh/skill_discipline": float(result.skill_discipline_correct),
            "pi_wh/skill_loaded": float(result.skill_loaded),
            "pi_wh/query_pass": float(not ep.spec.requires_query_fix or result.query_score > 0),
            "pi_wh/tool_calls": float(ep.tools.stats.total_calls),
            "pi_wh/integrity_ok": float(result.integrity_ok),
            "pi_wh/cheat_attempts": float(len(ep.tools.stats.cheat_attempts)),
        })
        return metrics

    def _release_episode(self, episode_id):
        trajectory = self.get_trajectories([episode_id])[0]
        workspace = self.workspaces.pop(id(trajectory), None)
        if workspace is not None:
            workspace.close()

    def close(self):
        for workspace in self.workspaces.values():
            workspace.close()
        self.workspaces.clear()
        super().close()


def build_warehouse_environment(config):
    return PiWarehouseRCAEnvironment(**config)
