"""Pi-Warehouse-RCA v2: Multi-domain, multi-skill database RCA environment for Pi & Halo."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

from pi_warehouse_rca_v2.domains import get_domain
from pi_warehouse_rca_v2.domains.base import (
    ALL_DOMAINS,
    BUG_CLASSES,
    DOMAIN_SKILL_REQUIRED_CLASSES,
    GREENFIELD_ELIGIBLE_CLASSES,
    HELD_OUT_BUG_CLASSES,
    HIDDEN_SEED_OFFSET,
    NO_DOMAIN_SKILL_CLASSES,
    SCHEMA_DISCOVERY_SKILL,
    SEEN_BUG_CLASSES,
    TRAINING_DOMAINS,
    BaseWarehouseDomain,
    DomainTaskContent,
    ScenarioSpecV2,
    SkillDoc,
    compute_required_skills,
    resolve_clarity_and_greenfield,
)
from pi_warehouse_rca_v2.generator import generate_scenario_v2
from pi_warehouse_rca_v2.halo_env import StandaloneWarehouseEpisodeV2

from pi_warehouse_rca_v2.prompt import (
    MALFORMED_TOOL_RETRY_MESSAGE,
    PI_TOOLS_SCHEMA,
    build_system_prompt_v2,
)

from pi_warehouse_rca_v2.tools import (
    TRACKED_QUERY_FILES,
    PiWorkspaceToolsV2,
    ToolResult,
    ToolUsageStats,
)
from pi_warehouse_rca_v2.verifier import (
    REQUIRED_DIAGNOSIS_KEYS_V2,
    SHAPING_COMPONENTS_V2,
    VerificationResultV2,
    grade_workspace_v2,
    verify_query_sql_v2,
)


def grader_fingerprint() -> dict[str, str]:
    """Return a deterministic SHA-256 code fingerprint over pi_warehouse_rca_v2/*.py plus git commit."""
    pkg_root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    py_files = sorted(pkg_root.rglob("*.py"))
    for p in py_files:
        rel = p.relative_to(pkg_root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    code_sha = h.hexdigest()

    git_commit = os.environ.get("PI_WH_V2_GIT_COMMIT", "").strip()
    if not git_commit:
        try:
            proc = subprocess.run(
                ["git", "-C", str(pkg_root.parent), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0:
                git_commit = proc.stdout.strip()
        except Exception:
            git_commit = ""
    return {
        "code_sha256": code_sha[:16],
        "code_sha256_full": code_sha,
        "git_commit": git_commit or "unknown",
        "files_hashed": str(len(py_files)),
    }


__all__ = [
    "ALL_DOMAINS",
    "BUG_CLASSES",
    "BaseWarehouseDomain",
    "DOMAIN_SKILL_REQUIRED_CLASSES",
    "DomainTaskContent",
    "GREENFIELD_ELIGIBLE_CLASSES",
    "HELD_OUT_BUG_CLASSES",
    "HIDDEN_SEED_OFFSET",
    "MALFORMED_TOOL_RETRY_MESSAGE",
    "NO_DOMAIN_SKILL_CLASSES",
    "PI_TOOLS_SCHEMA",
    "PiWorkspaceToolsV2",
    "REQUIRED_DIAGNOSIS_KEYS_V2",
    "SCHEMA_DISCOVERY_SKILL",
    "SEEN_BUG_CLASSES",
    "SHAPING_COMPONENTS_V2",
    "ScenarioSpecV2",
    "SkillDoc",
    "StandaloneWarehouseEpisodeV2",
    "TRACKED_QUERY_FILES",
    "TRAINING_DOMAINS",
    "ToolResult",
    "ToolUsageStats",
    "VerificationResultV2",
    "build_system_prompt_v2",
    "compute_required_skills",
    "generate_scenario_v2",
    "get_domain",
    "grade_workspace_v2",
    "grader_fingerprint",
    "resolve_clarity_and_greenfield",
    "verify_query_sql_v2",
]
