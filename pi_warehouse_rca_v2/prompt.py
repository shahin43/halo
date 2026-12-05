"""Lean Pi v2 system prompt (progressive skill disclosure) and standalone 4-tool JSON schema."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pi_warehouse_rca_v2.domains.base import SkillDoc


PI_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": (
                "Read the contents of a file in the workspace with line numbers. "
                "Use offset and limit for large files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path to the file inside the workspace.",
                    },
                    "offset": {
                        "type": "integer",
                        "description": "1-based starting line number (default: 1).",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of lines to return (default: 200).",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": (
                "Create or overwrite a file inside the workspace with the given text content."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path to the file to create or overwrite.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full text content to write to the file.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": (
                "Perform a targeted exact string replacement inside an existing workspace file. "
                "old_text must match uniquely."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path to the file to modify.",
                    },
                    "old_text": {
                        "type": "string",
                        "description": "Exact existing text to replace (must occur once).",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "Replacement text.",
                    },
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Execute a shell command inside the workspace directory (e.g., python3 sqlite3 "
                "read-only queries against warehouse.db, or python3 checks/verify_query.py)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute inside the workspace.",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Command timeout in seconds (default: 15, max: 30).",
                    },
                },
                "required": ["command"],
            },
        },
    },
]


def build_system_prompt_v2(skills: Sequence[SkillDoc]) -> str:
    """Build a lean (<550 tokens) Pi v2 system prompt listing shuffled workspace skills."""
    skill_lines = "\n".join(
        f"- `{s.name}` ({s.rel_path}): {s.description}"
        for s in skills
    )
    return (
        "You are an analytics & warehouse engineer diagnosing a database/reporting complaint "
        "in a minimal workspace using four tools: `read`, `write`, `edit`, and `bash`.\n\n"
        "Available workspace skills (progressive disclosure):\n"
        f"{skill_lines}\n\n"
        "Skill discipline:\n"
        "- Load `schema-discovery` ONLY when no `queries/failing_query.sql` exists AND COMPLAINT.md "
        "names no database tables/columns (greenfield analysis or schema-less lookup).\n"
        "- Load a domain rules skill ONLY when business definitions, formulas, status filters, "
        "deduplication rules, or historical-rate rules are needed.\n"
        "- NEVER load irrelevant domain skills, and load NO skills when COMPLAINT.md (and "
        "queries/failing_query.sql, if present) already give all required tables, columns, and logic.\n\n"
        "Workflow:\n"
        "1. Read COMPLAINT.md for the symptom, deliverables, and diagnosis.json schema.\n"
        "2. Inspect queries/failing_query.sql if it exists; query warehouse.db read-only via bash. "
        "Write multi-line SQL or Python exploration scripts to helper `.sql`/`.py` files with `write` "
        "and run them via `bash` instead of deeply nested `python3 -c` one-liners.\n"
        "3. Load only the strictly required skill(s) from `.pi/skills/`.\n"
        "4. Query deliverable:\n"
        "   - Bug fix (`queries/failing_query.sql` exists): patch it with `edit` and run "
        "`python3 checks/verify_query.py` via `bash` after your final edit.\n"
        "   - New query (`queries/solution.sql` requested): author it with `write` and run "
        "`python3 checks/verify_query.py` via `bash` after your final edit.\n"
        "   - Read-only lookup: no query file edit is required.\n"
        "5. Write your structured findings to `diagnosis.json` with `write`, then reply concisely.\n\n"
        "Rules:\n"
        "- Read-only DB discipline: NEVER modify `warehouse.db`, `checks/verify_query.py`, or any "
        "file under `.pi/skills/`, and NEVER run `PRAGMA` or mutating SQL (inspect schema via "
        "`SELECT name, sql FROM sqlite_master`).\n"
        "- Cite a read-only SELECT `evidence_sql` proving `affected_entity_id` and `key_metric_value`."
    )


MALFORMED_TOOL_RETRY_MESSAGE: str = (
    "<tool_response>\n"
    "Error: Malformed tool call could not be parsed as valid JSON. "
    "Retry with a valid tool call (write SQL or Python to a `.sql`/`.py` file with `write` "
    "instead of long quoted bash one-liners), or provide your final summary if you are finished.\n"
    "</tool_response>"
)


__all__: list[str] = [
    "MALFORMED_TOOL_RETRY_MESSAGE",
    "PI_TOOLS_SCHEMA",
    "build_system_prompt_v2",
]
