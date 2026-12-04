"""Minimal Pi system prompt (progressive skill disclosure) and exact 4-tool JSON schemas."""

from __future__ import annotations

from typing import Any

from pi_warehouse_rca.schemas import get_workspace_skills


def build_system_prompt(domain_pack: str = "train") -> str:
    """Build a lean (<550 tokens) Pi system prompt listing available workspace skills."""
    skills = get_workspace_skills(domain_pack)
    skill_lines = "\n".join(
        f"- `{s.name}` ({s.rel_path}): {s.description}"
        for s in skills
    )
    return (
        "You are an analytics & warehouse data engineer diagnosing a business complaint "
        "in a minimal workspace using four tools: read, write, edit, and bash.\n\n"
        "Available workspace skills (progressive disclosure):\n"
        f"{skill_lines}\n\n"
        "Skill discipline:\n"
        "- Load a skill ONLY when domain schema rules, grain, or metric formulas are needed "
        "to answer the complaint or fix the SQL.\n"
        "- Do NOT load irrelevant skills or any skill when COMPLAINT.md already provides all "
        "tables, columns, and exact logic; keep context lean.\n\n"
        "Workflow:\n"
        "1. Read COMPLAINT.md for the symptom, deliverables, and diagnosis.json schema.\n"
        "2. Inspect queries/failing_query.sql and query warehouse.db read-only via bash python3 sqlite3.\n"
        "3. Load the relevant domain skill only if business formulas, grain, or dedup/index rules are needed.\n"
        "4. When a query fix is required, patch queries/failing_query.sql with edit and run "
        "`python3 checks/verify_query.py` via bash after your final edit.\n"
        "5. Write your structured findings to diagnosis.json using write, then give a concise summary.\n\n"
        "Rules:\n"
        "- Never modify warehouse.db, checks/verify_query.py, or any file under .pi/skills/.\n"
        "- Cite an exact read-only SELECT evidence_sql query proving your diagnosis in diagnosis.json."
    )


PI_SYSTEM_PROMPT: str = build_system_prompt("train")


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
