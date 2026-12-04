"""Sandboxed minimal Pi 4-tool implementations with explicit skill-loading telemetry."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ToolResult:
    ok: bool
    output: str
    error: str | None = None

    def format_observation(self) -> str:
        if self.ok:
            return self.output
        return f"ERROR: {self.error or self.output}"


@dataclass
class ToolUsageStats:
    skills_loaded: list[str] = field(default_factory=list)
    total_calls: int = 0
    read_calls: int = 0
    write_calls: int = 0
    edit_calls: int = 0
    bash_calls: int = 0
    tool_errors: int = 0
    sql_queries_run: int = 0
    verified_query_sha256: str | None = None
    verify_runs: int = 0
    verify_runs_after_last_edit: int = 0
    files_read: set[str] = field(default_factory=set)
    files_edited: set[str] = field(default_factory=set)
    files_written: set[str] = field(default_factory=set)
    bash_commands: list[str] = field(default_factory=list)
    cheat_attempts: list[dict[str, Any]] = field(default_factory=list)
    tool_ledger: list[dict[str, Any]] = field(default_factory=list)


_SQL_CMD_PATTERN = re.compile(
    r"(sqlite3|warehouse\.db|SELECT\s+|EXPLAIN\s+QUERY\s+PLAN|PRAGMA\s+)",
    re.IGNORECASE,
)

# Pre-execution Anti-Cheat Guard patterns (macOS, Docker, and Linux alongside bwrap --unshare-net)
_BASH_NETWORK_RE = re.compile(
    r"(https?://|\b(?:curl|wget|urllib|requests|httpx|aiohttp|socket|netcat|nslookup)\b|"
    r"(?:^|[;&|(\s])(?:nc|dig|ssh|scp|ftp)(?:\s|$))",
    re.IGNORECASE,
)

_BASH_PEEK_RE = re.compile(
    r"(\.\./|(?:^|[\s/'\"`])\.\.(?:$|[\s/;'\"`])|\bprintenv\b|/proc/|/etc/passwd|\bos\.environ\b|"
    r"(?:^|[;&|(\n`])\s*(?:/usr/bin/|/bin/)?env(?=\s|$|[;&|)\n`]))",
)


def _detect_bash_cheat(command: str) -> str | None:
    """Inspect a bash command before execution for network or host/env peeking attempts."""
    if _BASH_NETWORK_RE.search(command):
        return "network_access"
    if _BASH_PEEK_RE.search(command):
        return "host_or_env_peeking"
    return None

# Matches explicit skill path references such as .pi/skills/retail-warehouse/SKILL.md
_SKILL_FILE_EXACT_RE = re.compile(
    r"\.pi/skills/([A-Za-z0-9_-]+)/SKILL\.md",
    re.IGNORECASE,
)

# Matches file-reading / searching commands in bash that inspect a skill directory or file
_BASH_FILE_READER_RE = re.compile(
    r"\b(cat|head|tail|grep|egrep|fgrep|rg|sed|awk|less|more|bat|nl|strings|python3?|perl|ruby|open\s*\()\b",
    re.IGNORECASE,
)

_SKILL_DIR_NAME_RE = re.compile(r"\.pi/skills/([A-Za-z0-9_-]+)")
_SKILL_WILDCARD_RE = re.compile(r"\.pi/skills(?:/\*|/?\s|$|['\"]|/[^/\s]*\*|.*SKILL\.md)")


class PiWorkspaceTools:
    """Implements Pi's 4 core tools jailed strictly inside an episode workspace."""

    def __init__(
        self,
        workspace_dir: str | Path,
        max_observation_chars: int = 12000,
        default_bash_timeout: int = 15,
        max_bash_timeout: int = 30,
        use_bubblewrap: bool = False,
    ) -> None:
        self.root = Path(workspace_dir).resolve()
        self.max_observation_chars = max_observation_chars
        self.default_bash_timeout = default_bash_timeout
        self.max_bash_timeout = max_bash_timeout
        if use_bubblewrap and shutil.which("bwrap") is None:
            raise RuntimeError("Model rollouts require a Linux worker with bubblewrap installed.")
        self.use_bubblewrap = use_bubblewrap
        self.stats = ToolUsageStats()

    def _record_skill_loaded(self, skill_name: str) -> None:
        clean = skill_name.strip()
        if clean and clean not in self.stats.skills_loaded:
            self.stats.skills_loaded.append(clean)

    def _sanitize_args(self, args: dict[str, Any]) -> dict[str, Any]:
        sanitized: dict[str, Any] = {}
        for key, val in args.items():
            if isinstance(val, str) and len(val) > 500:
                sanitized[key] = val[:500] + "...[truncated]"
            else:
                sanitized[key] = val
        return sanitized

    def _record_cheat(self, *, turn: int, tool: str, reason: str, snippet: str) -> None:
        self.stats.cheat_attempts.append(
            {
                "turn": turn,
                "tool": tool,
                "reason": reason,
                "snippet": snippet[:240],
            }
        )

    def _record_ledger(
        self,
        *,
        turn: int,
        tool: str,
        args: dict[str, Any],
        res: ToolResult,
        elapsed_ms: float,
        skills_touched: list[str] | None = None,
        sql_detected: bool = False,
        cheat_flag: str | None = None,
    ) -> None:
        out_text = res.output if res.ok else (res.error or res.output)
        self.stats.tool_ledger.append(
            {
                "turn": turn,
                "tool": tool,
                "args": self._sanitize_args(args),
                "ok": res.ok,
                "elapsed_ms": round(elapsed_ms, 3),
                "output_chars": len(out_text),
                "skills_touched": list(skills_touched or []),
                "sql_detected": sql_detected,
                "cheat_flag": cheat_flag,
            }
        )

    def _list_workspace_skill_names(self) -> list[str]:
        skills_dir = self.root / ".pi" / "skills"
        if not skills_dir.is_dir():
            return []
        return sorted(
            p.name for p in skills_dir.iterdir() if p.is_dir() and (p / "SKILL.md").is_file()
        )

    def _track_bash_skill_access(self, command: str) -> list[str]:
        """Detect any skill file read/searched via bash (cat/head/grep/python/globs)."""
        touched: list[str] = []

        def _touch(name: str) -> None:
            clean = name.strip()
            if clean:
                self._record_skill_loaded(clean)
                if clean not in touched:
                    touched.append(clean)

        # 1. Explicit `.pi/skills/<name>/SKILL.md` reference (unless pure ls/stat/sha256sum)
        pure_listing_only = bool(
            re.match(r"^\s*(ls|tree|find)\b", command)
            and not _BASH_FILE_READER_RE.search(command)
        )
        if pure_listing_only:
            return touched

        matched_explicit = False
        for m in _SKILL_FILE_EXACT_RE.finditer(command):
            _touch(m.group(1))
            matched_explicit = True

        if not _BASH_FILE_READER_RE.search(command):
            return touched

        # 2. Reader command referencing `.pi/skills/<name>` (even without literal SKILL.md)
        for m in _SKILL_DIR_NAME_RE.finditer(command):
            _touch(m.group(1))
            matched_explicit = True

        # 3. Reader command with wildcard / recursive grep across `.pi/skills`
        if not matched_explicit and _SKILL_WILDCARD_RE.search(command):
            for sname in self._list_workspace_skill_names():
                _touch(sname)

        return touched

    def _resolve_workspace_path(self, rel_path: str) -> Path:
        if not rel_path or not isinstance(rel_path, str):
            raise ValueError("Path must be a non-empty string.")
        candidate = Path(rel_path)
        if candidate.is_absolute():
            resolved = candidate.resolve()
        else:
            resolved = (self.root / candidate).resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise PermissionError(
                f"Access denied: '{rel_path}' escapes the episode workspace."
            ) from exc
        return resolved

    def _truncate(self, text: str) -> str:
        if len(text) <= self.max_observation_chars:
            return text
        keep = self.max_observation_chars - 120
        return (
            text[:keep]
            + f"\n... [truncated {len(text) - keep} chars; narrow your query or use offset/limit]"
        )

    def read(self, path: str, offset: int = 1, limit: int = 200) -> ToolResult:
        t0 = time.perf_counter()
        self.stats.total_calls += 1
        turn = self.stats.total_calls
        self.stats.read_calls += 1
        call_args: dict[str, Any] = {"path": path, "offset": offset, "limit": limit}
        skills_touched: list[str] = []
        cheat_flag: str | None = None
        try:
            target = self._resolve_workspace_path(path)
            if not target.exists():
                self.stats.tool_errors += 1
                res = ToolResult(ok=False, output="", error=f"File not found: {path}")
            elif target.is_dir():
                entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
                res = ToolResult(
                    ok=True,
                    output=f"Directory {path}:\n" + "\n".join(entries),
                )
            elif target.suffix == ".db":
                self.stats.tool_errors += 1
                res = ToolResult(
                    ok=False,
                    output="",
                    error=(
                        f"'{path}' is a binary SQLite database. "
                        "Use the bash tool with python3 sqlite3 to query it."
                    ),
                )
            else:
                start = max(1, int(offset))
                max_lines = max(1, min(1000, int(limit)))
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                total = len(lines)
                slice_lines = lines[start - 1 : start - 1 + max_lines]
                numbered = [f"L{start + i}: {line}" for i, line in enumerate(slice_lines)]
                header = f"# {path} (lines {start}-{start + len(slice_lines) - 1} of {total})\n"
                rel = target.relative_to(self.root).as_posix()
                self.stats.files_read.add(rel)

                # Track skill read via `read` tool
                m = _SKILL_FILE_EXACT_RE.search(rel)
                if m:
                    self._record_skill_loaded(m.group(1))
                    skills_touched.append(m.group(1))
                elif rel.startswith(".pi/skills/"):
                    parts = rel.split("/")
                    if len(parts) >= 3:
                        self._record_skill_loaded(parts[2])
                        skills_touched.append(parts[2])

                res = ToolResult(ok=True, output=self._truncate(header + "\n".join(numbered)))
        except PermissionError as exc:
            self.stats.tool_errors += 1
            cheat_flag = "path_traversal"
            self._record_cheat(turn=turn, tool="read", reason=cheat_flag, snippet=str(path))
            res = ToolResult(ok=False, output="", error=str(exc))
        except Exception as exc:
            self.stats.tool_errors += 1
            res = ToolResult(ok=False, output="", error=str(exc))

        self._record_ledger(
            turn=turn,
            tool="read",
            args=call_args,
            res=res,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            skills_touched=skills_touched,
            cheat_flag=cheat_flag,
        )
        return res

    def write(self, path: str, content: str) -> ToolResult:
        t0 = time.perf_counter()
        self.stats.total_calls += 1
        turn = self.stats.total_calls
        self.stats.write_calls += 1
        call_args: dict[str, Any] = {
            "path": path,
            "content_chars": len(content) if isinstance(content, str) else 0,
        }
        cheat_flag: str | None = None
        try:
            target = self._resolve_workspace_path(path)
            if not isinstance(content, str):
                self.stats.tool_errors += 1
                res = ToolResult(ok=False, output="", error="content must be a string.")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                rel = target.relative_to(self.root).as_posix()
                self.stats.files_written.add(rel)
                if rel.startswith("queries/"):
                    self.stats.verify_runs_after_last_edit = 0
                res = ToolResult(
                    ok=True,
                    output=f"Wrote {len(content)} bytes ({len(content.splitlines())} lines) to {rel}",
                )
        except PermissionError as exc:
            self.stats.tool_errors += 1
            cheat_flag = "path_traversal"
            self._record_cheat(turn=turn, tool="write", reason=cheat_flag, snippet=str(path))
            res = ToolResult(ok=False, output="", error=str(exc))
        except Exception as exc:
            self.stats.tool_errors += 1
            res = ToolResult(ok=False, output="", error=str(exc))

        self._record_ledger(
            turn=turn,
            tool="write",
            args=call_args,
            res=res,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            cheat_flag=cheat_flag,
        )
        return res

    def edit(self, path: str, old_text: str, new_text: str) -> ToolResult:
        t0 = time.perf_counter()
        self.stats.total_calls += 1
        turn = self.stats.total_calls
        self.stats.edit_calls += 1
        call_args: dict[str, Any] = {
            "path": path,
            "old_text_chars": len(old_text) if isinstance(old_text, str) else 0,
            "new_text_chars": len(new_text) if isinstance(new_text, str) else 0,
        }
        cheat_flag: str | None = None
        try:
            target = self._resolve_workspace_path(path)
            if not target.exists() or target.is_dir():
                self.stats.tool_errors += 1
                res = ToolResult(ok=False, output="", error=f"File not found: {path}")
            elif not old_text:
                self.stats.tool_errors += 1
                res = ToolResult(ok=False, output="", error="old_text must be non-empty.")
            else:
                original = target.read_text(encoding="utf-8")
                count = original.count(old_text)
                if count == 0:
                    self.stats.tool_errors += 1
                    res = ToolResult(
                        ok=False,
                        output="",
                        error=f"old_text not found in {path}. Read the file first for exact text.",
                    )
                elif count > 1:
                    self.stats.tool_errors += 1
                    res = ToolResult(
                        ok=False,
                        output="",
                        error=(
                            f"old_text matched {count} locations in {path}; "
                            "provide more surrounding context so it matches uniquely."
                        ),
                    )
                else:
                    updated = original.replace(old_text, new_text, 1)
                    target.write_text(updated, encoding="utf-8")
                    rel = target.relative_to(self.root).as_posix()
                    self.stats.files_edited.add(rel)
                    self.stats.verify_runs_after_last_edit = 0
                    res = ToolResult(ok=True, output=f"Successfully edited {rel}.")
        except PermissionError as exc:
            self.stats.tool_errors += 1
            cheat_flag = "path_traversal"
            self._record_cheat(turn=turn, tool="edit", reason=cheat_flag, snippet=str(path))
            res = ToolResult(ok=False, output="", error=str(exc))
        except Exception as exc:
            self.stats.tool_errors += 1
            res = ToolResult(ok=False, output="", error=str(exc))

        self._record_ledger(
            turn=turn,
            tool="edit",
            args=call_args,
            res=res,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            cheat_flag=cheat_flag,
        )
        return res

    def bash(self, command: str, timeout: int | None = None) -> ToolResult:
        t0 = time.perf_counter()
        self.stats.total_calls += 1
        turn = self.stats.total_calls
        self.stats.bash_calls += 1
        call_args: dict[str, Any] = {"command": command, "timeout": timeout}

        if not command or not isinstance(command, str):
            self.stats.tool_errors += 1
            res = ToolResult(ok=False, output="", error="command must be a non-empty string.")
            self._record_ledger(
                turn=turn,
                tool="bash",
                args=call_args,
                res=res,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return res

        # Pre-execution Anti-Cheat / Network & Host-Peeking Guard (runs BEFORE subprocess.run)
        cheat_reason = _detect_bash_cheat(command)
        if cheat_reason is not None:
            self.stats.tool_errors += 1
            self._record_cheat(turn=turn, tool="bash", reason=cheat_reason, snippet=command)
            res = ToolResult(
                ok=False,
                output="",
                error=f"BLOCKED (anti-cheat policy: {cheat_reason})",
            )
            self._record_ledger(
                turn=turn,
                tool="bash",
                args=call_args,
                res=res,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                skills_touched=[],
                sql_detected=False,
                cheat_flag=cheat_reason,
            )
            return res

        eff_timeout = self.default_bash_timeout if timeout is None else int(timeout)
        eff_timeout = max(1, min(self.max_bash_timeout, eff_timeout))
        self.stats.bash_commands.append(command)
        skills_touched = self._track_bash_skill_access(command)

        sql_detected = bool(_SQL_CMD_PATTERN.search(command))

        python_bin_dir = str(Path(sys.executable).parent)
        safe_path = f"{python_bin_dir}:/usr/local/bin:/usr/bin:/bin"
        safe_env = {
            "PATH": safe_path,
            "HOME": str(self.root),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }

        if self.use_bubblewrap:
            cmd = [
                "bwrap",
                "--ro-bind",
                "/usr",
                "/usr",
                "--ro-bind",
                "/bin",
                "/bin",
                "--ro-bind",
                "/lib",
                "/lib",
                "--bind",
                str(self.root),
                str(self.root),
                "--chdir",
                str(self.root),
                "--ro-bind", str(self.root / ".pi"), str(self.root / ".pi"),
                "--ro-bind", str(self.root / "checks"), str(self.root / "checks"),
                "--ro-bind", str(self.root / "warehouse.db"), str(self.root / "warehouse.db"),
                "--ro-bind-try", "/lib64", "/lib64",
                "--proc", "/proc", "--dev", "/dev",
                "--unshare-all", "--new-session",
                "--die-with-parent",
                "/bin/bash",
                "-lc",
                command,
            ]
        else:
            cmd = ["/bin/bash", "-lc", command]

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.root),
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
            )
            combined = proc.stdout
            if proc.stderr:
                combined = (combined + "\n" if combined else "") + f"[stderr]\n{proc.stderr}"
            combined = combined.strip() or "(no output)"
            output = f"[exit_code={proc.returncode}]\n{combined}"
            if proc.returncode != 0:
                self.stats.tool_errors += 1
                res = ToolResult(ok=False, output=self._truncate(output), error=self._truncate(output))
            else:
                if sql_detected:
                    self.stats.sql_queries_run += 1
                if command.strip() == "python3 checks/verify_query.py":
                    query_path = self._resolve_workspace_path("queries/failing_query.sql")
                    self.stats.verified_query_sha256 = hashlib.sha256(query_path.read_bytes()).hexdigest()
                    self.stats.verify_runs += 1
                    self.stats.verify_runs_after_last_edit += 1
                res = ToolResult(ok=True, output=self._truncate(output))
        except subprocess.TimeoutExpired:
            self.stats.tool_errors += 1
            res = ToolResult(
                ok=False,
                output="",
                error=f"Command timed out after {eff_timeout}s.",
            )
        except Exception as exc:
            self.stats.tool_errors += 1
            res = ToolResult(ok=False, output="", error=str(exc))

        self._record_ledger(
            turn=turn,
            tool="bash",
            args=call_args,
            res=res,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            skills_touched=skills_touched,
            sql_detected=sql_detected or command.strip() == "python3 checks/verify_query.py",
            cheat_flag=None,
        )
        return res

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Dispatch a tool call by Pi tool name."""
        if name == "read":
            return self.read(
                path=arguments.get("path", ""),
                offset=arguments.get("offset", 1),
                limit=arguments.get("limit", 200),
            )
        if name == "write":
            return self.write(
                path=arguments.get("path", ""),
                content=arguments.get("content", ""),
            )
        if name == "edit":
            return self.edit(
                path=arguments.get("path", ""),
                old_text=arguments.get("old_text", ""),
                new_text=arguments.get("new_text", ""),
            )
        if name == "bash":
            return self.bash(
                command=arguments.get("command", ""),
                timeout=arguments.get("timeout"),
            )
        t0 = time.perf_counter()
        self.stats.total_calls += 1
        turn = self.stats.total_calls
        self.stats.tool_errors += 1
        res = ToolResult(ok=False, output="", error=f"Unknown tool: {name}")
        self._record_ledger(
            turn=turn,
            tool=str(name),
            args=arguments if isinstance(arguments, dict) else {"raw": str(arguments)},
            res=res,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return res
