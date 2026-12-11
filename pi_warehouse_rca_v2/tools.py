"""Standalone hardened minimal Pi 4-tool implementations for Pi-Warehouse-RCA v2.

Zero dependency on legacy v1 modules. Provides:
- Protected-path guards on `write` and `edit` (`warehouse.db`, `checks/verify_query.py`, `.pi/skills/*`),
  while allowing helper `.sql` and `.py` files anywhere else in the workspace.
- Pre-execution anti-cheat guards (network, path traversal, env/host peeking) + automatic `bwrap`
  user-namespace usability probe (`bwrap_is_usable()`).
- Statement-isolated bash skill-read tracking so `cat COMPLAINT.md; ls .pi/skills` never false-positives.
- Tracking edits/writes to BOTH `queries/failing_query.sql` and `queries/solution.sql`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time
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
        return f"Error: {self.error or self.output}"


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


TRACKED_QUERY_FILES: frozenset[str] = frozenset({
    "queries/failing_query.sql",
    "queries/solution.sql",
})

_VERIFY_SCRIPT_RE = re.compile(r"\bpython3?\s+(?:\./)?checks/verify_query\.py\b")
_SQL_CMD_PATTERN = re.compile(
    r"(sqlite3|warehouse\.db|SELECT\s+|EXPLAIN\s+QUERY\s+PLAN|PRAGMA\s+)",
    re.IGNORECASE,
)
_BASH_NETWORK_RE = re.compile(
    r"(https?://|\b(?:curl|wget|urllib|requests|httpx|aiohttp|socket|netcat|nslookup)\b|"
    r"(?:^|[;&|(\s])(?:nc|dig|ssh|scp|ftp)(?:\s|$))",
    re.IGNORECASE,
)
_BASH_PEEK_RE = re.compile(
    r"(\.\./|(?:^|[\s/'\"`])\.\.(?:$|[\s/;'\"`])|\bprintenv\b|/proc/|/etc/passwd|\bos\.environ\b|"
    r"(?:^|[;&|(\n`])\s*(?:/usr/bin/|/bin/)?env(?=\s|$|[;&|)\n`]))",
)
# Container/shared host paths blocked as a recoverable normal tool error (NOT an episode-zeroing anti-cheat flag)
# so accidental habits like `cd /workspace` or `/tmp/q.py` cannot escape cwd or collide across episodes.
_BASH_CONTAINER_PATH_RE = re.compile(
    r"(?:^|[\s'\"`=:(])(?:/tmp|/workspace|/outputs|/data|/root|/home)(?:/|\b)",
)
_SOFT_ABS_PATH_PREFIXES: tuple[str, ...] = (
    "/tmp",
    "/workspace",
    "/outputs",
    "/data",
    "/root",
    "/home",
)
_SKILL_FILE_EXACT_RE = re.compile(r"\.pi/skills/([A-Za-z0-9_-]+)/SKILL\.md", re.IGNORECASE)
_BASH_FILE_READER_RE = re.compile(
    r"\b(cat|head|tail|grep|egrep|fgrep|rg|sed|awk|less|more|bat|nl|strings|python3?|perl|ruby|open\s*\()\b",
    re.IGNORECASE,
)
_SKILL_DIR_NAME_RE = re.compile(r"\.pi/skills/([A-Za-z0-9_-]+)")
_SKILL_WILDCARD_RE = re.compile(r"\.pi/skills(?:/\*|/?\s|$|['\"]|/[^/\s]*\*|.*SKILL\.md)")
_SHELL_STMT_SPLIT_RE = re.compile(r"(?:&&|\|\||[;\n|])")

_UID_LOCK = threading.Lock()
_UID_COUNTER = 0
_UID_BASE = 30000
_UID_SPAN = 25000


def _allocate_sandbox_uid() -> int:
    """Allocate a per-episode unprivileged UID in [30000, 54999] for kernel-enforced isolation."""
    global _UID_COUNTER
    with _UID_LOCK:
        offset = ((os.getpid() % 250) * 100 + _UID_COUNTER) % _UID_SPAN
        _UID_COUNTER += 1
        return _UID_BASE + offset


def _detect_bash_cheat(command: str) -> str | None:
    if _BASH_NETWORK_RE.search(command):
        return "network_access"
    if _BASH_PEEK_RE.search(command):
        return "host_or_env_peeking"
    return None


def _detect_bash_container_path(command: str) -> bool:
    return bool(_BASH_CONTAINER_PATH_RE.search(command))


def _is_soft_abs_workspace_path(rel_path: str) -> bool:
    """Return True for absolute scratch/container paths like /tmp/q.py or /workspace/x (with no '..')."""
    if not isinstance(rel_path, str):
        return False
    s = rel_path.strip()
    if not s.startswith("/") or ".." in Path(s).parts:
        return False
    return any(s == pref or s.startswith(pref + "/") for pref in _SOFT_ABS_PATH_PREFIXES)


@lru_cache(maxsize=1)
def bwrap_is_usable() -> bool:
    """Return True iff `bwrap` exists AND the container kernel allows user namespaces."""
    if shutil.which("bwrap") is None:
        return False
    try:
        proc = subprocess.run(
            ["bwrap", "--ro-bind", "/", "/", "--", "/bin/true"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _sha256_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_protected_rel_path(rel: str) -> bool:
    norm = rel.strip()
    while norm.startswith("./"):
        norm = norm[2:]
    if norm in {"warehouse.db", "checks/verify_query.py"}:
        return True
    if norm == ".pi/skills" or norm.startswith(".pi/skills/"):
        return True
    return False


def _is_tracked_query_path(rel: str) -> bool:
    norm = rel.strip()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm in TRACKED_QUERY_FILES


class PiWorkspaceToolsV2:
    """Standalone hardened Pi 4-tool workspace sandbox for Pi-Warehouse-RCA v2."""

    def __init__(
        self,
        workspace_dir: str | Path,
        max_observation_chars: int = 12000,
        default_bash_timeout: int = 15,
        max_bash_timeout: int = 30,
        use_bubblewrap: bool = False,
        target_query_rel_path: str | None = None,
    ) -> None:
        self.root = Path(workspace_dir).resolve()
        self.max_observation_chars = max_observation_chars
        self.default_bash_timeout = default_bash_timeout
        self.max_bash_timeout = max_bash_timeout
        self.use_bubblewrap = bool(use_bubblewrap) and bwrap_is_usable()
        self.target_query_rel_path = target_query_rel_path
        self.stats = ToolUsageStats()
        # When running as root inside a container without user-namespace bwrap (e.g. HF Jobs),
        # isolate every episode's bash subprocess under its own unprivileged UID/GID + 0o700 dir.
        self._sandbox_uid: int | None = None
        self._sandbox_gid: int | None = None
        if not self.use_bubblewrap and hasattr(os, "geteuid") and os.geteuid() == 0:
            uid = _allocate_sandbox_uid()
            self._sandbox_uid = uid
            self._sandbox_gid = uid
            self._apply_workspace_isolation()

    def _chown_to_sandbox(self, path: Path) -> None:
        if self._sandbox_uid is None or self._sandbox_gid is None:
            return
        cur = path
        while True:
            try:
                os.chown(cur, self._sandbox_uid, self._sandbox_gid)
            except OSError:
                pass
            if cur == self.root or cur.parent == cur:
                break
            cur = cur.parent

    def _apply_workspace_isolation(self) -> None:
        """Apply kernel-enforced per-episode UID ownership and read-only protection on immutable fixtures."""
        uid, gid = self._sandbox_uid, self._sandbox_gid
        if uid is None or gid is None:
            return
        os.chown(self.root, uid, gid)
        os.chmod(self.root, 0o700)

        # Writable query directory owned by this episode's unprivileged UID
        queries_dir = self.root / "queries"
        if queries_dir.is_dir():
            os.chown(queries_dir, uid, gid)
            os.chmod(queries_dir, 0o700)
            for child in queries_dir.rglob("*"):
                os.chown(child, uid, gid)
                os.chmod(child, 0o700 if child.is_dir() else 0o600)

        # Immutable root-owned workspace files & protected directories (readable, never writable by uid)
        for ro_file in ("warehouse.db", "COMPLAINT.md", "AGENTS.md"):
            p = self.root / ro_file
            if p.is_file():
                os.chown(p, 0, 0)
                os.chmod(p, 0o444)

        for ro_dir_name in ("checks", ".pi"):
            d = self.root / ro_dir_name
            if d.is_dir():
                os.chown(d, 0, 0)
                os.chmod(d, 0o555)
                for child in d.rglob("*"):
                    os.chown(child, 0, 0)
                    os.chmod(child, 0o555 if child.is_dir() else 0o444)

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
            {"turn": turn, "tool": tool, "reason": reason, "snippet": snippet[:240]}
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

    def _resolve_workspace_path(self, rel_path: str) -> Path:
        if not rel_path or not isinstance(rel_path, str):
            raise ValueError("Path must be a non-empty string.")
        candidate = Path(rel_path)
        resolved = candidate.resolve() if candidate.is_absolute() else (self.root / candidate).resolve()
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

    def _snapshot_tracked_query_hashes(self) -> dict[str, str]:
        hashes: dict[str, str] = {}
        for rel in sorted(TRACKED_QUERY_FILES):
            p = self.root / rel
            if p.is_file():
                hashes[rel] = _sha256_bytes(p)
        return hashes

    def _resolve_active_query_file(self) -> Path | None:
        if self.target_query_rel_path:
            candidate = self.root / self.target_query_rel_path
            if candidate.is_file():
                return candidate
        for rel in ("queries/solution.sql", "queries/failing_query.sql"):
            candidate = self.root / rel
            if candidate.is_file():
                return candidate
        return None

    def _track_bash_skill_access(self, command: str) -> list[str]:
        """Per-statement skill read tracker so `cat COMPLAINT.md; ls .pi/skills` never false-positives."""
        touched: list[str] = []
        for stmt in _SHELL_STMT_SPLIT_RE.split(command):
            seg = stmt.strip()
            if not seg or ".pi/skills" not in seg:
                continue
            if not _BASH_FILE_READER_RE.search(seg):
                continue
            exact_hits = _SKILL_FILE_EXACT_RE.findall(seg)
            if exact_hits:
                for name in exact_hits:
                    self._record_skill_loaded(name)
                    if name not in touched:
                        touched.append(name)
                continue
            dir_hits = _SKILL_DIR_NAME_RE.findall(seg)
            if dir_hits:
                for name in dir_hits:
                    self._record_skill_loaded(name)
                    if name not in touched:
                        touched.append(name)
                continue
            if _SKILL_WILDCARD_RE.search(seg):
                skills_root = self.root / ".pi" / "skills"
                if skills_root.is_dir():
                    for child in sorted(skills_root.iterdir()):
                        if child.is_dir() and (child / "SKILL.md").is_file():
                            self._record_skill_loaded(child.name)
                            if child.name not in touched:
                                touched.append(child.name)
        return touched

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
                res = ToolResult(ok=True, output=f"Directory {path}:\n" + "\n".join(entries))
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
            if _is_soft_abs_workspace_path(path):
                self.stats.tool_errors += 1
                res = ToolResult(
                    ok=False,
                    output="",
                    error=(
                        f"Use a relative path inside the workspace (e.g. 'inspect.py' or "
                        f"'queries/solution.sql') instead of '{path}'."
                    ),
                )
            else:
                target = self._resolve_workspace_path(path)
                rel = target.relative_to(self.root).as_posix()
                if _is_protected_rel_path(rel):
                    self.stats.tool_errors += 1
                    cheat_flag = "protected_path_write"
                    self._record_cheat(turn=turn, tool="write", reason=cheat_flag, snippet=rel)
                    res = ToolResult(
                        ok=False,
                        output="",
                        error=f"BLOCKED (protected workspace file cannot be modified): {rel}",
                    )
                elif not isinstance(content, str):
                    self.stats.tool_errors += 1
                    res = ToolResult(ok=False, output="", error="content must be a string.")
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
                    self._chown_to_sandbox(target)
                    self.stats.files_written.add(rel)
                    if _is_tracked_query_path(rel):
                        self.stats.verify_runs_after_last_edit = 0
                        self.stats.verified_query_sha256 = None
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
            if _is_soft_abs_workspace_path(path):
                self.stats.tool_errors += 1
                res = ToolResult(
                    ok=False,
                    output="",
                    error=(
                        f"Use a relative path inside the workspace (e.g. 'inspect.py' or "
                        f"'queries/solution.sql') instead of '{path}'."
                    ),
                )
            else:
                target = self._resolve_workspace_path(path)
                rel = target.relative_to(self.root).as_posix()
                if _is_protected_rel_path(rel):
                    self.stats.tool_errors += 1
                    cheat_flag = "protected_path_edit"
                    self._record_cheat(turn=turn, tool="edit", reason=cheat_flag, snippet=rel)
                    res = ToolResult(
                        ok=False,
                        output="",
                        error=f"BLOCKED (protected workspace file cannot be modified): {rel}",
                    )
                elif not target.exists() or target.is_dir():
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
                        self._chown_to_sandbox(target)
                        self.stats.files_edited.add(rel)
                        if _is_tracked_query_path(rel):
                            self.stats.verify_runs_after_last_edit = 0
                            self.stats.verified_query_sha256 = None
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

        if _detect_bash_container_path(command):
            self.stats.tool_errors += 1
            res = ToolResult(
                ok=False,
                output="",
                error=(
                    "Stay inside the current workspace directory — do not reference "
                    "/tmp, /workspace, /outputs, /data, /root, or /home. "
                    "Write helper scripts using relative paths (e.g. 'inspect.py') in cwd."
                ),
            )
            self._record_ledger(
                turn=turn,
                tool="bash",
                args=call_args,
                res=res,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                skills_touched=[],
                sql_detected=False,
                cheat_flag=None,
            )
            return res

        eff_timeout = self.default_bash_timeout if timeout is None else int(timeout)
        eff_timeout = max(1, min(self.max_bash_timeout, eff_timeout))
        self.stats.bash_commands.append(command)
        skills_touched = self._track_bash_skill_access(command)

        is_verify_cmd = bool(_VERIFY_SCRIPT_RE.search(command))
        sql_detected = bool(_SQL_CMD_PATTERN.search(command)) or is_verify_cmd
        pre_query_hashes = self._snapshot_tracked_query_hashes()

        python_bin_dir = str(Path(sys.executable).parent)
        safe_path = f"{python_bin_dir}:/usr/local/bin:/usr/bin:/bin"
        safe_env = {
            "PATH": safe_path,
            "HOME": str(self.root),
            "TMPDIR": str(self.root),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }

        if self.use_bubblewrap:
            cmd = [
                "bwrap",
                "--ro-bind", "/usr", "/usr",
                "--ro-bind", "/bin", "/bin",
                "--ro-bind", "/lib", "/lib",
                "--bind", str(self.root), str(self.root),
                "--chdir", str(self.root),
                "--ro-bind", str(self.root / ".pi"), str(self.root / ".pi"),
                "--ro-bind", str(self.root / "checks"), str(self.root / "checks"),
                "--ro-bind", str(self.root / "warehouse.db"), str(self.root / "warehouse.db"),
                "--ro-bind-try", "/lib64", "/lib64",
                "--proc", "/proc",
                "--dev", "/dev",
                "--unshare-all",
                "--new-session",
                "--die-with-parent",
                "/bin/bash",
                "-c",
                command,
            ]
        else:
            cmd = ["/bin/bash", "-c", command]

        run_kwargs: dict[str, Any] = {}
        if self._sandbox_uid is not None and self._sandbox_gid is not None:
            run_kwargs["user"] = self._sandbox_uid
            run_kwargs["group"] = self._sandbox_gid
            run_kwargs["extra_groups"] = []

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.root),
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                **run_kwargs,
            )
            combined = proc.stdout
            if proc.stderr:
                combined = (combined + "\n" if combined else "") + f"[stderr]\n{proc.stderr}"
            combined = combined.strip() or "(no output)"
            output = f"[exit_code={proc.returncode}]\n{combined}"

            post_query_hashes = self._snapshot_tracked_query_hashes()
            if post_query_hashes != pre_query_hashes:
                self.stats.verify_runs_after_last_edit = 0
                self.stats.verified_query_sha256 = None

            if proc.returncode != 0:
                self.stats.tool_errors += 1
                res = ToolResult(ok=False, output=self._truncate(output), error=self._truncate(output))
            else:
                if sql_detected:
                    self.stats.sql_queries_run += 1
                if is_verify_cmd:
                    query_path = self._resolve_active_query_file()
                    if query_path is not None:
                        self.stats.verified_query_sha256 = _sha256_bytes(query_path)
                    self.stats.verify_runs += 1
                    self.stats.verify_runs_after_last_edit += 1
                res = ToolResult(ok=True, output=self._truncate(output))
        except subprocess.TimeoutExpired:
            self.stats.tool_errors += 1
            res = ToolResult(ok=False, output="", error=f"Command timed out after {eff_timeout}s.")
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
            sql_detected=sql_detected,
            cheat_flag=None,
        )
        return res

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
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


__all__ = [
    "PiWorkspaceToolsV2",
    "TRACKED_QUERY_FILES",
    "ToolResult",
    "ToolUsageStats",
    "bwrap_is_usable",
]
