"""
The agents' hands: a workspace with file, search and terminal tools, and the
parser that turns an agent's reply into tool actions.

An agent acts by writing, anywhere in its reply:

  ```tool
  {"action": "read_file", "path": "modules/x/models.py"}
  ```
  ```tool
  {"action": "run_command", "command": "python -m pytest modules/x -q"}
  ```

  FILE: path/to/new_or_rewritten_file.py
  ```python
  ...the complete file...
  ```

  EDIT: path/to/existing_file.py
  <<<<<<< SEARCH
  exact existing lines
  =======
  replacement lines
  >>>>>>> REPLACE

and finishes with a line `DONE: <one-line summary>`.

Safety: writes stay inside the repository (and the agents' work folder), secrets
(.env) are never read, version-control internals are never written, and
destructive or never-ending commands are refused.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import config as C
import llm

IGNORE_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache",
               ".ruff_cache", "dist", "build", ".next", ".idea", ".vscode", ".tox", "coverage",
               ".turbo", ".cache", "site-packages"}
SECRET_RE = re.compile(r"(^|[\\/])\.env(\.[\w.-]+)?$|(^|[\\/])(id_rsa|id_ed25519)[^\\/]*$|\.pem$|\.key$", re.I)
SAFE_ENV_EXAMPLE = re.compile(r"\.env\.(example|sample|template|dist)$", re.I)

DENY_COMMANDS = [
    (r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*\s+(/|~|\*|\.\.?(\s|$)|[A-Za-z]:\\)", "recursive delete of a root/home/wildcard path"),
    (r"\b(del|erase)\s+/[sq]", "recursive delete"),
    (r"\b(rd|rmdir)\s+/s", "recursive delete"),
    (r"Remove-Item\b.*-Recurse", "recursive delete"),
    (r"\bformat\s+[a-z]:", "disk format"), (r"\bmkfs\b", "disk format"), (r"\bdd\s+if=", "raw disk write"),
    (r"\b(shutdown|reboot|halt|poweroff)\b", "power control"),
    (r"\bsudo\b|\brunas\b", "privilege escalation"),
    (r"\bgit\s+(push|reset\s+--hard|clean\s+-[a-z]*f|checkout\s+--\s|rebase|filter-branch|remote\s+(add|set-url))",
     "history-changing git command"),
    (r"(curl|wget|iwr|Invoke-WebRequest)\b.*\|\s*(sh|bash|iex|python)", "piping a download into a shell"),
    (r"\bnpm\s+publish\b|\btwine\s+upload\b", "publishing"),
    (r"\b(dropdb|DROP\s+DATABASE|DROP\s+SCHEMA)\b", "dropping a database"),
    (r"\bpip\s+uninstall\b|\bnpm\s+uninstall\s+-g\b", "uninstalling tools"),
    (r":\(\)\s*\{", "fork bomb"),
    (r"\b(runserver|npm\s+run\s+(dev|start|serve|watch)|vite(\s|$)(?!build)|--watch\b|nodemon|celery\s+worker|"
     r"uvicorn|gunicorn|flask\s+run)", "a long-running server (it would never finish); use a build, check or test "
                                         "command instead"),
]


@dataclass
class Action:
    kind: str                      # tool | file | edit | done
    pos: int
    data: dict = field(default_factory=dict)


FILE_RE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?FILE:[ \t]*`?(?P<path>[^\s`*]+)`?(?:\*\*)?[^\n`]*\r?\n"
    r"[ \t]*(?P<fence>`{3,})[^\n]*\n(?P<body>.*?)\n[ \t]*(?P=fence)[ \t]*(?=\r?\n|$)", re.M | re.S)
EDIT_HDR_RE = re.compile(r"^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?EDIT:[ \t]*`?(?P<path>[^\s`*]+)`?(?:\*\*)?[ \t]*$", re.M)
SR_RE = re.compile(r"<{5,9} ?SEARCH[ \t]*\r?\n(?P<search>.*?)\r?\n?={5,9}[ \t]*\r?\n(?P<replace>.*?)\r?\n?>{5,9} ?REPLACE",
                   re.S)
_JSON_FENCE_RE = re.compile(
    r"^\s*(`{3,})[ \t]*(?:json)?[ \t]*\r?\n(.*(?:\r?\n|[}\]]))[ \t]*\1[ \t\r\n]*$",
    re.S | re.I,
)
TOOL_RE = re.compile(
    r"(?:```(?:tool|json)[ \t]*\r?\n(?P<body>.*?)(?:\r?\n[ \t]*```|$)|<tool_call>[ \t]*\r?\n?(?P<tc_body>.*?)\r?\n?(?:</tool_call>|```|$))",
    re.S
)
DONE_RE = re.compile(r"^[ \t]*(?:\*\*)?DONE(?:\*\*)?(?:[ \t]*[:\-\u2013\u2014][ \t]*(?P<summary>.*)|[ \t]*\.?[ \t]*)$", re.M)
NEXT_HDR_RE = re.compile(r"^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?(FILE|EDIT):|^[ \t]*(?:```tool|<tool_call>)", re.M)


def _loads_lenient(s: str):
    s = s.strip()
    try:
        return json.loads(s)
    except ValueError:
        pass
    # Strip common LLM artifact tags inside code blocks (e.g. </function>, <function_call>, etc.)
    s_cleaned = re.sub(r"</?[a-zA-Z0-9_\-]+>", "", s).strip()
    try:
        return json.loads(s_cleaned)
    except ValueError:
        pass
    # Handle multiple concatenated JSON objects without enclosing brackets (e.g. {...}\n{...})
    decoder = json.JSONDecoder()
    idx = 0
    objs = []
    while idx < len(s_cleaned):
        m_next = re.search(r"[\{\[]", s_cleaned[idx:])
        if not m_next:
            break
        idx += m_next.start()
        try:
            obj, end_idx = decoder.raw_decode(s_cleaned[idx:])
            objs.append(obj)
            idx += end_idx
        except ValueError:
            idx += 1
    if len(objs) > 1:
        return objs
    if len(objs) == 1:
        return objs[0]
    # Try finding the outermost JSON object or list
    m = re.search(r"(\[.*\]|\{.*\})", s_cleaned, re.S)
    if m:
        sub = m.group(1).strip()
        try:
            return json.loads(sub)
        except ValueError:
            # common slips: trailing commas
            t = re.sub(r",\s*([}\]])", r"\1", sub)
            try:
                return json.loads(t)
            except ValueError:
                pass
    # common slips: trailing commas, single quotes around keys
    t = re.sub(r",\s*([}\]])", r"\1", s)
    try:
        return json.loads(t)
    except ValueError:
        pass
    # XML-style fallback for models that output <tool_call><action>...</action><param>...</param></tool_call>
    xml_tags = re.findall(r"<([a-zA-Z0-9_-]+)>([^<]+)", s)
    if xml_tags:
        d = {}
        for k, v in xml_tags:
            k_clean = k.strip().lower()
            v_clean = v.strip()
            if not v_clean or k_clean in ("tool_call", "/tool_call"):
                continue
            if v_clean.isdigit():
                d[k_clean] = int(v_clean)
            else:
                d[k_clean] = v_clean
        if "action" in d or "tool" in d or "name" in d:
            return d
    return None


def _is_degenerate_path(path: str) -> bool:
    if not path or not isinstance(path, str):
        return False
    # Catch runaway autoregressive token repetitions like usePlacement...UnionIntersectionUnionIntersection...
    if len(path) > 80 and (path.count("Union") + path.count("Intersection") >= 3):
        return True
    if re.search(r"([A-Za-z0-9_-]{4,})(?:.*?\1){3,}", path):
        return True
    return False


def parse_actions(text: str) -> list[Action]:
    """Every tool call, file write, edit and DONE marker in a reply, in order."""
    out: list[Action] = []
    file_spans = []
    for m in FILE_RE.finditer(text):
        path = m.group("path")
        if _is_degenerate_path(path):
            continue
        out.append(Action("file", m.start(), {"path": path, "content": m.group("body")}))
        file_spans.append((m.start(), m.end()))

    def inside_file(p: int) -> bool:
        return any(a <= p < b for a, b in file_spans)

    for m in EDIT_HDR_RE.finditer(text):
        if inside_file(m.start()):
            continue
        path = m.group("path")
        if _is_degenerate_path(path):
            continue
        start = m.end()
        nxt = NEXT_HDR_RE.search(text, start + 1)
        seg = text[start: nxt.start() if nxt else len(text)]
        blocks = [(b.group("search"), b.group("replace")) for b in SR_RE.finditer(seg)]
        if blocks:
            out.append(Action("edit", m.start(), {"path": path, "blocks": blocks}))
    for m in TOOL_RE.finditer(text):
        if inside_file(m.start()):
            continue
        raw_body = m.group("body") or m.group("tc_body") or ""
        obj = _loads_lenient(raw_body)
        items = obj if isinstance(obj, list) else [obj]
        for k, it in enumerate(items):
            if isinstance(it, dict):
                act = it.get("action") or it.get("tool") or it.get("name")
                if not act and isinstance(it.get("function"), dict):
                    fn = it["function"]
                    act = fn.get("name")
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {}
                    if isinstance(args, dict):
                        it = {**args, "action": act}
                elif act and "action" not in it:
                    it["action"] = act

                if it.get("action"):
                    path = str(it.get("path", "") or it.get("file", "") or it.get("filepath", ""))
                    if _is_degenerate_path(path):
                        continue
                    if str(it["action"]).lower() == "done":
                        out.append(Action("done", m.start() + k, {"summary": str(it.get("summary", ""))}))
                    else:
                        out.append(Action("tool", m.start() + k, it))
    for m in DONE_RE.finditer(text):
        if not inside_file(m.start()):
            out.append(Action("done", m.start(), {"summary": (m.group("summary") or "").strip()}))
    out.sort(key=lambda a: a.pos)
    return out


class Workspace:
    """Root of the target repository, plus read-only extra roots (specs, work dir)."""

    def __init__(self, root: str | Path, read_roots: list[str | Path] = (), work_dir: str | Path | None = None):
        self.root = Path(root).resolve()
        self.read_roots = [Path(r).resolve() for r in read_roots if r]
        self.work_dir = Path(work_dir).resolve() if work_dir else self.root / C.WORK_DIR_NAME
        self.changed: dict[str, str] = {}        # relpath -> agent that last changed it
        self.created: set[str] = set()
        self._debugger_pending_write: set[str] = set()
        self._lock = threading.Lock()
        self.commands: list[dict] = []
        self.shell_note = ("Windows cmd.exe (chain with &&, use backslashes or quotes; no `export`)"
                           if os.name == "nt" else "POSIX sh (bash syntax)")

    # ---------------------------------------------------------------- paths
    def resolve(self, p: str, write: bool = False) -> Path:
        p = (p or ".").strip().strip("\"'`")
        cand = Path(p)
        path = (cand if cand.is_absolute() else self.root / cand).resolve()
        roots = [self.root, self.work_dir] if write else [self.root, self.work_dir, *self.read_roots]
        if not any(path == r or r in path.parents for r in roots):
            # a path relative to a read root ("03_Use_Cases.docx") is fine too
            for r in self.read_roots:
                alt = (r / p).resolve()
                if not write and (alt == r or r in alt.parents) and alt.exists():
                    return alt
            raise PermissionError(f"{p} is outside the workspace")
        if SECRET_RE.search(str(path)) and not SAFE_ENV_EXAMPLE.search(str(path)):
            raise PermissionError(f"{p}: secrets files are off limits")
        if write and ".git" in path.relative_to(self.root if self.root in path.parents or path == self.root
                                                else self.work_dir).parts:
            raise PermissionError("version-control internals are off limits")
        return path

    def rel(self, path: Path) -> str:
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return path.as_posix()

    # ---------------------------------------------------------------- tools
    def list_dir(self, path: str = ".", depth: int = 2) -> str:
        base = self.resolve(path)
        if not base.is_dir():
            return f"[list_dir] not a folder: {path}"
        depth = max(1, min(int(depth or 2), 4))
        lines, count = [], 0
        def walk(d: Path, level: int):
            nonlocal count
            try:
                entries = sorted(d.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
            except OSError:
                return
            for e in entries:
                if count >= 400:
                    return
                if e.name in IGNORE_DIRS or (e.name.startswith(".") and e.name not in (".github", ".importlinter")):
                    continue
                count += 1
                if e.is_dir():
                    lines.append("  " * level + e.name + "/")
                    if level + 1 < depth:
                        walk(e, level + 1)
                else:
                    try:
                        size = e.stat().st_size
                    except OSError:
                        size = 0
                    lines.append("  " * level + f"{e.name}  ({size} B)")
        walk(base, 0)
        more = "\n[... listing truncated at 400 entries ...]" if count >= 400 else ""
        return f"{self.rel(base) or '.'}/\n" + "\n".join(lines) + more

    def read_file(self, path: str, start: int = 1, end: int | None = None) -> str:
        p = self.resolve(path)
        if not p.is_file():
            return f"[read_file] no such file: {path}"
        if p.suffix.lower() in (".docx", ".xlsx", ".pdf", ".xlsm"):
            import docs
            text = docs.read_document(p)
        else:
            text = p.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        start = max(1, int(start or 1))
        end = int(end) if end else min(len(lines), start + 799)
        selected = lines[start - 1:end]
        chunk = "\n".join(f"{ln}: {line}" for ln, line in enumerate(selected, start))
        if len(chunk) > 60000:
            chunk = chunk[:60000]
            last_nl = chunk.rfind("\n")
            if last_nl > 0:
                chunk = chunk[:last_nl]
            end = start + chunk.count("\n")
        more = f"\n[... {len(lines) - end} more lines: read with \"start\": {end + 1} ...]" if end < len(lines) else ""
        return f"=== {self.rel(p)} (lines {start}-{min(end, len(lines))} of {len(lines)}) ===\n{chunk}{more}"

    def search(self, pattern: str, path: str = ".", glob: str = "*", max_hits: int = 120) -> str:
        base = self.resolve(path)
        try:
            rx = re.compile(pattern)
        except re.error:
            rx = re.compile(re.escape(pattern))
        hits = []
        files = [base] if base.is_file() else self._iter_files(base)
        for f in files:
            if not fnmatch.fnmatch(f.name, glob or "*"):
                continue
            try:
                if f.stat().st_size > 1_500_000:
                    continue
                for n, line in enumerate(f.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{self.rel(f)}:{n}: {line.strip()[:220]}")
                        if len(hits) >= max_hits:
                            return "\n".join(hits) + f"\n[... stopped at {max_hits} hits; narrow the search ...]"
            except OSError:
                continue
        return "\n".join(hits) or f"[search] no match for {pattern!r} in {path}"

    def _iter_files(self, base: Path):
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS and not d.startswith(".")]
            for n in filenames:
                p = Path(dirpath) / n
                if not SECRET_RE.search(str(p)):
                    yield p

    def _is_expected_full_overwrite(self, p: Path, rel_path: str) -> bool:
        """Return True for files expected to be overwritten in full (e.g. error logs, diagnostics, plans, replan context)."""
        norm_rel = rel_path.replace("\\", "/").lstrip("./")
        if norm_rel == C.WORK_DIR_NAME or norm_rel.startswith(C.WORK_DIR_NAME + "/"):
            return True
        if p == self.work_dir or self.work_dir in p.parents:
            return True
        ext = p.suffix.lower()
        name_lower = p.name.lower()
        if ext in (".log", ".txt", ".md"):
            return True
        if ext == ".json" and any(
            kw in name_lower for kw in ("error", "log", "diag", "report", "replan", "context", "task", "fail", "trace", "summary")
        ):
            return True
        return False

    def write_file(self, path: str, content: str, agent: str = "", confirm_overwrite: bool = False,
                   gate_overwrite: bool = True) -> str:
        p = self.resolve(path, write=True)
        existed = p.exists()
        r = self.rel(p)
        if agent == "debugger" and gate_overwrite and existed and not self._is_expected_full_overwrite(p, r):
            if not confirm_overwrite and r not in self._debugger_pending_write:
                self._debugger_pending_write.add(r)
                return (
                    "[CONFIRMATION REQUIRED]: You are attempting to rewrite the existing file entirely using write_file.\n"
                    "Rewriting an existing file carries a high risk of accidental truncation, loss of imports, or corruption if any part is omitted from memory. Are you sure you want to replace the entire file?\n"
                    "RECOMMENDED: Switch to EDIT: with search/replace blocks for targeted, surgical changes.\n"
                    'If you truly intend to overwrite the entire file from scratch, re-issue write_file with {"confirm_overwrite": true} (or repeat the command) to proceed.'
                )
            self._debugger_pending_write.discard(r)
        if isinstance(content, (dict, list)):
            content = json.dumps(content, indent=2, ensure_ascii=False)
        else:
            content = str(content)
        if p.suffix.lower() == ".json":
            m_fence = _JSON_FENCE_RE.match(content)
            if m_fence:
                content = m_fence.group(2).rstrip()
        p.parent.mkdir(parents=True, exist_ok=True)
        if not content.endswith("\n"):
            content += "\n"
        with self._lock:
            p.write_text(content, encoding="utf-8", newline="\n")
            if not r.startswith(C.WORK_DIR_NAME):
                self.changed[r] = agent
                if not existed:
                    self.created.add(r)
        warn = _syntax_warning(p, content)
        return f"[write_file] {'rewrote' if existed else 'created'} {self.rel(p)} ({content.count(chr(10))} lines){warn}"

    def edit_file(self, path: str, blocks: list[tuple[str, str]], agent: str = "") -> str:
        p = self.resolve(path, write=True)
        if hasattr(self, "_debugger_pending_write"):
            self._debugger_pending_write.discard(self.rel(p))
        if not p.is_file():
            return f"[edit_file] no such file: {path} (use FILE: to create it)"
        with self._lock:                     # read-modify-write as one step (agents run in parallel)
            return self._edit_locked(p, blocks, agent)

    def _edit_locked(self, p: Path, blocks: list[tuple[str, str]], agent: str) -> str:
        text = p.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
        done, failed = 0, []
        for search, replace in blocks:
            search = search.replace("\r\n", "\n")
            replace = replace.replace("\r\n", "\n")
            if search and search in text:
                text = text.replace(search, replace, 1)
                done += 1
                continue
            if not search.strip():                      # empty SEARCH = append
                text = text.rstrip("\n") + "\n" + replace + "\n"
                done += 1
                continue
            # tolerate indentation/trailing-space differences
            loose = _loose_find(text, search)
            if loose:
                a, b = loose
                text = text[:a] + replace + text[b:]
                done += 1
            else:
                failed.append(search.strip().splitlines()[0][:100] if search.strip() else "(empty)")
        p.write_text(text, encoding="utf-8", newline="\n")
        self.changed[self.rel(p)] = agent
        msg = f"[edit_file] {self.rel(p)}: applied {done}/{len(blocks)} edit(s)"
        if failed:
            msg += ("\n  NOT applied (SEARCH text not found; read the file again and copy the lines exactly): "
                    + " | ".join(failed))
        return msg + _syntax_warning(p, text)

    def run_command(self, command: str, cwd: str = ".", timeout: float | None = None, agent: str = "") -> str:
        code, out, secs = self.run(command, cwd, timeout, agent)
        if code == -2:
            return out
        return f"[run_command] exit code {code} after {secs:.1f}s: {command}\n{clip_three_way(out, 30000)}"

    def run(self, command: str, cwd: str = ".", timeout: float | None = None, agent: str = "") -> tuple[int, str, float]:
        """Run a shell command inside the workspace: (exit code, output, seconds); -2 = refused."""
        command = (command or "").strip()
        if not command:
            return -2, "[run_command] empty command", 0.0
        for rx, why in DENY_COMMANDS:
            if re.search(rx, command, re.I):
                return -2, f"[run_command] REFUSED ({why}): {command}", 0.0
        try:
            wd = self.resolve(cwd or ".")
        except PermissionError as e:
            return -2, f"[run_command] {e}", 0.0
        if not wd.is_dir():
            return -2, f"[run_command] cwd is not a folder: {cwd}", 0.0
        if os.name == "nt":
            # cmd.exe cannot run "dir/sub/tool.exe": normalise the program path
            m = re.match(r'^(\s*)("?)([^\s"]+)', command)
            if m and "/" in m.group(3) and not m.group(3).startswith(("http", "-")):
                command = m.group(1) + m.group(2) + m.group(3).replace("/", "\\") + command[m.end():]
        # Resolve package-level validator scripts if invoked by name and not present in cwd
        for vscript in ("validate_plan.py", "validate_debugger_tasks.py"):
            if vscript in command:
                target_in_wd = wd / vscript
                pkg_script = getattr(C, "HERE", Path(__file__).resolve().parent) / vscript
                if not target_in_wd.exists() and pkg_script.exists():
                    pat = rf'(?:\.agent_work[/\\])?{re.escape(vscript)}'
                    command = re.sub(pat, f'"{pkg_script.resolve()}"', command)
        timeout = min(float(timeout or C.COMMAND_TIMEOUT), C.COMMAND_TIMEOUT)
        env = dict(os.environ)
        for k in list(env):                               # keep API keys out of child processes
            if k.endswith("_API_KEY"):
                env.pop(k)
        env.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "CI": "1", "NO_COLOR": "1",
                    "FORCE_COLOR": "0", "PIP_DISABLE_PIP_VERSION_CHECK": "1", "npm_config_yes": "true"})
        t0 = time.time()
        llm.say(agent or "verifier", f"ACTION: run_command [{self.rel(wd) or '.'}] {command}")
        try:
            res = subprocess.run(command, shell=True, cwd=str(wd), env=env, stdin=subprocess.DEVNULL,
                                 capture_output=True, timeout=timeout)
            out = (res.stdout or b"").decode("utf-8", "replace") + (res.stderr or b"").decode("utf-8", "replace")
            code = res.returncode
        except subprocess.TimeoutExpired as e:
            out = ((e.stdout or b"") + (e.stderr or b"")).decode("utf-8", "replace") + \
                f"\n[timed out after {timeout:.0f}s]"
            code = -1
        secs = time.time() - t0
        self.commands.append({"agent": agent, "command": command, "cwd": self.rel(wd), "exit": code,
                              "seconds": round(secs, 1)})
        return code, out, secs

    # ---------------------------------------------------------------- dispatcher
    def execute(self, action: Action, agent: str, *, gate_overwrite: bool = True) -> str:
        try:
            if action.kind == "file":
                llm.say(agent, f"ACTION: write_file {action.data['path']}")
                return self.write_file(action.data["path"], action.data["content"], agent,
                                       confirm_overwrite=bool(action.data.get("confirm_overwrite")),
                                       gate_overwrite=gate_overwrite)
            if action.kind == "edit":
                llm.say(agent, f"ACTION: edit_file {action.data['path']} ({len(action.data['blocks'])} change(s))")
                return self.edit_file(action.data["path"], action.data["blocks"], agent)
            d = action.data
            name = str(d.get("action", "")).lower()
            if name in ("list_dir", "ls", "list"):
                llm.say(agent, f"ACTION: list_dir {d.get('path', '.')}")
                return self.list_dir(d.get("path", "."), d.get("depth", 2))
            if name in ("read_file", "read", "cat"):
                llm.say(agent, f"ACTION: read_file {d.get('path')}")
                return self.read_file(d.get("path", ""), d.get("start", 1), d.get("end"))
            if name in ("search", "grep", "search_files"):
                llm.say(agent, f"ACTION: search {d.get('pattern')!r} in {d.get('path', '.')}")
                return self.search(d.get("pattern", ""), d.get("path", "."), d.get("glob", "*"))
            if name in ("run_command", "run", "shell", "exec"):
                return self.run_command(d.get("command", ""), d.get("cwd", "."), d.get("timeout"), agent)
            if name in ("write_file", "write"):
                content = d.get("content")
                if content is None:
                    for alt_key in ("text", "body", "data", "file_text", "code"):
                        if alt_key in d:
                            content = d[alt_key]
                            break
                if content is None:
                    return f"[error] write_file requires 'content' parameter containing the text to write"
                if isinstance(content, (dict, list)):
                    content_str = json.dumps(content, indent=2, ensure_ascii=False)
                else:
                    content_str = str(content)
                llm.say(agent, f"ACTION: write_file {d.get('path')}")
                return self.write_file(d.get("path", ""), content_str, agent,
                                       confirm_overwrite=bool(d.get("confirm_overwrite")),
                                       gate_overwrite=gate_overwrite)
            if name in ("edit", "edit_file", "edit_blocks"):
                path = str(d.get("path") or d.get("file") or d.get("filepath", ""))
                blocks: list[tuple[str, str]] = []
                if "search" in d or "replace" in d:
                    blocks.append((str(d.get("search", "")), str(d.get("replace", ""))))
                elif "old" in d or "new" in d:
                    blocks.append((str(d.get("old", "")), str(d.get("new", ""))))
                elif "old_str" in d or "new_str" in d:
                    blocks.append((str(d.get("old_str", "")), str(d.get("new_str", ""))))
                elif "blocks" in d and isinstance(d["blocks"], list):
                    for b in d["blocks"]:
                        if isinstance(b, dict):
                            s = str(b.get("search", b.get("old", b.get("old_str", ""))))
                            r = str(b.get("replace", b.get("new", b.get("new_str", ""))))
                            blocks.append((s, r))
                        elif isinstance(b, (list, tuple)) and len(b) >= 2:
                            blocks.append((str(b[0]), str(b[1])))
                if not blocks:
                    return f"[error] {name} action requires 'search' and 'replace' strings, or a list of 'blocks'"
                llm.say(agent, f"ACTION: edit_file {path} ({len(blocks)} change(s))")
                return self.edit_file(path, blocks, agent)
            return f"[error] unknown action {name!r}; use list_dir, read_file, search, run_command, write_file, edit, FILE: or EDIT:"
        except PermissionError as e:
            return f"[refused] {e}"
        except Exception as e:  # noqa: BLE001
            return f"[error] {type(e).__name__}: {e}"


def clip_three_way(text: str, total_limit: int = 30000) -> str:
    """Truncate large text to `total_limit` (default 30k) preserving head, middle, and tail (10k each)."""
    text = text.strip()
    if len(text) <= total_limit:
        return text
    part = total_limit // 3  # 10,000 characters each for head, middle, and tail
    mid_start = (len(text) - part) // 2
    mid_end = mid_start + part
    gap1 = mid_start - part
    gap2 = (len(text) - part) - mid_end
    if gap1 <= 0 and gap2 <= 0:
        return text

    head = text[:part]
    middle = text[mid_start:mid_end]
    tail = text[-part:]

    parts = [head]
    if gap1 > 0:
        parts.append(f"\n\n[... {gap1:,} characters truncated between head and middle ...]\n\n")
    parts.append(middle)
    if gap2 > 0:
        parts.append(f"\n\n[... {gap2:,} characters truncated between middle and tail ...]\n\n")
    parts.append(tail)
    return "".join(parts)


def clip(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    head = limit // 3
    return text[:head] + f"\n[... {len(text) - limit} characters omitted ...]\n" + text[-(limit - head):]


def _loose_find(text: str, search: str) -> tuple[int, int] | None:
    """Find `search` ignoring leading/trailing whitespace per line."""
    want = [l.strip() for l in search.strip("\n").splitlines()]
    if not want:
        return None
    lines = text.split("\n")
    offs, pos = [], 0
    for l in lines:
        offs.append(pos)
        pos += len(l) + 1
    for i in range(len(lines) - len(want) + 1):
        if all(lines[i + k].strip() == want[k] for k in range(len(want))):
            a = offs[i]
            b = offs[i + len(want) - 1] + len(lines[i + len(want) - 1])
            return a, b
    return None


def _syntax_warning(p: Path, content: str) -> str:
    if p.suffix == ".py":
        try:
            compile(content, str(p), "exec")
        except SyntaxError as e:
            return f"\n  WARNING: Python syntax error at line {e.lineno}: {e.msg}. Fix it."
    if p.suffix == ".json":
        try:
            json.loads(content)
        except ValueError as e:
            return f"\n  WARNING: invalid JSON: {e}. Fix it."
    return ""


STUB_PATTERNS = [
    (r"^\s*pass\s*(#.*)?$", "pass statement"),
    (r"raise\s+NotImplementedError", "NotImplementedError"),
    (r"\b(TODO|FIXME|XXX|TBD)\b", "TODO marker"),
    (r"^\s*\.\.\.\s*$", "ellipsis body"),
    (r"(?i)(#|//).*\b(placeholder|stub|not implemented|implement (this|later|me)|simplified)\b|"
     r"\b(lorem ipsum|mock data|not implemented yet)\b", "placeholder wording"),
    (r"(?i)return\s+(True|None|\[\]|\{\})\s*#\s*(todo|stub|placeholder|simplif)", "simplified return"),
]


def find_stubs(ws: Workspace, files: list[str]) -> list[dict]:
    """Lazy shortcuts in the given files: pass bodies, TODOs, NotImplementedError..."""
    out = []
    for rel in files:
        p = ws.root / rel
        if not p.is_file() or p.suffix not in (".py", ".ts", ".tsx", ".js", ".jsx", ".java", ".go", ".rb", ".php",
                                               ".cs", ".kt", ".rs"):
            continue
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        if "/migrations/" in f"/{rel}":
            continue                                       # generated code
        is_test = bool(re.search(r"(^|/)(tests?|__tests__)/|test_|\.test\.|\.spec\.", rel))
        for n, line in enumerate(lines, 1):
            for rx, why in STUB_PATTERNS:
                if not re.search(rx, line):
                    continue
                if why == "pass statement":
                    prev = "\n".join(lines[max(0, n - 4):n - 1])
                    # legitimate: empty exception classes, abstract stubs, except-pass with comment
                    if re.search(r"class\s+\w+\((\w*Error|\w*Exception|Protocol|ABC)\b", prev) or \
                            re.search(r"@abstractmethod|Protocol\)", prev):
                        continue
                    if re.search(r"^\s*class\s+Meta\b", prev, re.M):
                        continue
                if why == "placeholder wording" and (is_test or re.search(r"placeholder\s*=|placeholder:", line)):
                    continue                                   # form field placeholder text is fine
                if is_test and why in ("pass statement", "ellipsis body"):
                    continue
                out.append({"file": rel, "line": n, "kind": why, "text": line.strip()[:160]})
                break
    return out
