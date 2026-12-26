"""
Multi-Agent Repository Engineering Network (LangGraph).

Ten agents with fixed roles work on a real repository with real tools (read,
search, write, edit, run commands). Nothing about the target project is
hard-coded: the agents discover the stack, conventions, checks and integration
points themselves, and the requirements come from the supplied documents.

Pipeline (each phase is resumable; state lives in <repo>/.agent_work/):

  master      Master confirms/refines every specialist's system prompt for this task
  checks      Verifier discovers the repo's own verification commands; runs them on the
              untouched repo (baseline), so pre-existing/environment failures are known
  inspect     Inspector writes CONVENTIONS.md (anatomy of a reference module, integration
              touchpoints, enforced rules, testing conventions)
  requirements  Inspector turns every specification document into REQUIREMENTS.json/.md
              (every requirement ID, roles, entities, state machines)
  plan        Planner writes DESIGN.json + FILE_PLAN.json; coverage check (every requirement
              assigned to a file); Auditor reviews the plan; Planner revises
  implement   Backend & Frontend coders write the plan file by file, in dependency waves,
              each with exactly the context it needs (no one-shot generation)
  integrate   Integrator wires everything (settings, root routes, registries, navigation),
              generates migrations and regenerates derived artifacts
  tests       Tester writes and runs the test suites (tests follow the spec, not the code)
  audit       Auditor checks every requirement against the code (+ a stub scan); coders fix
  verify <-> debug   Verifier runs every check; Debugger repairs until all pass
  report      Master writes REPORT.md (traceability, checks before/after, decisions)

Usage:
  python agent_network.py                                  # asks for the task
  python agent_network.py "task text" --repo ../target-repo --specs ../specs
  python agent_network.py --from-phase audit               # redo from a phase
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, TypedDict
from generate_audit_manifest import build_audit_manifest

try:
    from langgraph.graph import END, START, StateGraph
except ImportError:
    START = "__start__"
    END = "__end__"

    class _CompiledGraph:
        def __init__(self, nodes: dict, edges: dict, conditional_edges: dict):
            self.nodes = nodes
            self.edges = edges
            self.conditional_edges = conditional_edges

        def invoke(self, state: dict, config: dict | None = None) -> dict:
            curr = self.edges.get(START)
            limit = (config or {}).get("recursion_limit", 200) if isinstance(config, dict) else 200
            steps = 0
            while curr != END and steps < limit:
                steps += 1
                if curr in self.nodes:
                    res = self.nodes[curr](state)
                    if isinstance(res, dict):
                        state.update(res)
                if curr in self.conditional_edges:
                    route_fn, _ = self.conditional_edges[curr]
                    curr = route_fn(state)
                else:
                    curr = self.edges.get(curr, END)
            return state

    class StateGraph:
        def __init__(self, state_schema=None):
            self.state_schema = state_schema
            self.nodes: dict = {}
            self.edges: dict = {}
            self.conditional_edges: dict = {}

        def add_node(self, name: str, fn: Callable):
            self.nodes[name] = fn

        def add_edge(self, src: str, dst: str):
            self.edges[src] = dst

        def add_conditional_edges(self, src: str, route_fn: Callable, destinations: list[str] | dict | None = None):
            self.conditional_edges[src] = (route_fn, destinations)

        def compile(self):
            return _CompiledGraph(self.nodes, self.edges, self.conditional_edges)


import config as C
import docs
import llm
import prompts as P
import tools

PHASES = ["master", "checks", "inspect", "requirements", "plan", "implement", "integrate", "tests",
          "audit", "verify", "report"]
CODER_AGENTS = ("backend_coder", "frontend_coder", "integrator", "tester")
REQUIRED_KINDS = {"functional", "business_rule", "use_case", "workflow", "ui", "data", "report",
                  "notification", "rule", "constraint", "validation"}


# ====================================================================== helpers
def extract_json(text: str):
    """The JSON object/list in a reply (```json block or the outermost braces)."""
    if not text:
        return None
    cands = re.findall(r"```(?:json)?\s*\n(.*?)\n\s*```", text, re.S)
    cands += [text]
    for c in cands:
        c = c.strip()
        for opener, closer in (("{", "}"), ("[", "]")):
            a = c.find(opener)
            b = c.rfind(closer)
            if a < 0:
                continue
            candidates = []
            if b > a:
                frag = c[a:b + 1]
                candidates.extend([frag, re.sub(r",\s*([}\]])", r"\1", frag)])
                if closer == "}":
                    candidates.append(frag + "}")
            # Try repairing unclosed suffixes when opening brace/bracket was found
            frag_open = c[a:]
            for suffix in ("}", "]}", "]}}", "}]}}", "}\n}", "}\n]"):
                candidates.append(frag_open + suffix)
            for attempt in candidates:
                for strict in (True, False):
                    try:
                        return json.loads(attempt, strict=strict)
                    except ValueError:
                        pass
    return None



def read_json(path: Path | str, default=None):
    try:
        p = Path(path)
        return extract_json(p.read_text(encoding="utf-8")) or default
    except OSError:
        return default
    except Exception:  # noqa: BLE001
        return default


def _read_audit_json(path: Path | str):
    """Read an audit JSON file strictly and surface exact JSONDecodeError diagnostics."""
    p = Path(path)
    if not p.exists():
        return None, None
    try:
        raw = p.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return None, f"Failed to read {p.name}: {e}"
    if not raw.strip():
        return None, f"Audit results file {p.name} exists on disk but is empty."
    try:
        return json.loads(raw), None
    except json.JSONDecodeError as je:
        return None, (
            f"Invalid JSON in {p.name}: {je}. "
            "Ensure strictly valid double-quoted JSON (no single quotes, trailing commas, "
            "unescaped newlines in strings, or Markdown ```json fences)."
        )


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def as_list(x) -> list:
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def ids_in(obj) -> set[str]:
    """Every requirement ID mentioned anywhere inside a JSON-like object."""
    return set(docs.find_ids(json.dumps(obj, ensure_ascii=False))) if obj else set()


def parallel(fn: Callable, items: list, workers: int | None = None) -> list:
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=max(1, min(workers or C.PARALLEL_CALLS, len(items)))) as ex:
        return list(ex.map(fn, items))


# ====================================================================== environment
def detect_environment(repo: Path) -> str:
    facts = [f"Operating system: {platform.system()} {platform.release()} ({platform.machine()})"]
    for cand in (".venv/bin/python", ".venv/Scripts/python.exe", "venv/bin/python", "venv/Scripts/python.exe",
                 "env/bin/python", "env/Scripts/python.exe"):
        if (repo / cand).exists():
            facts.append(f"Repository virtualenv interpreter: {cand}  (use it for the repo's Python tools)")
            break
    extra = {"pom.xml": ("java", "mvn"), "build.gradle": ("java", "gradle"), "go.mod": ("go",),
             "Cargo.toml": ("cargo",), "composer.json": ("php", "composer"), "Gemfile": ("ruby", "bundle"),
             "docker-compose.yml": ("docker",), "poetry.lock": ("poetry",), "Pipfile": ("pipenv",),
             "pnpm-lock.yaml": ("pnpm",), "yarn.lock": ("yarn",)}
    wanted = ["python", "python3", "uv", "node", "npm", "npx", "make"]
    for marker, names in extra.items():
        if (repo / marker).exists() or any(repo.glob(f"*/{marker}")):
            wanted += list(names)
    avail = [t for t in dict.fromkeys(wanted) if shutil.which(t)]
    facts.append("Tools on PATH: " + (", ".join(avail) or "none of the usual ones"))
    for f in ("package.json", "pyproject.toml", "requirements.txt", "Makefile", "manage.py", "pom.xml",
              "build.gradle", "go.mod", "Cargo.toml", "composer.json", "Gemfile", "docker-compose.yml"):
        hits = [p.relative_to(repo).as_posix() for p in list(repo.glob(f)) + list(repo.glob(f"*/{f}"))
                if "node_modules" not in p.parts][:4]
        if hits:
            facts.append(f"{f}: {', '.join(hits)}")
    nm = [p.parent.relative_to(repo).as_posix() or "." for p in
          [repo / "node_modules", *repo.glob("*/node_modules"), *repo.glob("*/*/node_modules")]
          if p.is_dir() and "node_modules" not in p.parent.parts][:3]
    if nm:
        facts.append(f"node_modules installed in: {', '.join(nm)}")
    return "ENVIRONMENT FACTS:\n" + "\n".join(f"- {x}" for x in facts)


# ====================================================================== run context
class Run:
    def __init__(self, task: str, repo: Path, specs: list[Path], fresh: bool = False, commit: bool | None = None):
        self.task = task
        self.repo = repo.resolve()
        self.specs = [s.resolve() for s in specs]
        self.ws = tools.Workspace(self.repo, read_roots=self.specs)
        self.work = self.ws.work_dir
        self.work.mkdir(parents=True, exist_ok=True)
        self._exclude_work_dir_from_git()
        llm.TRANSCRIPT_DIR = self.work / "transcripts"
        self.state_file = self.work / "state.json"
        self.state = {} if fresh else (read_json(self.state_file, {}) or {})
        saved_task = " ".join(self.state.get("task", "").split())
        curr_task = " ".join(task.split())
        if saved_task and curr_task and saved_task != curr_task:
            llm.say("master", "the task differs from the saved run: starting a fresh plan")
            self.state = {}
        self.state["task"] = task
        self.state.setdefault("phases", [])
        self.state.setdefault("files_done", {})
        self.state.setdefault("changed", {})
        self.ws.changed.update(self.state["changed"])
        self.env_facts = detect_environment(self.repo)
        self.prompts: dict[str, str] = self.state.get("prompts", {})
        self.index: docs.SpecIndex | None = None
        self.git = (self.repo / ".git").exists() and shutil.which("git") is not None
        if commit is None:
            commit = self.git and self._git_clean()
        self.commit_enabled = bool(commit and self.git)
        self.started = time.time()

    # ------------------------------------------------------------ state
    _save_lock = threading.Lock()

    def save(self) -> None:
        with self._save_lock:
            self.state["changed"] = dict(self.ws.changed)
            self.state["prompts"] = self.prompts
            tmp = self.state_file.with_suffix(".tmp")
            write_json(tmp, self.state)
            os.replace(tmp, self.state_file)

    def mark_remediate_done(self, round_no: int, path: str) -> None:
        with self._save_lock:
            remed_done = self.state.setdefault("audit_remediate_done", {})
            done_list = remed_done.setdefault(str(round_no), [])
            if path not in done_list:
                done_list.append(path)
            self.state["changed"] = dict(self.ws.changed)
            self.state["prompts"] = self.prompts
            tmp = self.state_file.with_suffix(".tmp")
            write_json(tmp, self.state)
            os.replace(tmp, self.state_file)

    def done(self, phase: str) -> bool:
        return phase in self.state["phases"]

    def mark(self, phase: str) -> None:
        if phase not in self.state["phases"]:
            self.state["phases"].append(phase)
        self.save()
        self.checkpoint(f"agent network: {phase}")

    def reset_from(self, phase: str) -> None:
        if phase not in PHASES:
            raise SystemExit(f"unknown phase {phase}; phases: {', '.join(PHASES)}")
        keep = PHASES[:PHASES.index(phase)]
        self.state["phases"] = [p for p in self.state["phases"] if p in keep]
        if PHASES.index(phase) <= PHASES.index("implement"):
            self.state["files_done"] = {}
        if PHASES.index(phase) <= PHASES.index("audit"):
            self.state["trace"] = {}
            self.state.pop("audit_round_completed", None)
            self.state.pop("audit_round_batches", None)
            self.state.pop("audit_remediate_done", None)
        self.save()

    # ------------------------------------------------------------ git
    def _git(self, *args) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=self.repo, capture_output=True, text=True)

    def _git_clean(self) -> bool:
        r = self._git("status", "--porcelain")
        lines = [l for l in r.stdout.splitlines() if C.WORK_DIR_NAME not in l]
        return r.returncode == 0 and not lines

    def _exclude_work_dir_from_git(self) -> None:
        info = self.repo / ".git" / "info"
        if info.is_dir():
            ex = info / "exclude"
            text = ex.read_text(encoding="utf-8") if ex.exists() else ""
            if f"{C.WORK_DIR_NAME}/" not in text:
                ex.write_text(text.rstrip("\n") + f"\n{C.WORK_DIR_NAME}/\n", encoding="utf-8")

    def checkpoint(self, msg: str) -> None:
        if not self.commit_enabled:
            return
        changed_paths = [p for p in self.ws.changed if (self.repo / p).exists()]
        if changed_paths:
            for chunk_start in range(0, len(changed_paths), 50):
                self._git("add", "--", *changed_paths[chunk_start:chunk_start + 50])
        r = self._git("-c", "user.name=agent-network", "-c", "user.email=agent-network@localhost",
                      "commit", "-q", "-m", msg)
        if r.returncode == 0:
            llm.say("master", f"git checkpoint: {msg}")

    # ------------------------------------------------------------ prompts
    def system(self, agent: str, read_only: bool = False) -> str:
        saved = self.prompts.get(agent) or ""
        marker = "\n\nTASK-SPECIFIC GUIDANCE FROM THE MASTER ARCHITECT:\n"
        if marker in saved and agent in P.BASE_PROMPTS:
            base = P.BASE_PROMPTS[agent] + marker + saved.split(marker, 1)[1]
        else:
            base = saved or P.BASE_PROMPTS[agent]
        return (base + "\n" + P.CHARTER + P.protocol(str(self.repo), C.WORK_DIR_NAME, self.ws.shell_note,
                                                      self.env_facts, read_only))

    def file(self, name: str) -> Path:
        return self.work / name

    def text(self, name: str, limit: int | None = None) -> str:
        try:
            t = self.file(name).read_text(encoding="utf-8")
        except OSError:
            return ""
        return tools.clip(t, limit) if limit else t


# ====================================================================== agent episode
@dataclass
class AgentResult:
    agent: str
    summary: str = ""
    finished: bool = False
    steps: int = 0
    wrote: list = field(default_factory=list)
    error: str = ""


FILE_BODY_RE = re.compile(r"(FILE:[ \t]*`?[^\s`*]+`?[^\n]*\n[ \t]*(?P<fence>`{3,})[^\n]*\n)(.*?)(\n[ \t]*(?P=fence))", re.S)
_BAD_OBS = re.compile(r"\[run_command\] exit code (?!0 )|WARNING: |NOT applied|^\[error\]|^\[refused\]|^\[CONFIRMATION REQUIRED\]|^\[read_file\] no such file", re.M)
_ABORT_DONE_RE = re.compile(
    r"\b(?:"
    r"task\s+aborted|aborted\s+due\s+to|task\s+not\s+completed|"
    r"tool[\s-]+channel\s+(?:failure|died|dead|broken|error|unavailable)|"
    r"(?:tools?|environment)\s+(?:stopped\s+returning|returned\s+nothing|failed\s+to\s+return)|"
    r"unable\s+to\s+receive\s+(?:any\s+)?tool\s+results|hard\s+tooling\s+failure"
    r")\b",
    re.I,
)


def _compact(messages: list[dict], max_chars: int | None = None) -> None:
    keep_tail = 6
    for i in range(2, max(2, len(messages) - keep_tail)):
        m = messages[i]
        c = m["content"]
        if not isinstance(c, str) or c.startswith("[compacted]"):
            continue
        if m["role"] == "assistant":
            c = FILE_BODY_RE.sub(lambda mm: mm.group(1) + "[file content omitted from history]" + mm.group(4), c)
            m["content"] = "[compacted] " + tools.clip(c, 5000)
        else:
            m["content"] = "[compacted] " + tools.clip(c, 2500)
    limit = max_chars if max_chars is not None else C.CONTEXT_CHARS
    while sum(len(str(m["content"])) for m in messages) > limit and len(messages) > 6:
        del messages[2:4]
        messages[2]["content"] = "[earlier steps removed for space]\n" + str(messages[2]["content"])


def _action_sig(a: tools.Action) -> tuple:
    kind = a.kind
    data = a.data or {}
    path = str(data.get("path", "")).replace("\\", "/")
    cmd = str(data.get("command", "")).strip()

    if kind == "edit":
        blocks = data.get("blocks", [])
        # Hash each (search, replace) block to distinguish different edits to the same file
        raw = "|".join(f"{s}->{r}" for s, r in blocks)
        content_hash = hashlib.md5(raw.encode("utf-8", errors="ignore")).hexdigest()[:10]
        return (kind, path, len(blocks), content_hash)
    elif kind == "file":
        content = str(data.get("content", ""))
        content_hash = hashlib.md5(content.encode("utf-8", errors="ignore")).hexdigest()[:10]
        return (kind, path, len(content), content_hash)
    elif kind == "tool":
        act_name = str(data.get("action", "")).lower()
        start = str(data.get("start", ""))
        end = str(data.get("end", ""))
        pattern = str(data.get("pattern", ""))
        return (kind, act_name, path, cmd, start, end, pattern)
    elif kind == "done":
        summary = str(data.get("summary", "")).strip()
        return (kind, summary[:100])
    return (kind, path, cmd)


def _detect_looping_slice(messages: list[dict]) -> tuple[bool, str]:
    """Inspect the last 20% of assistant turns to detect looping or repetitive actions."""
    assistant_replies = [str(m.get("content", "")) for m in messages if m.get("role") == "assistant"]
    if len(assistant_replies) < 2:
        return False, ""
    n = max(2, int(len(assistant_replies) * 0.2))
    recent_replies = assistant_replies[-n:]
    if len(recent_replies) >= 2:
        if recent_replies[-1].strip() == recent_replies[-2].strip():
            return True, "Repeated exact response text in consecutive turns"
        acts = [tools.parse_actions(t) for t in recent_replies]
        signatures = [[_action_sig(a) for a in p] for p in acts]
        if len(signatures) >= 2 and signatures[-1] and signatures[-1] == signatures[-2]:
            return True, "Repeated identical tool call payload (same path, range, and replacement)"
    return False, ""


def _save_in_flight_state(run: Run, agent: str, task: str, label: str, active_file: str,
                         observations: list[str], completed: list[str], pending: list[str],
                         task_token: str = "") -> None:
    try:
        state = {
            "agent": agent,
            "task": task[:600],
            "label": label,
            "task_token": task_token,
            "active_file": active_file,
            "timestamp": time.time(),
            "completed_actions": completed[-5:],
            "recent_observations": [str(o)[:400] for o in observations[-3:]],
            "pending_actions": pending[:3],
        }
        if task_token:
            write_json(run.work / f"IN_FLIGHT_{agent}_{task_token}.json", state)
        else:
            write_json(run.work / f"IN_FLIGHT_{agent}.json", state)
    except Exception:
        pass



def diagnose_agent_failure(
    run: Run | None,
    agent: str,
    *,
    messages: list[dict] | None = None,
    error: str = "",
    missing_files: list[str] | None = None,
    observations: list[str] | None = None,
    last_text: str = "",
) -> str:
    """
    Examine the agent's conversation transcript, recent text, and observations to determine
    EXACTLY why the agent failed, providing constructive, actionable advice as an addendum.
    """
    causes: list[str] = []
    evidence: list[str] = []
    advice: list[str] = []

    # 0. Check which required deliverables are actually missing on disk (or corrupt JSON)
    actual_missing: list[str] = []
    existing_targets: list[Path] = []
    seen_existing: set[Path] = set()
    if missing_files:
        for mf in missing_files:
            p_repo = (run.repo / mf) if (run and run.repo) else None
            p_work = (run.work / mf) if (run and run.work) else None
            p_direct = Path(mf)
            found_p = next((cand for cand in (p_repo, p_work, p_direct) if cand and cand.exists()), None)
            if found_p is not None:
                try:
                    resolved = found_p.resolve()
                except OSError:
                    resolved = found_p
                if resolved not in seen_existing:
                    seen_existing.add(resolved)
                    existing_targets.append(found_p)
                continue
            actual_missing.append(mf)

    for ep in existing_targets:
        if ep.suffix.lower() == ".json":
            try:
                raw_ep = ep.read_text(encoding="utf-8", errors="replace")
                if not raw_ep.strip():
                    causes.append(f"Existing deliverable `{ep.name}` exists on disk but is empty.")
                    advice.append(f"Write valid JSON content to `{ep.name}`.")
                else:
                    json.loads(raw_ep)
            except json.JSONDecodeError as je:
                causes.append(f"Existing deliverable `{ep.name}` contains invalid JSON: {je}.")
                evidence.append(f"File `{ep.name}` starts with: {raw_ep.strip()[:200]}")
                advice.append(
                    f"Rewrite `{ep.name}` with strictly valid double-quoted JSON (no single quotes, trailing commas, raw newlines, or Markdown ```json fences)."
                )
                break
            except OSError:
                pass

    # 1. Inspect last_text if not explicitly provided
    if not last_text and messages:
        for m in reversed(messages):
            if m.get("role") == "assistant" and m.get("content"):
                last_text = str(m.get("content", ""))
                break

    # If still no last_text and run is available, try reading disk transcript
    if not last_text and run and run.work:
        tr_file = run.work / "transcripts" / f"{agent}.md"
        if tr_file.exists():
            try:
                t_lines = tr_file.read_text(encoding="utf-8", errors="replace").splitlines()
                last_text = "\n".join(t_lines[-120:])
            except Exception:
                pass

    # 2. Check for tool syntax / fence / parsing issues in last_text
    if last_text:
        tool_opens = list(re.finditer(r"```(?:tool|json)|<tool_call>", last_text))
        has_tool_start = bool(tool_opens)
        tail_after_open = last_text[tool_opens[-1].end():] if tool_opens else ""
        has_tool_end = bool(
            re.search(r"(?:^|\r?\n)[ \t]*```|```[ \t]*(?=\r?\n|$|DONE:)|</tool_call>", tail_after_open)
        ) if tool_opens else False
        has_file_hdr = bool(re.search(r"^(?:#{1,6}[ \t]*)?(?:\*\*)?FILE:[ \t]*`?[^\s`*]+", last_text, re.M))
        has_done = bool(re.search(r"^(?:#{1,6}[ \t]*)?(?:\*\*)?DONE:[ \t]*", last_text, re.M))

        if has_tool_start and not has_tool_end:
            causes.append("A tool call code block was opened (```tool or ```json) but was truncated or missing the closing backtick fence (```).")
            evidence.append("The response ends before closing the code fence, likely because the generated output hit model token limits.")
            advice.append("Do NOT generate giant scripts or files inside a single tool block. Keep tool calls small and concise, or write files directly with clean FILE: blocks.")
        elif has_tool_start:
            # Check if JSON failed to parse
            m_body = re.search(r"```(?:tool|json)[ \t]*\r?\n(.*?)(?:```|$)", last_text, re.S)
            if m_body:
                raw_b = m_body.group(1).strip()
                try:
                    json.loads(raw_b)
                except Exception as je:
                    causes.append(f"A tool block was formatted with invalid JSON: {je}")
                    evidence.append(f"Snippet: {raw_b[:200]}...")
                    advice.append("Ensure the JSON inside ```tool is strictly valid: escape double quotes, do not use raw multi-line strings without escaping, and avoid trailing commas.")
        elif has_file_hdr and actual_missing:
            target = actual_missing[0]
            is_md = target.endswith((".md", ".markdown"))
            causes.append("A FILE: header was emitted, but the file content was not enclosed in valid backtick fences or was malformed.")
            evidence.append(f"Found FILE: header targeting {target}, but the file was never written on disk.")
            if is_md:
                advice.append("Format file writes strictly as:\nFILE: <path>\n````markdown\n<complete file content>\n````\n(Use 4 backticks for Markdown files so nested code blocks do not prematurely close the file.)")
            else:
                advice.append("Format file writes strictly as:\nFILE: <path>\n```\n<complete file content>\n```")
        elif not has_tool_start and not has_file_hdr and not has_done:
            if "<think>" in last_text or len(last_text.strip()) > 50:
                causes.append("Your response contained only conversational prose or internal reasoning (<think>), but did not invoke any tools or file write blocks.")
                evidence.append(f"Reply ended with: '{last_text.strip()[-150:]}'")
                advice.append("You must execute explicit tool commands (```tool {action: ...} ```) or FILE: blocks. Discussion alone does not modify files.")

    # 3. Check observations for execution errors
    obs_list = list(observations or [])
    if not obs_list and messages:
        for m in reversed(messages):
            if m.get("role") == "user" and isinstance(m.get("content"), str) and "--- result" in m.get("content"):
                obs_list.append(m.get("content"))
                if len(obs_list) >= 3:
                    break

    # Also check disk transcript for recent errors if needed
    if not obs_list and run and run.work:
        tr_file = run.work / "transcripts" / f"{agent}.md"
        if tr_file.exists():
            try:
                content = tr_file.read_text(encoding="utf-8", errors="replace")
                results = re.findall(r"(\[run_command\][^\n]+\n[^\n]+(?:No such file|SyntaxError|ModuleNotFoundError|ImportError|Traceback)[^\n]*)", content)
                if results:
                    obs_list.extend(results[-3:])
            except Exception:
                pass

    for obs in reversed(obs_list):
        obs_str = str(obs)
        if "No such file or directory" in obs_str or "[Errno 2]" in obs_str:
            m_fn = re.search(r"can't open file '([^']+)': \[Errno 2\]", obs_str) or re.search(r"No such file or directory:? '?([^\s'\"\n]+)", obs_str)
            fn = m_fn.group(1) if m_fn else "unknown file"
            causes.append(f"Attempted to execute or read non-existent file: `{fn}`.")
            evidence.append(f"Command error: {obs_str.strip()[:250]}")
            advice.append(f"Do not run commands against `{fn}` before verifying that it was created and populated on disk.")
            break
        elif "SyntaxError" in obs_str:
            m_syn = re.search(r"SyntaxError:[^\n]+", obs_str)
            syn_msg = m_syn.group(0) if m_syn else "SyntaxError"
            causes.append(f"A Python script failed execution due to: {syn_msg}.")
            evidence.append(f"Traceback: {obs_str.strip()[:250]}")
            advice.append("Check Python syntax, string escaping, and indentation before executing.")
            break
        elif "ModuleNotFoundError" in obs_str or "ImportError" in obs_str:
            m_mod = re.search(r"(?:ModuleNotFoundError|ImportError):[^\n]+", obs_str)
            mod_msg = m_mod.group(0) if m_mod else "Import error"
            causes.append(f"Script failed due to missing module: {mod_msg}.")
            evidence.append(f"Output: {obs_str.strip()[:250]}")
            advice.append("Only import available standard library packages or existing repository modules.")
            break
        elif "[refused]" in obs_str:
            causes.append("A tool call was refused because it attempted to modify a file outside the allowed workspace scope.")
            evidence.append(f"Refusal: {obs_str.strip()[:250]}")
            advice.append(f"In read-only mode, only write files under {C.WORK_DIR_NAME}/.")
            break
        elif "WARNING: invalid JSON:" in obs_str:
            if not any("invalid json" in c.lower() for c in causes):
                m_js = re.search(r"WARNING: invalid JSON:[^\n]+", obs_str)
                js_msg = m_js.group(0) if m_js else "WARNING: invalid JSON"
                causes.append(f"A written JSON file has invalid syntax ({js_msg}).")
                evidence.append(f"Write observation: {obs_str.strip()[:250]}")
                advice.append("Ensure the written file contains strictly valid double-quoted JSON without single quotes, Markdown ```json fences, or unescaped newlines.")
            break
        elif "exit code" in obs_str and "[run_command]" in obs_str:
            m_exit = re.search(r"exit code (\d+)", obs_str)
            if m_exit and m_exit.group(1) != "0":
                causes.append(f"A shell command exited with non-zero exit code {m_exit.group(1)}.")
                evidence.append(f"Command output: {obs_str.strip()[:250]}")
                advice.append("Inspect the command output and resolve the underlying error before proceeding.")
                break

    # 4. Check for missing deliverables
    if actual_missing:
        causes.append(f"Required deliverable file(s) are missing on disk: {', '.join(actual_missing)}.")
        if any(f.endswith((".md", ".markdown")) for f in actual_missing):
            advice.append(f"You must create each missing file using:\nFILE: <path>\n````markdown\n<content>\n````\n(Note: For Markdown files (.md), enclose the file in 4 backticks ```` so nested code blocks do not prematurely close the file.)")
        else:
            advice.append(f"You must create each missing file using: FILE: <path>\n```\n<content>\n```")

    if error and not causes:
        causes.append(f"Task reported error: {error}")

    # Build formatted addendum
    lines = ["[MASTER TRANSCRIPT DIAGNOSIS & WHY YOU FAILED]:"]
    if causes:
        lines.append("- Primary Failure Cause(s):")
        for c in causes[:3]:
            lines.append(f"  * {c}")
    if evidence:
        lines.append("- Transcript Evidence:")
        for ev in evidence[:3]:
            lines.append(f"  * {ev}")
    if advice:
        lines.append("- Master Actionable Advice:")
        for adv in advice[:3]:
            lines.append(f"  * {adv}")

    return "\n".join(lines)


def diagnose_slice_failure(run: Run, sl_id: str, sl_files: list[dict], failures: list[dict]) -> str:
    """Analyze why a vertical feature slice failed its micro-verification checks based on outputs and transcripts."""
    lines = ["[MASTER TRANSCRIPT DIAGNOSIS & WHY THIS SLICE FAILED]:"]
    check_summaries = []
    for f in failures[:3]:
        out = f.get("output", "")
        m_err = re.search(r"((?:SyntaxError|ImportError|ModuleNotFoundError|AssertionError|TypeError|AttributeError):[^\n]+)", out)
        if m_err:
            check_summaries.append(f"Check '{f.get('check')}' failed with: {m_err.group(1)}")
        else:
            check_summaries.append(f"Check '{f.get('check')}' failed (exit code {f.get('exit')})")

    lines.append("- Failing Micro-Verification Checks:")
    for cs in check_summaries:
        lines.append(f"  * {cs}")

    coder_agents = {f.get("agent") for f in sl_files if f.get("agent")}
    recent_agent_actions = []
    if run and run.work:
        for ca in sorted(coder_agents):
            tr_file = run.work / "transcripts" / f"{ca}.md"
            if tr_file.exists():
                try:
                    t_text = tr_file.read_text(encoding="utf-8", errors="replace")
                    acts = re.findall(r"\[(?:write_file|replace_file_content|run_command)\][^\n]+", t_text)
                    if acts:
                        recent_agent_actions.append(f"{ca}: {acts[-1]}")
                except Exception:
                    pass

    if recent_agent_actions:
        lines.append("- Recent Coder Actions in this Slice:")
        for ra in recent_agent_actions[:4]:
            lines.append(f"  * {ra}")

    lines.append("- Master Actionable Advice:")
    lines.append("  * Identify the exact file and line from the traceback above.")
    lines.append("  * Apply surgical EDIT: blocks to fix the broken import, syntax error, or failing assertion.")
    lines.append("  * Run the failing check command directly via run_command to verify the fix passes before concluding with DONE:.")

    return "\n".join(lines)


def _tool_format_guide(agent: str = "", missing: list[str] | None = None, idle: int = 0) -> str:
    missing_note = ""
    if missing:
        missing_note = (
            f"\n\n[CRITICAL]: Missing required deliverable(s): {', '.join(missing)}\n"
            f"Write the required file(s) with FILE: blocks or EDIT: blocks before finishing with DONE:.\n"
        )
    idle_info = f" (Idle turn {idle}/10 without parsed tool actions)" if idle else ""
    return (
        f"[SYSTEM ERROR: NO VALID TOOL CALL PARSED{idle_info}]\n"
        f"You had attempted to use a tool (or outputted conversational thought), but you outputted "
        f"tool usage in the wrong format which caused it to appear in the response instead of being "
        f"parsed as a tool usage command and being executed.\n\n"
        f"Do NOT output conversational thoughts alone, and do NOT use XML tags (such as <tool_call>, <tool>, <function=...>).\n"
        f"Use the proper format below so the orchestrator can parse and execute your actions:\n\n"
        f"1. Tool Actions (JSON in ```tool ... ``` blocks):\n"
        f"   ```tool\n"
        f"   {{\"action\": \"read_file\", \"path\": \"path/to/file.ext\", \"start\": 1, \"end\": 100}}\n"
        f"   ```\n"
        f"   Available tool actions:\n"
        f"   - read_file:   {{\"action\": \"read_file\", \"path\": \"path/to/file.py\", \"start\": 1, \"end\": 400}}\n"
        f"   - run_command: {{\"action\": \"run_command\", \"command\": \"pytest modules/feature/tests/ -q\", \"cwd\": \".\"}}\n"
        f"   - search:      {{\"action\": \"search\", \"pattern\": \"regex_pattern\", \"path\": \"modules/feature\", \"glob\": \"*.py\"}}\n"
        f"   - list_dir:    {{\"action\": \"list_dir\", \"path\": \".\", \"depth\": 2}}\n"
        f"   - write_file:  {{\"action\": \"write_file\", \"path\": \"path/to/file.py\", \"content\": \"...\"}}\n\n"
        f"2. Surgical File Edits with edit_file (ALWAYS PREFER THIS for modifying existing code & tests):\n"
        f"   Use an EDIT: block with SEARCH and REPLACE fences:\n"
        f"   EDIT: relative/path/to/file.ext\n"
        f"   <<<<<<< SEARCH\n"
        f"   exact existing lines from the target file\n"
        f"   =======\n"
        f"   new replacement lines\n"
        f"   >>>>>>> REPLACE\n\n"
        f"   (Tip: To append discoveries/justifications to .agent_work/TRUTHS.txt, use an empty SEARCH block):\n"
        f"   EDIT: .agent_work/TRUTHS.txt\n"
        f"   <<<<<<< SEARCH\n"
        f"   =======\n"
        f"   [Task ID] Discovered truth...\n"
        f"   >>>>>>> REPLACE\n\n"
        f"   Alternatively, edit_file can be called via JSON in a ```tool block:\n"
        f"   ```tool\n"
        f"   {{\"action\": \"edit_file\", \"path\": \"path/to/file.py\", \"search\": \"exact existing lines\", \"replace\": \"replacement lines\"}}\n"
        f"   ```\n\n"
        f"3. Complete File Overwrite or Creation (FILE: blocks):\n"
        f"   FILE: relative/path/to/file.ext\n"
        f"   ```python\n"
        f"   <complete file content>\n"
        f"   ```\n\n"
        f"4. Finishing your task:\n"
        f"   When changes are applied and verified, conclude with:\n"
        f"   DONE: <summary of changes made and verification results>\n"
        f"{missing_note}\n"
        f"Do NOT reply with conversational analysis or thought alone. Emit your tool call, EDIT: block, or DONE: line now."
    )


def _debugger_tool_guide() -> str:
    return _tool_format_guide("debugger")


_task_token_counter = 0
_task_token_lock = threading.Lock()


def _next_task_token(agent: str) -> str:
    global _task_token_counter
    with _task_token_lock:
        _task_token_counter += 1
        cnt = _task_token_counter
    return f"{agent}_{int(time.time() * 1000) % 10000000}_{cnt}"


def run_agent(run: Run, agent: str, task: str, *, max_steps: int | None = None, read_only: bool = False,
              must_write: list[str] | None = None, validate: Callable[[], str | None] | None = None,
              label: str = "", strict_max_steps: bool = False,
              halt_on_step_limit: bool = True,
              gate_overwrite: bool | None = None) -> AgentResult:
    """One agent works on one task with the tools until it says DONE."""
    if agent == "debugger" and not strict_max_steps:
        max_steps = max(int(max_steps or 0), int(getattr(C, "DEBUGGER_MAX_STEPS", 384)))
    elif agent == "tester" and not strict_max_steps:
        max_steps = max(int(max_steps or 0), int(getattr(C, "TESTER_MAX_STEPS", 256)))
    elif agent == "verifier" and not strict_max_steps:
        max_steps = max(int(max_steps or 0), int(getattr(C, "VERIFIER_MAX_STEPS", 256)))
    elif agent == "backend_coder" and not strict_max_steps:
        max_steps = max(int(max_steps or 0), int(getattr(C, "BACKEND_CODER_MAX_STEPS", 256)))
    elif agent == "frontend_coder" and not strict_max_steps:
        max_steps = max(int(max_steps or 0), int(getattr(C, "FRONTEND_CODER_MAX_STEPS", 256)))
    elif agent == "integrator" and not strict_max_steps:
        max_steps = max(int(max_steps or 0), int(getattr(C, "INTEGRATOR_MAX_STEPS", 256)))
    else:
        max_steps = int(max_steps or C.AGENT_MAX_STEPS)
    effective_gate_overwrite = (not read_only) if gate_overwrite is None else bool(gate_overwrite)
    res = AgentResult(agent)
    task_token = _next_task_token(agent)
    # Clear any previous in-flight state for this specific task token
    in_flight = run.work / f"IN_FLIGHT_{agent}_{task_token}.json"
    if in_flight.exists():
        try:
            in_flight.unlink()
        except OSError:
            pass
    messages = [{"role": "system", "content": run.system(agent, read_only)},
                {"role": "user", "content": task}]
    llm.say(agent, f"task started{(': ' + label) if label else ''}")
    idle, extra_after_done, abort_done_rejects = 0, 0, 0
    consecutive_idle_resends = 0
    completed_actions: list[str] = []
    chain = C.agent_chain(agent)
    agent_ctx_chars = C.context_chars_for_model(*chain[0]) if chain else C.CONTEXT_CHARS
    step = 0
    last_edit_step = 0
    grace_granted = 0
    while step < max_steps:
        step += 1
        res.steps = step
        _compact(messages, max_chars=agent_ctx_chars)
        try:
            reply = llm.chat(agent, messages, task_token=task_token)
        except llm.AllModelsFailed as e:
            res.error = str(e)
            try:
                if in_flight.exists():
                    in_flight.unlink()
            except OSError:
                pass
            llm.say(agent, f"gave up: {e}")
            llm.banner("master", "ALL MODELS FAILED — HALTING PROGRAM",
                       f"Agent '{agent}' could not proceed on task: {label or agent}.\n"
                       f"All models in the chain failed (connection error, rate limits, or API outage):\n{e}\n"
                       f"Halting program execution immediately without marking phase as failed.")
            raise SystemExit(f"HALTING: All models failed for agent '{agent}' ({e})")
        text = reply.text
        messages.append({"role": "assistant", "content": text})
        actions = tools.parse_actions(text)
        observations, done_summary = [], None
        for a in actions:
            completed_actions.append(f"{a.kind}:{a.data.get('path') or a.data.get('command') or ''}")
            if a.kind == "done":
                done_summary = a.data.get("summary", "")
                continue
            if read_only and a.kind in ("file", "edit"):
                try:
                    target = run.ws.resolve(a.data["path"], write=True) if a.data.get("path") else None
                except PermissionError:
                    target = None
                if target is None or run.work not in target.parents:
                    observations.append(f"[refused] read-only task: you may only write under {C.WORK_DIR_NAME}/")
                    continue
            try:
                obs = run.ws.execute(a, agent, gate_overwrite=effective_gate_overwrite)
            except TypeError:
                obs = run.ws.execute(a, agent)
            if a.kind in ("file", "edit") and not obs.startswith(("[refused]", "[CONFIRMATION REQUIRED]")):
                res.wrote.append(a.data["path"])
                last_edit_step = step
            observations.append(obs)
        active_target = next((a.data.get("path", "") for a in actions if a.data.get("path")), "")
        _save_in_flight_state(run, agent, task, label, active_target, observations, completed_actions, [a.kind for a in actions], task_token=task_token)
        if done_summary is not None:
            has_non_done_actions = any(a.kind != "done" for a in actions)
            prior_tool_executed = any(not c.startswith("done:") for c in completed_actions)
            if _ABORT_DONE_RE.search(done_summary) and prior_tool_executed:
                abort_done_rejects += 1
                llm.say(agent, f"Rejected abort-style DONE: (tools actually executed; attempt {abort_done_rejects})")
                if abort_done_rejects >= 2 and getattr(reply, "model", None) and ":" in reply.model:
                    p, m = reply.model.split(":", 1)
                    llm._demote((p, m))
                observations.append(
                    "Your tool calls executed and returned the results above — continue fixing the task. "
                    "Make sure you are not continuing to generate text past a ```tool block within a "
                    "single response, assuming the environment returned nothing, retrying more ```tool "
                    "blocks inside the same response, and then falsely concluding the tool channel is "
                    "dead with an abort DONE: line — stop immediately after emitting each ```tool block "
                    "so run_agent() can execute it and return the real result in the next turn."
                )
            elif has_non_done_actions:
                llm.say(agent, "Ignoring DONE: in the same turn as tool calls; returning tool observations first")
                observations.append(
                    "Your tool calls executed and returned the results above, so DONE: was ignored for "
                    "this turn. Review the observations above and stop after any further ```tool block; "
                    "only emit DONE: in its own standalone turn after all tool results have been reviewed."
                )
            else:
                problems = [o for o in observations if _BAD_OBS.search(o)]
                missing = [p for p in (must_write or []) if not (run.repo / p).exists() and not Path(p).exists()]
                invalid = validate() if validate and not missing else None
                if missing or invalid:
                    diag = diagnose_agent_failure(run, agent, messages=messages, missing_files=missing or must_write, observations=observations, error=invalid or "missing required files", last_text=text)
                    observations.append("You said DONE, but: " + (
                        f"these files are still missing: {', '.join(missing)}. Write them now."
                        if missing else f"{invalid}. Fix it.") + f"\n\n{diag}")
                elif problems and extra_after_done < 2:
                    extra_after_done += 1
                    diag = diagnose_agent_failure(run, agent, messages=messages, observations=observations, error="failures or warnings in observations", last_text=text)
                    observations.append("You said DONE, but the results above show failures or warnings. Fix them, "
                                        "or if they are not caused by your change, say so in a new DONE line." + f"\n\n{diag}")
                else:
                    res.summary, res.finished = done_summary or text[-600:], True
                    llm.say(agent, f"DONE: {tools.clip(res.summary, 600)}")
                    try:
                        if in_flight.exists():
                            in_flight.unlink()
                    except OSError:
                        pass
                    return res
        if not actions:
            idle += 1
            missing = [p for p in (must_write or []) if not (run.repo / p).exists() and not Path(p).exists()]
            if idle >= 10:
                consecutive_idle_resends += 1
                if consecutive_idle_resends > 50:
                    res.error = f"idle limit exceeded: {consecutive_idle_resends} consecutive failed tool attempts"
                    llm.say(agent, res.error)
                    try:
                        if in_flight.exists():
                            in_flight.unlink()
                    except OSError:
                        pass
                    return res
                llm.say(agent, f"Idle counter reached {idle} (no valid tool actions parsed); discarding latest turn from {reply.model} and re-sending turn...")
                if messages and messages[-1].get("role") == "assistant":
                    messages.pop()
                idle -= 1
                step = max(0, step - 1)
                if reply.model and ":" in reply.model:
                    p, m = reply.model.split(":", 1)
                    llm._demote((p, m))
                continue

            diag = diagnose_agent_failure(run, agent, messages=messages, missing_files=missing, error="idle without tool actions", last_text=text)
            guide = _tool_format_guide(agent=agent, missing=missing, idle=idle)
            messages.append({"role": "user", "content": f"{guide}\n\n{diag}" if diag else guide})
            continue
        idle = 0
        consecutive_idle_resends = 0
        obs_text = "\n\n".join(f"--- result {i + 1} ---\n{o}" for i, o in enumerate(observations))
        left = max_steps - step
        if left <= 0 and last_edit_step > 0 and (step - last_edit_step) <= 2 and grace_granted == 0:
            grace_granted = 10
            max_steps += 10
            left = max_steps - step
            llm.say(agent, f"Active file edits detected near step limit (last edit step {last_edit_step}); granted {grace_granted}-step grace extension (new limit: {max_steps})")
            obs_text += f"\n\n[GRACE EXTENSION GRANTED: Active file edits detected. You have {left} step(s) left. Finish remaining edits now and conclude with DONE:]"
        elif left <= 4:
            obs_text += f"\n\n[only {left} step(s) left: write the remaining files now and finish with DONE:]"
        messages.append({"role": "user", "content": obs_text or "(no results)"})
    missing = [p for p in (must_write or []) if not (run.repo / p).exists() and not Path(p).exists()]
    res.error = res.error or (f"step limit reached; missing: {missing}" if missing else "step limit reached")
    llm.say(agent, res.error)
    try:
        if in_flight.exists():
            in_flight.unlink()
    except OSError:
        pass
    if hasattr(run, "save"):
        run.save()
    if not halt_on_step_limit:
        return res
    llm.banner("master", "STEP LIMIT REACHED — HALTING PROGRAM",
               f"Agent '{agent}' reached its step limit ({max_steps} steps) on task: {label or agent}.\n"
               f"Details: {res.error}\n"
               f"Halting program execution immediately.")
    raise SystemExit(f"HALTING: Step limit reached for agent '{agent}' ({res.error})")


# ====================================================================== phases
def phase_master(run: Run) -> None:
    if run.done("master"):
        llm.say("master", "specialist prompts already confirmed (resuming)")
        return
    llm.banner("master", "PROMPT AUDIT", "Reviewing the task and tuning every specialist's system prompt...")
    spec_files = [f.name for f in docs.collect(run.specs)] if run.specs else []
    overview = run.ws.list_dir(".", 2)
    specialists = [a for a in P.BASE_PROMPTS if a != "master"]
    user = f"""TASK:
{run.task}

TARGET REPOSITORY: {run.repo}
{overview}

SPECIFICATION FILES: {', '.join(spec_files) or '(none supplied: requirements come from the task text)'}

{run.env_facts}

SPECIALISTS (their general base prompts are already written; you add task-specific guidance):
""" + "\n".join(f"- {a}: {P.TITLES[a]}" for a in specialists) + """

Reply with ONE JSON object in a ```json block:
{
  "task_brief": "the goal restated precisely; the concrete deliverables (backend, frontend, integration, database changes, tests); acceptance criteria",
  "addenda": {"inspector": "...", "planner": "...", "backend_coder": "...", "frontend_coder": "...",
              "integrator": "...", "tester": "...", "auditor": "...", "verifier": "...", "debugger": "..."},
  "risks": ["the most likely ways this task fails or ends up incomplete"]
}
Each addendum: 4-8 short bullet lines specific to THIS task and THIS stack (what to look for, what to
deliver, the quality bar, traps such as secondary lifecycles, role-dependent behaviour, unwired routes,
missing migrations, frontend build errors). Do not repeat the base prompt; do not invent file paths you
have not seen in the listing above."""
    data = {}
    try:
        reply = llm.ask("master", P.BASE_PROMPTS["master"], user)
        data = extract_json(reply.text) or {}
    except llm.AllModelsFailed as e:
        llm.say("master", f"prompt audit unavailable ({e}); using the base prompts")
    if not isinstance(data, dict):
        if isinstance(data, list) and data and isinstance(data[0], dict):
            data = data[0]
        else:
            data = {}
    addenda = data.get("addenda") or {}
    run.state["task_brief"] = str(data.get("task_brief") or run.task)
    run.state["risks"] = as_list(data.get("risks"))
    run.prompts = {"master": P.BASE_PROMPTS["master"]}
    for a in specialists:
        add = addenda.get(a)
        if isinstance(add, list):
            add = "\n".join(f"- {x}" for x in add)
        run.prompts[a] = P.BASE_PROMPTS[a] + (
            f"\n\nTASK-SPECIFIC GUIDANCE FROM THE MASTER ARCHITECT:\n{add.strip()}" if add and len(add) > 20 else "")
    out = ["# Confirmed system prompts\n", f"## Task brief\n{run.state['task_brief']}\n"]
    for a, ptxt in run.prompts.items():
        llm.banner(a, f"CONFIRMED SYSTEM PROMPT ({P.TITLES[a]})", ptxt)
        out.append(f"## {a} — {P.TITLES[a]}\n```\n{ptxt}\n```\n")
    if run.state["risks"]:
        llm.banner("master", "RISKS TO WATCH", "\n".join(f"- {r}" for r in run.state["risks"]))
    run.file("PROMPTS.md").write_text("\n".join(out), encoding="utf-8")
    run.mark("master")


# ---------------------------------------------------------------- checks
def _error_signature(text: str) -> str:
    """Normalize failure output by stripping volatile timestamps, timings, addresses, and temp paths."""
    if not text:
        return ""
    tail = text[-600:]
    # Strip ISO timestamps and times (HH:MM:SS, etc.)
    tail = re.sub(r"\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?\b", "", tail)
    tail = re.sub(r"\b\d{1,2}:\d{2}:\d{2}(?:\.\d+)?\b", "", tail)
    # Strip execution timings (e.g., in 0.14s, 12ms, 3.42s)
    tail = re.sub(r"\b(?:in\s+)?\d+(?:\.\d+)?\s*(?:ms|s|seconds|sec|minutes|min)\b", "", tail, flags=re.I)
    # Strip hex memory addresses (e.g., 0x0000021A...)
    tail = re.sub(r"\b0x[0-9a-fA-F]+\b", "", tail)
    # Strip transient temporary directory hashes
    tail = re.sub(r"(?:tmp|temp)[\\/][a-zA-Z0-9_\-]+", "", tail, flags=re.I)
    normalized = " ".join(tail.split())
    return hashlib.md5(normalized.encode("utf-8", errors="ignore")).hexdigest()


def run_checks(run: Run, checks: list[dict], title: str) -> dict:
    llm.banner("verifier", title, f"{len(checks)} check(s)")
    results = {}
    for c in checks:
        name = str(c.get("name") or c.get("command"))[:60]
        code, out, secs = run.ws.run(str(c.get("command", "")), str(c.get("cwd") or "."),
                                     c.get("timeout"), agent="verifier")
        results[name] = {"ok": code == 0, "code": code, "seconds": round(secs, 1), "command": c.get("command"),
                         "output": out}
        llm.say("verifier", f"{'PASS' if code == 0 else 'FAIL'}  {name:<34} {secs:6.1f}s")
    return results


def _valid_checks(run: Run) -> str | None:
    data = read_json(run.file("checks.json"))
    raw = data if isinstance(data, list) else (data.get("checks") if isinstance(data, dict) else None)
    if not isinstance(raw, list) or not raw:
        return f"{C.WORK_DIR_NAME}/checks.json must be a JSON object with a non-empty \"checks\" list (or list of checks)"
    return None


CHECKS_FORMAT = """FILE: {work}/checks.json
```json
{{"checks": [
  {{"name": "short_snake_case", "command": "exact command", "cwd": ".", "category":
    "compile|framework|migrations|lint|boundary|schema|tests|frontend_types|frontend_tests|frontend_build",
    "purpose": "what it proves", "timeout": 600}}
]}}
```"""


def phase_checks(run: Run) -> None:
    if run.done("checks"):
        return
    task = f"""Discover how THIS repository verifies itself, and record the exact verification commands.

Look at task runner files (Makefile, justfile, taskfile), package manifests and their scripts, CI workflow
files, check-script folders, test and lint configuration. Work out the exact invocation that works in this
environment (use the repository's own virtualenv/tooling; on Windows use the right executable paths).
Try each candidate command ONCE with run_command to confirm it starts correctly. A command that fails
because the repository is broken or because a service (e.g. a database) is not running is still a valid
check: keep it and note the reason in its "purpose".

Include every check the CI runs (compile/system checks, migration consistency, linters, architecture or
boundary checks, generated-artifact consistency, backend tests, frontend type-check, frontend tests,
frontend build). Use check/dry-run forms only: never commands that start servers, deploy, or rewrite files
(formatters in write mode, schema regeneration). Order from fast to slow.

Then write the list:
{CHECKS_FORMAT.format(work=C.WORK_DIR_NAME)}
and finish with DONE:."""
    run_agent(run, "verifier", task, read_only=True, max_steps=int(getattr(C, "VERIFIER_MAX_STEPS", 256)),
              must_write=[f"{C.WORK_DIR_NAME}/checks.json"], validate=lambda: _valid_checks(run),
              label="discover verification commands")
    raw_checks = read_json(run.file("checks.json"), {}) or {}
    checks = raw_checks if isinstance(raw_checks, list) else (raw_checks.get("checks", []) if isinstance(raw_checks, dict) else [])
    run.state["checks"] = checks
    if checks:
        # 1. Untouched baseline: record exact initial state before any setup attempt
        base_pristine = run_checks(run, checks, "BASELINE (untouched repository)")
        pristine_classified = {}
        for k, v in base_pristine.items():
            status = "pass" if v["ok"] else ("unavailable" if any(w in v["output"].lower() for w in ("not found", "no such file", "cannot find", "command not found")) else "pre-existing failure")
            pristine_classified[k] = {
                "ok": v["ok"],
                "status": status,
                "output": v["output"]
            }
        run.state["baseline_pristine"] = pristine_classified

        # 2. Controlled environment setup (e.g. create .env if missing from .env.example)
        env_file = run.repo / ".env"
        env_example = run.repo / ".env.example"
        setup_performed = False
        if not env_file.exists() and env_example.exists():
            try:
                shutil.copyfile(env_example, env_file)
                llm.say("verifier", "Copied .env.example to .env to stabilize baseline environment")
                setup_performed = True
            except Exception:
                pass

        # 3. Active baseline: record operational state post-setup
        base_active = run_checks(run, checks, "BASELINE (active environment post-setup)" if setup_performed else "BASELINE (active environment)")
        run.state["baseline_active"] = {k: v["ok"] for k, v in base_active.items()}
        run.state["baseline"] = run.state["baseline_active"]  # Backwards compatibility
        run.state["baseline_signatures"] = {
            k: _error_signature(v.get("output", ""))
            for k, v in base_active.items() if not v.get("ok")
        }
        bad = [k for k, v in base_active.items() if not v["ok"]]
        if bad:
            llm.banner("verifier", "PRE-EXISTING ACTIVE FAILURES",
                       "These fail in the active environment before any agent changes (pre-existing issues). Recorded in "
                       "state.json so pre-existing issues are distinguished from new regressions:\n" + "\n".join(
                           f"- {k}: {base_active[k]['output']}" for k in bad))
    else:
        llm.say("verifier", "no verification commands found; the network will rely on compile checks and tests")
    run.mark("checks")


# ---------------------------------------------------------------- inspect
def phase_inspect(run: Run) -> None:
    if run.done("inspect"):
        return
    task = f"""Produce the Codebase Conventions Guide that every other agent will follow.

TASK: {run.task}

MASTER'S BRIEF: {run.state.get('task_brief', '')}

Explore the repository thoroughly by tracing real execution paths: locate build/dependency files,
inspect the closest existing reference module end-to-end (models -> services -> API -> routing -> frontend -> tests),
and discover the exact auth/permission mechanisms and CI checks. Ground each section in concrete code snippets.

Then write {C.WORK_DIR_NAME}/CONVENTIONS.md with these sections, using EXACT paths and names:
1. Stack & tooling: languages, frameworks and versions; how to run the repo's Python/Node tools here.
2. Repository layout: one line per important folder.
3. Reference module anatomy: for each layer, the exact file path(s) of the reference implementation and
   the pattern to copy (base classes, decorators, permission classes, registration calls, short verbatim
   code idioms where they matter).
4. Authentication, roles & permissions: how identity, roles/designations and permissions are represented
   and checked; how a module declares permissions and grants them to roles; the exact existing role names
   you can find (and where they are defined).
5. Backend conventions: models and ID/foreign-key rules, transactions/services, selectors, API layer
   (views, serializers/schemas, routers, URL prefixes, error format), settings registration, migrations.
6. Frontend conventions: shell/layout, module registry and route registration, navigation, API client and
   data fetching, component library, forms, tables, notifications, how pages check roles/permissions.
7. Integration touchpoints: numbered list of EXACT files a new module must change and what to add,
   each with a short snippet of an existing entry to copy.
8. Enforced rules & checks: every boundary/lint/architecture rule and the command that checks it.
9. Testing conventions: runner, layout, fixtures/factories, how identity and external services are faked.
10. Pitfalls: things that commonly break the build or the checks in this repository.
Finish with DONE:."""
    run_agent(run, "inspector", task, read_only=True, max_steps=160,
              must_write=[f"{C.WORK_DIR_NAME}/CONVENTIONS.md"], label="codebase conventions")
    if not run.file("CONVENTIONS.md").exists():
        run.file("CONVENTIONS.md").write_text("# Conventions\n(inspector could not finish; agents must read "
                                              "the repository themselves)\n" + run.ws.list_dir(".", 3),
                                              encoding="utf-8")
    run.mark("inspect")


# ---------------------------------------------------------------- requirements
EXTRACT_FORMAT = """{
 "requirements": [{"id": "exact ID as written, or \\"\\" if the statement has none", "kind":
   "functional|business_rule|use_case|workflow|ui|data|report|notification|constraint|validation|role|nfr|other",
   "title": "short name", "statement": "the COMPLETE normative content: actors, conditions, numbers, limits,
   dates/periods, formulas, alternate and exception flows, preconditions and postconditions",
   "related": ["other IDs it references"]}],
 "roles": [{"id": "", "name": "", "responsibilities": ""}],
 "entities": [{"name": "", "fields": ["field: meaning/type/constraint"], "notes": ""}],
 "state_machines": [{"name": "", "states": [""], "transitions": [{"from": "", "event": "", "to": "",
   "actor": "", "guard": "", "ids": [""]}]}],
 "ui": [{"screen": "", "role": "", "elements": ""}],
 "glossary": [{"term": "", "meaning": ""}]
}"""


def _merge_extractions(parts: list[dict], index: docs.SpecIndex | None) -> dict:
    reqs: dict[str, dict] = {}
    derived = 0
    roles, entities, machines, ui, glossary = {}, {}, {}, [], {}
    for p in parts:
        if not isinstance(p, dict):
            continue
        for r in as_list(p.get("requirements")):
            if not isinstance(r, dict):
                continue
            rid = str(r.get("id") or "").strip()
            if not rid or not docs.ID_RE.fullmatch(rid):
                derived += 1
                rid = f"DER-{derived:03d}"
            cur = reqs.get(rid)
            if cur is None or len(str(r.get("statement", ""))) > len(str(cur.get("statement", ""))):
                r = dict(r, id=rid)
                if cur:
                    r["related"] = sorted(set(as_list(cur.get("related"))) | set(as_list(r.get("related"))))
                reqs[rid] = r
        for r in as_list(p.get("roles")):
            if isinstance(r, dict) and r.get("name"):
                k = str(r["name"]).lower()
                if k not in roles or len(str(r.get("responsibilities", ""))) > len(str(roles[k].get("responsibilities", ""))):
                    roles[k] = r
        for e in as_list(p.get("entities")):
            if isinstance(e, dict) and e.get("name"):
                k = str(e["name"]).lower()
                cur = entities.setdefault(k, {"name": e["name"], "fields": [], "notes": ""})
                for f in as_list(e.get("fields")):
                    if f not in cur["fields"]:
                        cur["fields"].append(f)
                if len(str(e.get("notes", ""))) > len(cur["notes"]):
                    cur["notes"] = str(e.get("notes", ""))
        for m in as_list(p.get("state_machines")):
            if isinstance(m, dict) and m.get("name"):
                k = str(m["name"]).lower()
                cur = machines.setdefault(k, {"name": m["name"], "states": [], "transitions": []})
                for s in as_list(m.get("states")):
                    if s not in cur["states"]:
                        cur["states"].append(s)
                for t in as_list(m.get("transitions")):
                    if t not in cur["transitions"]:
                        cur["transitions"].append(t)
        ui += [u for u in as_list(p.get("ui")) if isinstance(u, dict)]
        for g in as_list(p.get("glossary")):
            if isinstance(g, dict) and g.get("term"):
                glossary[str(g["term"]).lower()] = g
    # every ID the documents define must be in the matrix, even if the model skipped it
    if index:
        for k in index.ids():
            if k not in reqs:
                body = index.lookup([k], 1500)
                reqs[k] = {"id": k, "kind": "other", "title": index.title(k), "statement": body,
                           "related": [], "source": "index"}
    return {"requirements": sorted(reqs.values(), key=lambda r: r["id"]), "roles": list(roles.values()),
            "entities": list(entities.values()), "state_machines": list(machines.values()), "ui": ui,
            "glossary": list(glossary.values())}


def phase_requirements(run: Run) -> None:
    spec_dir = run.work / "spec"
    if run.done("requirements"):
        if (spec_dir / "spec_index.json").exists():
            run.index = docs.SpecIndex.load(spec_dir)
        return
    if run.specs:
        llm.banner("inspector", "SPECIFICATION EXTRACTION", "\n".join(f"- {f}" for f in run.specs))
        run.index = docs.SpecIndex.build(run.specs, log=lambda m: llm.say("inspector", m))
        run.index.save(spec_dir)
        if docs.IMAGE_LOG:
            llm.say("inspector", f"diagram images: {sum('transcribed' in x for x in docs.IMAGE_LOG)} transcribed, "
                                 f"{sum('transcribed' not in x for x in docs.IMAGE_LOG)} not read")
        llm.say("inspector", f"{len(run.index.text):,} characters, {len(run.index.ids())} requirement IDs found: "
                             + ", ".join(f"{g} x{len(v)}" for g, v in run.index.kinds().items()))
        pieces = docs.chunks(run.index.text, 12000)
    else:
        pieces = [run.task]
    system = run.prompts.get("inspector", P.BASE_PROMPTS["inspector"])

    def extract(i_piece):
        i, piece = i_piece
        user = (f"TASK CONTEXT: {run.task}\n\nThis is part {i + 1} of {len(pieces)} of the specification. "
                "Extract all distinct normative requirements (rules, constraints, formulas, workflows, permissions). "
                "Preserve exact IDs, formulas, and conditions. Only extract entities, roles, or state machines if they "
                "are explicitly defined in this segment. Do not invent unstated fields. Reply with ONE JSON "
                f"object in a ```json block:\n{EXTRACT_FORMAT}\n\n===== SPECIFICATION PART {i + 1} =====\n{piece}")
        for attempt in range(2):
            try:
                rep = llm.ask("inspector", system, user, temperature=0.0)
                data = extract_json(rep.text)
                if isinstance(data, dict):
                    llm.say("inspector", f"part {i + 1}/{len(pieces)}: {len(as_list(data.get('requirements')))} "
                                         f"requirements, {len(as_list(data.get('state_machines')))} state machines")
                    return data
            except llm.AllModelsFailed as e:
                llm.say("inspector", f"part {i + 1}: {e}")
                llm.banner("master", "ALL MODELS FAILED — HALTING PROGRAM",
                           f"Inspector could not extract requirements: all models failed.\n{e}\n"
                           f"Halting program execution immediately.")
                raise SystemExit(f"HALTING: All models failed for inspector ({e})")
        return {}

    parts = parallel(extract, list(enumerate(pieces)))
    matrix = _merge_extractions(parts, run.index)
    write_json(run.file("REQUIREMENTS.json"), matrix)
    md = ["# Requirements Matrix\n", f"{len(matrix['requirements'])} requirements, {len(matrix['roles'])} roles, "
          f"{len(matrix['entities'])} entities, {len(matrix['state_machines'])} state machines\n",
          "## Roles", *[f"- **{r.get('name')}** ({r.get('id', '')}): {r.get('responsibilities', '')}" for r in matrix["roles"]],
          "\n## State machines"]
    for m in matrix["state_machines"]:
        md.append(f"### {m['name']}\nStates: {', '.join(map(str, m['states']))}")
        md += [f"- {t.get('from')} --{t.get('event')}--> {t.get('to')} (actor: {t.get('actor', '')}; guard: "
               f"{t.get('guard', '')})" for t in m["transitions"] if isinstance(t, dict)]
    md.append("\n## Entities")
    md += [f"- **{e['name']}**: {'; '.join(map(str, e['fields']))}" for e in matrix["entities"]]
    md.append("\n## Requirements\n| ID | kind | title | statement |\n|---|---|---|---|")
    for r in matrix["requirements"]:
        st = " ".join(str(r.get("statement", "")).split()).replace("|", "/")
        md.append(f"| {r['id']} | {r.get('kind', '')} | {str(r.get('title', '')).replace('|', '/')} | {st} |")
    run.file("REQUIREMENTS.md").write_text("\n".join(md), encoding="utf-8")
    llm.banner("inspector", "REQUIREMENTS MATRIX",
               f"{len(matrix['requirements'])} requirements | roles: {', '.join(str(r.get('name')) for r in matrix['roles'])}\n"
               f"state machines: {', '.join(m['name'] for m in matrix['state_machines'])}\n"
               f"entities: {', '.join(e['name'] for e in matrix['entities'])}")
    run.mark("requirements")


def requirements(run: Run) -> dict:
    d = read_json(run.file("REQUIREMENTS.json"), {}) or {}
    if isinstance(d, list):
        return {"requirements": d}
    return d if isinstance(d, dict) else {}


def required_ids(run: Run) -> list[str]:
    out = []
    for r in as_list(requirements(run).get("requirements", [])):
        if not isinstance(r, dict):
            continue
        kind = str(r.get("kind", "")).lower()
        if kind in REQUIRED_KINDS or (kind == "other" and r.get("source") != "index"):
            out.append(r["id"])
    return out


def req_digest(run: Run, width: int = 150) -> str:
    m = requirements(run)
    lines = ["ROLES:"] + [f"- {r.get('id', '')} {r.get('name')}: {str(r.get('responsibilities', ''))}"
                          for r in as_list(m.get("roles", [])) if isinstance(r, dict)]
    lines.append("STATE MACHINES:")
    for sm in as_list(m.get("state_machines", [])):
        if isinstance(sm, dict):
            lines.append(f"- {sm.get('name')}: states {', '.join(map(str, as_list(sm.get('states', []))))}")
            lines += [f"    {t.get('from')} -[{t.get('event')}; {t.get('actor', '')}; {t.get('guard', '')}]-> {t.get('to')}"
                      for t in as_list(sm.get("transitions", [])) if isinstance(t, dict)]
    lines.append("ENTITIES:")
    lines += [f"- {e.get('name')}: {'; '.join(map(str, as_list(e.get('fields', []))))}"
              for e in as_list(m.get("entities", [])) if isinstance(e, dict)]
    lines.append("REQUIREMENTS (ID [kind] title: statement):")
    for r in as_list(m.get("requirements", [])):
        if isinstance(r, dict):
            st = " ".join(str(r.get("statement", "")).split())
            lines.append(f"- {r.get('id')} [{r.get('kind', '')}] {r.get('title', '')}: {st[:width]}")
    return "\n".join(lines)


def req_text(run: Run, ids: list[str], budget: int | None = None) -> str:
    ids = docs.find_ids(" ".join(map(str, ids))) or [i for i in ids if str(i).startswith("DER-")]
    out = run.index.lookup(ids, budget or 200000) if run.index else ""
    m = {r["id"]: r for r in as_list(requirements(run).get("requirements", [])) if isinstance(r, dict) and "id" in r}
    extra = [f"{i}: {m[i].get('statement', '')}" for i in ids if i in m and (i.startswith("DER-") or i not in out)]
    combined = out + ("\n\n" + "\n".join(extra) if extra else "")
    return combined if budget is None else combined[:budget + 3000]


# ---------------------------------------------------------------- plan
DESIGN_FORMAT = """{
 "summary": "what will be built, in 5-10 lines",
 "module": {"name": "", "backend_root": "", "frontend_root": "", "api_prefix": "", "ui_base_route": ""},
 "role_mapping": [{"spec_role": "", "repo_roles": ["exact role/designation names used by the repo"], "notes": ""}],
 "permissions": [{"code": "", "label": "", "granted_to": ["spec roles"], "requirements": ["IDs"]}],
 "entities": [{"name": "", "purpose": "", "fields": [{"name": "", "type": "", "constraints": ""}],
               "requirements": ["IDs"]}],
 "state_machines": [{"entity": "", "states": [""], "transitions": [{"from": "", "event": "", "to": "",
    "permission": "", "guards": "", "side_effects": "", "requirements": ["IDs"]}]}],
 "rules": [{"name": "", "logic": "precise formula/condition", "enforced_in": "", "requirements": ["IDs"]}],
 "services": [{"name": "", "operations": [{"name": "", "does": "", "requirements": ["IDs"]}]}],
 "api": [{"method": "", "path": "", "operation": "", "permission": "", "requirements": ["IDs"]}],
 "ui_pages": [{"route": "", "title": "", "roles": [""], "purpose": "", "components": "", "api": [""],
               "requirements": ["IDs"]}],
 "navigation": [{"label": "", "route": "", "permission": ""}],
 "scheduled_jobs": [{"name": "", "does": "", "requirements": ["IDs"]}],
 "integration": [{"file": "exact existing file", "change": ""}],
 "decisions": [{"question": "", "decision": "", "requirements": ["IDs"]}]
}"""

FILE_PLAN_FORMAT = """{"files": [
  {"path": "exact/relative/path.ext", "action": "create|modify",
   "agent": "backend_coder|frontend_coder|integrator|tester",
   "purpose": "what this file contains", "interface": "public classes/functions/components/exports it must provide",
   "requirements": ["IDs implemented or tested here"], "depends_on": ["paths of planned files imported, or views/models wired and validated by this file"],
   "reference": "path of the existing repository file whose pattern to mirror"}
]}"""


def _valid_design(run: Run) -> str | None:
    d = read_json(run.file("DESIGN.json"))
    if not isinstance(d, dict) or not any(d.get(k) for k in ("entities", "services", "api", "ui_pages", "rules")):
        return (f"{C.WORK_DIR_NAME}/DESIGN.json must be valid JSON in the given format (entities, services, api, "
                f"ui_pages ...)")
    return None


def _check_path_safety(p_str: str, label: str) -> str | None:
    if not isinstance(p_str, str) or not p_str.strip():
        return f"INVALID PATH: {label} is empty or not a string"
    norm = p_str.replace("\\", "/")
    if norm.startswith("/") or ":" in norm or norm.startswith("//"):
        return f"UNSAFE PATH: '{p_str}' in {label} must be a relative repository path (cannot be absolute, UNC, or drive-rooted)"
    parts = norm.split("/")
    if ".." in parts:
        return f"UNSAFE PATH: '{p_str}' in {label} cannot contain path traversal ('..')"
    return None


def _valid_plan(run: Run) -> str | None:
    """Validate FILE_PLAN.json structure, path safety, agent ownership, broken links, cycles, and requirement coverage."""
    plan_file = run.file("FILE_PLAN.json")
    if not plan_file.exists():
        return f"{C.WORK_DIR_NAME}/FILE_PLAN.json does not exist"
    repo_root = getattr(run, "repo", None) or plan_file.parent.parent
    work_dir = getattr(run, "work", None) or plan_file.parent
    cmd = [sys.executable, str(VALIDATE_PLAN_SCRIPT), "--repo", str(repo_root), "--work-dir", str(work_dir)]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            out = (proc.stdout or proc.stderr or "").strip()
            return out or f"{C.WORK_DIR_NAME}/FILE_PLAN.json failed mechanical validation"
        return None
    except Exception as e:
        return f"Error validating FILE_PLAN.json: {e}"


def plan_files(run: Run) -> list[dict]:
    d = read_json(run.file("FILE_PLAN.json"), {}) or {}
    out, seen = [], set()
    raw = d if isinstance(d, list) else (d.get("files") if isinstance(d, dict) else [])
    for f in as_list(raw):
        if not isinstance(f, dict):
            continue
        p = f.get("path") or f.get("file")
        if not p:
            continue
        clean_path = str(p).strip().lstrip("./").replace("\\", "/")
        f["path"] = clean_path
        if clean_path in seen:
            # Merge requirements into the existing entry rather than silently discarding
            existing = next((x for x in out if x["path"] == clean_path), None)
            if existing:
                existing["requirements"] = list(dict.fromkeys(existing["requirements"] + [str(x) for x in as_list(f.get("requirements"))]))
                existing["depends_on"] = list(dict.fromkeys(existing["depends_on"] + [str(x).strip().lstrip("./").replace("\\", "/") for x in as_list(f.get("depends_on"))]))
            continue
        seen.add(clean_path)
        if not f.get("agent") or f["agent"] not in CODER_AGENTS:
            path_str = f["path"]
            if path_str.startswith("client/"):
                f["agent"] = "frontend_coder"
            elif "test" in path_str:
                f["agent"] = "tester"
            elif path_str.startswith(("config/", "registry/", "devtools/", "openapi/")):
                f["agent"] = "integrator"
            else:
                f["agent"] = "backend_coder"
        f["depends_on"] = [str(x).strip().lstrip("./").replace("\\", "/") for x in as_list(f.get("depends_on"))]
        f["requirements"] = [str(x) for x in as_list(f.get("requirements"))]
        out.append(f)
    return out


def coverage_gaps(run: Run) -> list[str]:
    covered = ids_in(plan_files(run)) | ids_in(read_json(run.file("DESIGN.json"), {}))
    return [i for i in required_ids(run) if i not in covered]


def render_blueprint(run: Run) -> str:
    raw_d = read_json(run.file("DESIGN.json"), {}) or {}
    d = raw_d if isinstance(raw_d, dict) else {}
    files = plan_files(run)
    out = [f"# Blueprint\n\n{d.get('summary', '')}\n", "## Role mapping"]
    out += [f"- {r.get('spec_role')} -> {', '.join(map(str, as_list(r.get('repo_roles'))))} {r.get('notes', '')}"
            for r in as_list(d.get("role_mapping")) if isinstance(r, dict)]
    out.append("\n## State machines")
    for sm in as_list(d.get("state_machines")):
        if isinstance(sm, dict):
            out.append(f"### {sm.get('entity')}\n| from | event | to | permission | guards |\n|---|---|---|---|---|")
            out += [f"| {t.get('from')} | {t.get('event')} | {t.get('to')} | {t.get('permission', '')} | {t.get('guards', '')} |"
                    for t in as_list(sm.get("transitions")) if isinstance(t, dict)]
    out.append("\n## API")
    out += [f"- {a.get('method')} {a.get('path')} — {a.get('operation')} ({a.get('permission', '')})"
            for a in as_list(d.get("api")) if isinstance(a, dict)]
    out.append("\n## Pages")
    out += [f"- {p.get('route')} {p.get('title')} — roles: {', '.join(map(str, as_list(p.get('roles'))))}"
            for p in as_list(d.get("ui_pages")) if isinstance(p, dict)]
    out.append(f"\n## Files ({len(files)})\n| path | agent | action | requirements |\n|---|---|---|---|")
    out += [f"| {f['path']} | {f['agent']} | {f.get('action', 'create')} | {', '.join(f['requirements'])[:120]} |"
            for f in files]
    gaps = coverage_gaps(run)
    out.append(f"\n## Uncovered requirements: {', '.join(gaps) if gaps else 'none'}")
    return "\n".join(out)


def get_plan_hash(run: Run) -> str:
    pf = run.file("FILE_PLAN.json")
    return hashlib.sha256(pf.read_bytes()).hexdigest() if pf.exists() else ""


VALIDATE_PLAN_SCRIPT = (C.HERE / "validate_plan.py").resolve()


def ensure_plan_validator_script(run: Run | None = None) -> Path:
    """Returns the path to the hardcoded package validate_plan.py script."""
    return VALIDATE_PLAN_SCRIPT


def build_slim_audit_task(run: Run) -> str:
    """Builds a focused, slim semantic audit prompt for the Auditor Agent (~3,500 tokens)."""
    files_summary = "\n".join(
        f"- {f.get('path')} ({f.get('agent')}): {len(f.get('requirements', []))} reqs, depends_on: {f.get('depends_on', [])}"
        for f in plan_files(run)
    )
    return f"""Audit this implementation plan semantically before coding begins. Do not edit repository source files or change FILE_PLAN.json. Mechanical validation (syntax, cycles, broken paths, ID coverage) has already been verified by the orchestrator.

PLAN FILE:
{C.WORK_DIR_NAME}/FILE_PLAN.json

DESIGN:
{C.WORK_DIR_NAME}/DESIGN.json

REQUIREMENTS:
{C.WORK_DIR_NAME}/REQUIREMENTS.json

PLANNED-FILE SUMMARY:
{files_summary}

Review the plan entries against the full requirement statements, design, and verified repository conventions.
Read targeted entries and source statements as needed; do not load entire large files into one response.

Check:
1. For each file's requirements, does the assigned scope belong to that file's purpose, interface, and architectural layer? (Flag a defect if leaf UI components like ActionButtons are assigned full backend lifecycles).
2. Do purpose and interface agree? Are declared public exports sufficient for planned callers?
3. Is each owner appropriate for the file's responsibility (e.g. shared platform files to integrator, tests to tester)?
4. Are semantic dependency edges justified by actual compilation, data model, or registration needs?
5. Is each reference relevant to the planned file and consistent with repository conventions?
6. Are there unresolved design conflicts or missing assignments that make implementation ambiguous?

Do not impose a universal rule that every screen needs a unique endpoint, every endpoint needs a screen, or every integration file belongs in the final wave. Report only defects supported by requirement, design, plan, or repository evidence.

Write your audit findings directly to {C.WORK_DIR_NAME}/PLAN_AUDIT.json using a FILE: block:
FILE: {C.WORK_DIR_NAME}/PLAN_AUDIT.json
```json
{{
  "defects": [
    {{
      "area": "requirements | purpose_interface | owner | dependency_semantics | reference | other",
      "problem": "specific unsupported, missing, or contradictory plan assignment",
      "fix": "specific change to the plan",
      "requirements": ["requirement IDs"],
      "files": ["repository-relative paths"]
    }}
  ]
}}
```
Return {{"defects": []}} only when no semantic plan defects remain. Finish with DONE:."""


def phase_plan(run: Run) -> None:
    if run.done("plan"):
        return
    ensure_plan_validator_script(run)
    conv = run.text("CONVENTIONS.md")
    digest = req_digest(run)
    design_task = f"""Design the complete solution. Read any repository file you need first (especially the
reference module named in the conventions guide), then write the design.

TASK: {run.task}
MASTER'S BRIEF: {run.state.get('task_brief', '')}

CONVENTIONS GUIDE (from the inspector):
{conv}

REQUIREMENTS MATRIX (digest; the full text of any ID is in {C.WORK_DIR_NAME}/REQUIREMENTS.md and
{C.WORK_DIR_NAME}/spec/SPEC_FULL.md — read them for details):
{digest}

Design for the FULL scope: every role, every lifecycle including auxiliary ones, every rule, every screen.
Map every specification role to the repository's real role mechanism. Write:
FILE: {C.WORK_DIR_NAME}/DESIGN.json
```json
{DESIGN_FORMAT}
```
then finish with DONE:."""
    if not run.file("DESIGN.json").exists() or _valid_design(run) is not None:
        run_agent(run, "planner", design_task, max_steps=64, must_write=[f"{C.WORK_DIR_NAME}/DESIGN.json"],
                  validate=lambda: _valid_design(run), label="design")

    files_task = f"""Turn the design into a file-by-file implementation plan.

DESIGN: {C.WORK_DIR_NAME}/DESIGN.json (read it)
{run.text('DESIGN.json')}

CONVENTIONS GUIDE (section 3 and 7 matter most):
{conv}

================================================================================
CRITICAL FIELD-BY-FIELD INSTRUCTIONS FOR FILE_PLAN.json:
================================================================================
For EVERY file entry in the plan, be rigorous and follow these field rules:

1. "path": Exact relative path. Keep files focused (one responsibility, ~400 lines max).
   AVOID: Deeply nested non-standard paths, absolute paths, path traversal ('..'), or touching unrelated platform modules.
2. "action": "create" for new files; "modify" for existing files.
   AVOID: Marking existing repository files as "create" (causes clobbering) or using any other action verbs.
3. "agent": Map strictly by responsibility:
   - Backend files (.py) -> backend_coder
   - Frontend files (.ts, .tsx) -> frontend_coder
   - Shared platform wiring (settings, root routing, shared registries, manifests) -> integrator
   - All tests -> tester
   AVOID: Assigning shared platform files to frontend/backend coders.
4. "purpose": Explicitly state the architectural responsibility and layer role
   (e.g., "Controlled presentation component: renders states and emits callbacks; does not import hooks",
    "Django ORM persistence model: defines entity tables, foreign keys, and DB constraints").
   AVOID: Vague, multi-responsibility, or kitchen-sink descriptions.
5. "interface": Explicit list of exported classes, functions, components, hooks, or types.
   AVOID: Unspecified export contracts or unneeded exports.
6. "requirements": Assign requirement IDs strictly matched to the file's architectural layer.
   - Leaf UI: display, styling, and action dispatch callbacks.
   - Container Pages: data fetching, mutation hooks, and workflow steps.
   - Domain / Services: business rules, formulas, validations, and state machines.
   - Models: database persistence, schemas, and constraints.
   AVOID: Dumping full-lifecycle backend workflows onto leaf presentation components; AVOID omitting required IDs or inventing IDs not in REQUIREMENTS.json.
7. "depends_on": Strict Directed Acyclic Graph (DAG) of PREREQUISITE files that must exist BEFORE this file
   can be written, imported, compiled, or registered.
   - Every dependency edge must represent an actual prerequisite (direct import, compilation, DB model, or registration).
   - If an integration or registration file directly imports or binds specific views/models (e.g. registry/permissions.json,
     root urls.py) and the repo's registration tools verify those targets during its turn, list those targets in "depends_on".
   - Do NOT add synthetic dependencies to static configuration files (e.g. .importlinter) merely because they mention module names,
     unless the file's generation tool actually requires those files to exist first.
   AVOID: Cycles, forward references to unwritten components, or nonexistent file paths.
8. "reference": Existing repository file whose idioms, imports, and styling to mirror.
   AVOID: Nonexistent files or non-idiomatic references.

================================================================================
IN-FLIGHT MECHANICAL VALIDATION BEFORE DONE:
================================================================================
Immediately after creating or editing FILE_PLAN.json:
1. Run the hardcoded mechanical validator using your run_command tool:
```tool
{{"action": "run_command", "command": "python validate_plan.py"}}
```
2. If the validator reports ANY syntax errors, dependency cycles, unknown file paths, invalid actions, or uncovered requirements:
   Fix them in FILE_PLAN.json immediately. Do NOT declare DONE: with failing checks.
3. Once the validator exits 0 with NO errors, finish with DONE:.

Write:
FILE: {C.WORK_DIR_NAME}/FILE_PLAN.json
```json
{FILE_PLAN_FORMAT}
```"""
    if not run.file("FILE_PLAN.json").exists() or _valid_plan(run) is not None:
        run_agent(run, "planner", files_task, max_steps=64, must_write=[f"{C.WORK_DIR_NAME}/FILE_PLAN.json"],
                  validate=lambda: _valid_plan(run), label="file plan")

    gaps = coverage_gaps(run)
    if gaps:
        llm.say("planner", f"{len(gaps)} requirement(s) not covered by the plan: asking the planner to cover them")
        gap_summary = ", ".join(gaps)
        diag = diagnose_agent_failure(run, "planner", error=f"{len(gaps)} uncovered requirements in plan")
        run_agent(run, "planner", f"""There are {len(gaps)} requirement IDs not yet mapped to any planned file in {C.WORK_DIR_NAME}/FILE_PLAN.json:
{gap_summary}

{diag}

EFFICIENT EXECUTION INSTRUCTIONS:
Do NOT manually read or paginate through hundreds of requirement statements with `read_file` — doing so will exhaust your step limit.
Instead, use a concise Python script via `run_command` to inspect `{C.WORK_DIR_NAME}/REQUIREMENTS.json` and update `{C.WORK_DIR_NAME}/FILE_PLAN.json` programmatically:

1. Load `{C.WORK_DIR_NAME}/REQUIREMENTS.json` and `{C.WORK_DIR_NAME}/FILE_PLAN.json`.
2. Inspect the `"related"` array of each unmapped requirement:
   - Atomic sub-requirements (e.g. AFR, sub-clauses) explicitly list their parent requirement IDs (e.g. SRS, CFR, BR, UC).
   - If a parent ID is already mapped to a file in `FILE_PLAN.json`, append the unmapped child ID to that file's `"requirements"` array (and to the corresponding test file).
3. For any remaining unmapped requirements (e.g. derived statements without explicit parents):
   - Map them to the most relevant domain model, service, UI page, or test file based on keywords in their title/statement.
4. Update {C.WORK_DIR_NAME}/FILE_PLAN.json (and DESIGN.json if the design misses them) so each is implemented by a file and tested by a test file. Use EDIT: or rewrite the file with FILE:, then run `python validate_plan.py` until it exits 0, then DONE:.""",
                  max_steps=64, validate=lambda: _valid_plan(run), label="cover gaps")

    # Crash-Resilient Bounded Plan & Audit Loop with Deep Schema Validation & Hash Binding
    MAX_AUDIT_ROUNDS = 3
    run.state.setdefault("plan_audit_completed_rounds", 0)

    while run.state["plan_audit_completed_rounds"] < MAX_AUDIT_ROUNDS:
        current_attempt = run.state["plan_audit_completed_rounds"] + 1

        # 1. Semantic Adversarial Audit
        run.file("PLAN_AUDIT.json").unlink(missing_ok=True)
        run_agent(run, "auditor", build_slim_audit_task(run), read_only=True, max_steps=64,
                  must_write=[f"{C.WORK_DIR_NAME}/PLAN_AUDIT.json"], label=f"plan audit (attempt {current_attempt})")

        # 2. Deep Schema Validation of Audit Deliverable
        audit_file = run.file("PLAN_AUDIT.json")
        if not audit_file.exists():
            llm.say("auditor", f"Audit output missing on round {current_attempt}: PLAN_AUDIT.json was not created.")
            defects = [{"area": "audit_output", "problem": "PLAN_AUDIT.json missing", "fix": "Re-run audit", "requirements": [], "files": []}]
        else:
            try:
                raw_audit = json.loads(audit_file.read_text(encoding="utf-8"))
                if not isinstance(raw_audit, dict) or "defects" not in raw_audit or not isinstance(raw_audit["defects"], list):
                    raise ValueError("PLAN_AUDIT.json must be a JSON object containing a 'defects' list")
                raw_defects = raw_audit["defects"]
                validated_defects = []
                for idx, d in enumerate(raw_defects):
                    if not isinstance(d, dict):
                        raise ValueError(f"Defect at index {idx} must be a JSON object")
                    for req_field in ("area", "problem", "fix", "requirements", "files"):
                        if req_field not in d:
                            raise ValueError(f"Defect at index {idx} missing required field '{req_field}'")
                    if not isinstance(d["requirements"], list) or not isinstance(d["files"], list):
                        raise ValueError(f"Defect at index {idx} fields 'requirements' and 'files' must be lists")
                    validated_defects.append(d)
                defects = validated_defects
            except Exception as e:
                llm.say("auditor", f"Audit output malformed on round {current_attempt}: {e}")
                defects = [{"area": "audit_output", "problem": f"Malformed PLAN_AUDIT.json: {e}", "fix": "Ensure valid JSON schema", "requirements": [], "files": []}]

        # 3. Clean Pass Check
        if not defects:
            llm.say("master", f"Plan passed semantic audit with 0 defects on round {current_attempt}!")
            run.state["plan_audit_passed"] = True
            run.state["plan_audit_approved_hash"] = get_plan_hash(run)
            run.save()
            break

        # Only increment completed rounds after audit is processed
        run.state["plan_audit_completed_rounds"] = current_attempt
        run.save()

        llm.say("auditor", f"{len(defects)} semantic defect(s) flagged on round {current_attempt}.")
        if run.state["plan_audit_completed_rounds"] < MAX_AUDIT_ROUNDS:
            llm.say("master", f"Sending defects to Planner for round {current_attempt + 1} revision...")
            diag = diagnose_agent_failure(run, "planner", error=f"{len(defects)} semantic plan defects flagged by auditor")
            run_agent(run, "planner", f"""The semantic auditor found these defects in the plan:
{json.dumps(defects, indent=1, ensure_ascii=False)}

{diag}

Read each cited defect and affected plan entry. Make ONLY the plan changes needed to resolve the reported defects. Preserve valid entries and all existing requirement coverage.
Do not edit PLAN_AUDIT.json or claim that the semantic audit has passed.

Immediately after editing {C.WORK_DIR_NAME}/FILE_PLAN.json:
1. Run the mechanical validator using your run_command tool:
```tool
{{"action": "run_command", "command": "python validate_plan.py"}}
```
2. Fix any mechanical errors and rerun until it exits 0.
3. Finish with DONE: summarizing the changes made.""",
                      max_steps=64, validate=lambda: _valid_plan(run), label=f"revise plan (round {current_attempt})")
        else:
            llm.say("master", f"Reached maximum plan audit rounds ({MAX_AUDIT_ROUNDS}) with {len(defects)} unresolved defect(s).")
            llm.say("master", "Proceeding to implementation: unresolved plan defects are preserved in PLAN_AUDIT.json and will be carried into the final compliance audit and REPORT.md.")
            run.state["plan_audit_approved_hash"] = get_plan_hash(run)
            run.save()

    bp = render_blueprint(run)
    run.file("BLUEPRINT.md").write_text(bp, encoding="utf-8")
    llm.banner("planner", "BLUEPRINT", tools.clip(bp, 9000))
    if not plan_files(run):
        llm.banner("master", "PLAN VALIDATION FAILED", "No files planned in FILE_PLAN.json. Halting program.")
        raise SystemExit("HALTING: No files planned in FILE_PLAN.json.")
    run.mark("plan")


# ---------------------------------------------------------------- implement
def waves(files: list[dict]) -> list[list[dict]]:
    """Group file tasks into parallel waves. Every input task is preserved (never dropped)."""
    if not files:
        return []
    n = len(files)
    path_to_indices: dict[str, list[int]] = {}
    for i, f in enumerate(files):
        path_to_indices.setdefault(f["path"], []).append(i)

    # Dependencies per task index:
    # 1. Explicit path dependencies from f["depends_on"]
    # 2. Sequential dependency between multiple tasks targeting the exact same path
    task_deps: dict[int, set[int]] = {i: set() for i in range(n)}
    for i, f in enumerate(files):
        for d in f.get("depends_on", []):
            if d in path_to_indices:
                for dep_idx in path_to_indices[d]:
                    if dep_idx != i:
                        task_deps[i].add(dep_idx)
        # Sequential ordering on same path: task i depends on earlier task targeting same path
        same_path = path_to_indices[f["path"]]
        pos = same_path.index(i)
        if pos > 0:
            task_deps[i].add(same_path[pos - 1])

    level: dict[int, int] = {}
    def depth(i: int, stack: tuple = ()) -> int:
        if i in level:
            return level[i]
        if i in stack:
            cycle_nodes = list(stack[stack.index(i):]) + [i]
            cycle_paths = [files[idx].get("path", f"task_{idx}") for idx in cycle_nodes]
            raise ValueError(f"Cyclic dependency detected in task graph: {' -> '.join(cycle_paths)}")
        deps = task_deps[i]
        level[i] = 1 + max((depth(d, stack + (i,)) for d in deps), default=-1)
        return level[i]

    for i in range(n):
        depth(i)

    by_level: dict[int, list[dict]] = {}
    for i, lv in level.items():
        by_level.setdefault(lv, []).append(files[i])

    # Ensure no single wave contains duplicate paths; partition into sequential sub-waves
    clean_waves: list[list[dict]] = []
    for lv in sorted(by_level):
        w = by_level[lv]
        remaining = list(w)
        while remaining:
            seen_paths: set[str] = set()
            current_wave: list[dict] = []
            next_remaining: list[dict] = []
            for f in remaining:
                if f["path"] not in seen_paths:
                    seen_paths.add(f["path"])
                    current_wave.append(f)
                else:
                    next_remaining.append(f)
            if current_wave:
                clean_waves.append(current_wave)
            remaining = next_remaining
    return clean_waves


def design_excerpt(run: Run, f: dict, budget: int | None = None) -> str:
    raw_d = read_json(run.file("DESIGN.json"), {}) or {}
    d = raw_d if isinstance(raw_d, dict) else {}
    text = json.dumps(d, indent=1, ensure_ascii=False)
    if budget is None or len(text) <= budget:
        return text
    want = set(docs.find_ids(" ".join(f["requirements"])))
    words = set(re.findall(r"[a-z]{4,}", (f["path"] + " " + str(f.get("purpose", ""))).lower()))
    keep = {k: d.get(k) for k in ("summary", "module", "role_mapping", "permissions", "navigation")}
    for key in ("entities", "state_machines", "rules", "services", "api", "ui_pages", "scheduled_jobs", "decisions"):
        sel = []
        for item in as_list(d.get(key)):
            blob = json.dumps(item, ensure_ascii=False)
            if (ids_in(item) & want) or any(w in blob.lower() for w in words):
                sel.append(item)
        keep[key] = sel
    return json.dumps(keep, indent=1, ensure_ascii=False)


def outline(path: Path, text: str) -> str:
    """Signatures only, for big dependency files."""
    keep = [l for l in text.splitlines() if re.match(
        r"\s*(class |def |async def |export |interface |type |enum |@|from |import |[A-Z_]{3,}\s*=)", l)]
    return "\n".join(keep)


def file_task(run: Run, f: dict, all_files: list[dict]) -> str:
    deps_txt = []
    for dp in f["depends_on"]:
        p = run.repo / dp
        if p.is_file():
            t = p.read_text(encoding="utf-8", errors="replace")
            deps_txt.append(f"--- {dp} ---\n{t}")
    others = "\n".join(f"- {o['path']}: {str(o.get('purpose', ''))}" for o in all_files if o is not f)
    exists = (run.repo / f["path"]).exists()
    how = ("This file EXISTS: read it, then change it with EDIT: blocks (or rewrite it completely with FILE: "
           "if most of it changes)." if exists else "Create it with one FILE: block containing the COMPLETE file.")
    return f"""Implement ONE file of the blueprint.

TARGET FILE: {f['path']}   ({f.get('action', 'create')}; owner: {f['agent']})
PURPOSE: {f.get('purpose', '')}
MUST PROVIDE: {f.get('interface', '')}
REQUIREMENTS IMPLEMENTED HERE: {', '.join(f['requirements']) or '(see purpose)'}
PATTERN TO MIRROR: {f.get('reference') or '(find the closest existing file yourself)'}

Steps: (1) read the pattern file and anything else you need (one reply with several reads is best);
(2) {how}; (3) run a cheap check that it compiles/imports or type-checks, using the repo's tooling;
(4) DONE: summary. Implement the specific behavior of each assigned requirement matching this file's PURPOSE and
MUST PROVIDE interface. Leaf presentation components fulfill their obligation by rendering controls and emitting
callback events; container pages own mutations and routing; services own transactions. Do not expand this file
to implement out-of-scope layers, and do not skip your layer's contribution. Cite requirement IDs in comments
with their layer role.

=== FULL TEXT OF THE REQUIREMENTS ===
{req_text(run, f['requirements']) if f['requirements'] else '(none listed)'}

=== DESIGN ===
{design_excerpt(run, f)}

=== CONVENTIONS GUIDE ===
{run.text('CONVENTIONS.md')}

=== DEPENDENCIES ALREADY WRITTEN ===
{chr(10).join(deps_txt) or '(none)'}

=== OTHER FILES IN THE PLAN (import from these paths; do not write them now) ===
{others}
"""


def implement_one(run: Run, f: dict, all_files: list[dict]) -> None:
    if f["path"] in run.state["files_done"]:
        return
    coder_steps = (
        int(getattr(C, "BACKEND_CODER_MAX_STEPS", 256)) if f["agent"] == "backend_coder"
        else int(getattr(C, "FRONTEND_CODER_MAX_STEPS", 256)) if f["agent"] == "frontend_coder"
        else int(getattr(C, "INTEGRATOR_MAX_STEPS", 256)) if f["agent"] == "integrator"
        else 64
    )
    res = run_agent(run, f["agent"], file_task(run, f, all_files), max_steps=coder_steps, must_write=[f["path"]],
                    label=f["path"])
    ok = (run.repo / f["path"]).exists()
    if not ok and not res.error.startswith("agent"):
        # one more attempt with diagnostic addendum explaining why attempt 1 failed
        diag = diagnose_agent_failure(run, f["agent"], error=res.error or "file not created", missing_files=[f["path"]])
        retry_task = (
            file_task(run, f, all_files) +
            f"\n\n=== [MASTER] PREVIOUS ATTEMPT FAILED ===\n"
            f"Your previous attempt to implement '{f['path']}' failed ({res.error or 'file not created'}).\n\n"
            f"{diag}\n"
        )
        res = run_agent(run, f["agent"], retry_task, max_steps=coder_steps, must_write=[f["path"]],
                        label=f"{f['path']} (retry)")
        ok = (run.repo / f["path"]).exists()
    run.state["files_done"][f["path"]] = {"ok": ok, "summary": tools.clip(res.summary or res.error, 800)}
    run.save()


def plan_slices(run: Run) -> list[dict]:
    """
    Returns vertical feature slices.
    If SLICE_PLAN.json exists, returns its slices.
    Otherwise, clusters planned files into end-to-end vertical feature slices
    (Model -> Service -> API -> UI -> Test) based on requirement overlap and domain keywords.
    """
    slice_file = run.file("SLICE_PLAN.json")
    if slice_file.exists():
        data = read_json(slice_file, {}) or {}
        slices = data.get("slices") if isinstance(data, dict) else (data if isinstance(data, list) else None)
        if isinstance(slices, list) and slices:
            return slices

    files = plan_files(run)
    if not files:
        return []

    def _extract_domain(f: dict) -> str:
        p = f["path"].lower().replace("\\", "/")
        parts = [part for part in p.split("/") if part]
        if "modules" in parts:
            idx = parts.index("modules")
            if idx + 1 < len(parts):
                return parts[idx + 1]
        for part in parts:
            if part not in ("src", "pages", "components", "client", "frontend", "backend", "tests", "api", "views"):
                clean = re.sub(r"\.(py|tsx|ts|jsx|js|json)$", "", part)
                clean = clean.replace("test_", "").replace("_test", "").replace("page", "")
                if len(clean) >= 3:
                    return clean
        return "core"

    feature_clusters: dict[str, list[dict]] = {}
    for f in files:
        reqs = f.get("requirements", [])
        if reqs:
            key = f"feat_{reqs[0]}"
        else:
            domain = _extract_domain(f)
            key = f"domain_{domain}"
        feature_clusters.setdefault(key, []).append(f)

    # Merge clusters that share domain keywords so backend, UI, and test touchpoints form a unified vertical slice
    merged_clusters: dict[str, list[dict]] = {}
    for key, grp_files in feature_clusters.items():
        domain_tag = _extract_domain(grp_files[0]) if grp_files else "core"
        matched_cluster = None
        for m_key in merged_clusters:
            if domain_tag != "core" and domain_tag in m_key:
                matched_cluster = m_key
                break
        if matched_cluster:
            merged_clusters[matched_cluster].extend(grp_files)
        else:
            merged_clusters[f"{domain_tag}_{key}"] = list(grp_files)

    slices = []
    for idx, (grp_key, grp_files) in enumerate(merged_clusters.items(), 1):
        seen_paths = set()
        dedup_files = []
        for f in grp_files:
            if f["path"] not in seen_paths:
                seen_paths.add(f["path"])
                dedup_files.append(f)

        reqs = list(dict.fromkeys(r for f in dedup_files for r in f.get("requirements", [])))
        slice_title = grp_key.replace("_", " ").title()

        # Multi-tier verification checks for this vertical slice
        checks = []
        py_files = [f["path"] for f in dedup_files if f["path"].endswith(".py")]
        if py_files:
            checks.append(f"{sys.executable} -m py_compile " + " ".join(py_files[:10]))

        has_fe = any(f["path"].endswith((".ts", ".tsx", ".jsx", ".js")) and ("frontend" in f["path"] or "client" in f["path"]) for f in dedup_files)
        if has_fe:
            if (run.repo / "client" / "package.json").exists():
                checks.append("npm --prefix client run typecheck")
            elif (run.repo / "frontend" / "package.json").exists():
                checks.append("npm --prefix frontend run typecheck")
            elif (run.repo / "package.json").exists():
                checks.append("npm run typecheck")

        test_files = [f["path"] for f in dedup_files if re.search(r"test_.*\.py$|.*\.test\.(ts|tsx|js)$", f["path"])]
        for tf in test_files[:2]:
            if tf.endswith(".py"):
                checks.append(f"{sys.executable} -m pytest {tf} -q")
            elif tf.endswith((".ts", ".tsx", ".js", ".jsx")):
                tf_norm = tf.replace("\\", "/")
                target_dir = None
                rel_tf = tf_norm
                if tf_norm.startswith("client/") and (run.repo / "client" / "package.json").exists():
                    target_dir = "client"
                    rel_tf = tf_norm[len("client/"):]
                elif tf_norm.startswith("frontend/") and (run.repo / "frontend" / "package.json").exists():
                    target_dir = "frontend"
                    rel_tf = tf_norm[len("frontend/"):]
                elif (run.repo / "package.json").exists():
                    target_dir = ""

                if target_dir is not None:
                    pkg_path = (run.repo / target_dir / "package.json") if target_dir else (run.repo / "package.json")
                    pkg_text = ""
                    try:
                        pkg_text = pkg_path.read_text(encoding="utf-8", errors="ignore")
                    except Exception:
                        pass
                    # Vitest uses 'run' by default in test scripts or rejects Jest's --watchAll; Jest requires --watchAll=false
                    is_vitest = "vitest" in pkg_text
                    prefix_arg = f"--prefix {target_dir} " if target_dir else ""
                    if is_vitest:
                        checks.append(f"npm {prefix_arg}test -- {rel_tf}")
                    else:
                        checks.append(f"npm {prefix_arg}test -- {rel_tf} --watchAll=false")

        # Fallback check if no language-specific test/typecheck rule matched: verify files exist on disk and are non-empty
        if not checks and dedup_files:
            file_checks = " and ".join(f"Path('{f['path']}').is_file()" for f in dedup_files[:8])
            checks.append(f'{sys.executable} -c "from pathlib import Path; import sys; sys.exit(0 if {file_checks} else 1)"')

        slices.append({
            "id": f"slice_{idx}_{grp_key}",
            "name": f"Vertical Slice {idx}: {slice_title}",
            "requirements": reqs,
            "files": dedup_files,
            "checks": checks,
        })
    return slices


def save_slice_checkpoint(run: Run, slice_id: str, files: list[dict]) -> None:
    """Save physical snapshot of changed files for verified checkpointing."""
    try:
        cp_dir = run.work / "checkpoints" / slice_id
        snapshot_dir = cp_dir / "snapshot"
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        copied = []
        for p in run.ws.changed:
            src = run.repo / p
            if src.is_file():
                dest = snapshot_dir / p
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
                copied.append(p)
        write_json(cp_dir / "checkpoint.json", {
            "slice_id": slice_id,
            "timestamp": time.time(),
            "slice_files": [f.get("path") for f in files],
            "snapshotted_paths": copied,
        })
        llm.say("master", f"Saved verified physical snapshot checkpoint for {slice_id} ({len(copied)} files)")
    except Exception as e:
        llm.say("master", f"Warning: could not save checkpoint for {slice_id}: {e}")


VALIDATE_DEBUGGER_TASKS_SCRIPT = (C.HERE / "validate_debugger_tasks.py").resolve()


def ensure_debugger_tasks_validator_script(run: Run | None = None, sl_files: list[dict] | None = None) -> Path:
    """Returns the path to the hardcoded package validate_debugger_tasks.py script."""
    return VALIDATE_DEBUGGER_TASKS_SCRIPT


def _valid_debugger_tasks(run: Run, sl_files: list[dict] | None = None) -> str | None:
    """Validate DEBUGGER_TASKS.json structure, broken links, dependency cycles, wave ordering, and file collisions."""
    tasks_file = run.file("DEBUGGER_TASKS.json")
    if not tasks_file.exists():
        return f"{C.WORK_DIR_NAME}/DEBUGGER_TASKS.json does not exist"
    script_path = ensure_debugger_tasks_validator_script(run, sl_files)
    repo_root = getattr(run, "repo", None) or tasks_file.parent.parent
    work_dir = getattr(run, "work", None) or tasks_file.parent
    cmd = [sys.executable, str(script_path), "--repo", str(repo_root), "--work-dir", str(work_dir)]
    if sl_files:
        paths = [str(f.get("path", "")).strip().lstrip("./").replace("\\", "/") for f in sl_files if isinstance(f, dict) and f.get("path")]
        if paths:
            cmd.extend(["--slice-files", json.dumps(paths)])
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            out = (proc.stdout or proc.stderr or "").strip()
            return out or f"{C.WORK_DIR_NAME}/DEBUGGER_TASKS.json failed mechanical validation"
        return None
    except Exception as e:
        return f"Error validating DEBUGGER_TASKS.json: {e}"


def _get_slice_repair_state(run: Run, sl_id: str) -> dict:
    """Retrieve or initialize the persistent repair state dict for a slice."""
    all_repair = run.state.setdefault("slice_repair_state", {})
    if not isinstance(all_repair.get(sl_id), dict):
        all_repair[sl_id] = {"cycle": 1, "in_progress": False, "completed_exec_tasks": {}}
    return all_repair[sl_id]


def run_slice_documentation(run: Run, sl_idx: int, sl_id: str, sl_name: str,
                            sl_files: list[dict], slice_failures: list[dict],
                            prior_report: list[dict] | None = None,
                            cycle: int = 1) -> str:
    """Phase 1 (Documentation): Read-only deep analysis & structured error documentation."""
    diag_rel = f"{C.WORK_DIR_NAME}/SLICE_DIAGNOSTICS.md"
    diag_path = run.file("SLICE_DIAGNOSTICS.md")
    r_state = _get_slice_repair_state(run, sl_id)

    # Resume check: if SLICE_DIAGNOSTICS.md already exists and is completed for this cycle, reuse it
    if diag_path.exists() and diag_path.stat().st_size > 100 and r_state.get("phase1_done_cycle", 1 if cycle == 1 else 0) == cycle:
        llm.say("debugger", f"Phase 1 Documentation already completed ({diag_rel}); skipping Phase 1 and resuming.")
        r_state["phase1_done_cycle"] = cycle
        if hasattr(run, "save"):
            run.save()
        return diag_path.read_text(encoding="utf-8", errors="replace")

    llm.banner("debugger", f"SLICE {sl_idx} REPAIR — PHASE 1/4: DOCUMENTATION",
               f"Examining and documenting all frontend & backend errors for '{sl_name}' ({sl_id})")

    fail_context = "\n\n".join(
        f"Check: {f['check']}\nExit code: {f['exit']}\nOutput:\n{f.get('full_output') or f['output']}"
        for f in slice_failures
    )
    slice_diag = diagnose_slice_failure(run, sl_id, sl_files, slice_failures)
    prior_ctx = ""
    if prior_report:
        prior_ctx = (
            "\n\nPRIOR EXECUTION CYCLE REPORT (tasks that already ran and any remaining blockers):\n"
            + json.dumps(prior_report, indent=2)
        )

    doc_prompt = f"""You are executing **PHASE 1: DOCUMENTATION** of the 4-Phase Slice Repair Pipeline for slice '{sl_name}' ({sl_id}).

CRITICAL PHASE 1 RULES:
- Your ONLY job in this phase is to examine, deeply analyze, understand, and document all errors in `{diag_rel}`.
- Do NOT modify any repository source or test files in this phase (you are in read-only mode and may only write `{diag_rel}`).
- Inspect the failing files, imports, types, test fixtures, and authoritative specifications as needed to understand every root cause.

SLICE FILES:
{chr(10).join(f"- {f.get('path')} ({f.get('agent')})" for f in sl_files)}

FAILED CHECKS & COMPILER/TEST OUTPUT:
{fail_context}

{slice_diag}{prior_ctx}

REQUIRED STRUCTURE OF `{diag_rel}`:
Write `{diag_rel}` using a `FILE: {diag_rel}` block with these exact sections:
1. `## 1. Big-Picture File Context`:
   - Document what each file that has errors does, its role in the vertical slice, and how it contributes to the overall system architecture (models, services, API views/serializers, frontend types/api/hooks, UI pages/components, test suites).
2. `## 2. Frontend Errors`:
   - Group all frontend errors (TypeScript compilation, Mantine v7 prop/event signatures, broken relative imports, missing shared types, frontend test issues) by root-cause cluster.
   - For each error group, explain: what the errors are, exact `file:line` locations, WHY each error occurred, WHAT caused it, and how the individual errors relate to the group.
3. `## 3. Backend Errors`:
   - Group all backend errors (Django/DRF test failures, missing permissions in test fixtures, `@pytest.fixture(autouse=True)` syntax errors, HTTP status code mismatches vs. specification, model/service/serializer bugs) by root-cause cluster.
   - For each error group, explain: what the errors are, exact `file:line` locations, WHY each error occurred, WHAT caused it, and how the individual errors relate to the group.
4. `## 4. Cross-File & Cascade Relationships`:
   - Identify which error groups are foundational root causes (e.g., shared types, models, test fixtures) whose resolution will automatically clear or unblock downstream errors.

Write `FILE: {diag_rel}` enclosed in 4 backticks (````markdown ... ````) so nested code snippets do not prematurely close the file, and finish with `DONE:`."""

    run_agent(run, "debugger", doc_prompt, read_only=True, gate_overwrite=False,
              must_write=[diag_rel], label=f"phase1_doc_{sl_id}")
    r_state["phase1_done_cycle"] = cycle
    if hasattr(run, "save"):
        run.save()
    if diag_path.exists():
        return diag_path.read_text(encoding="utf-8", errors="replace")
    return fail_context


def run_slice_delegation(run: Run, sl_idx: int, sl_id: str, sl_name: str,
                         sl_files: list[dict], slice_failures: list[dict],
                         diagnostics_md: str, cycle: int = 1) -> list[dict]:
    """Phase 2 (Delegation): Partition error groups into bounded debugger instances & dependency waves."""
    tasks_rel = f"{C.WORK_DIR_NAME}/DEBUGGER_TASKS.json"
    tasks_path = run.file("DEBUGGER_TASKS.json")
    r_state = _get_slice_repair_state(run, sl_id)
    ensure_debugger_tasks_validator_script(run, sl_files)

    # Resume check: if DEBUGGER_TASKS.json already exists and passes mechanical validation for this cycle, reuse it
    if tasks_path.exists() and _valid_debugger_tasks(run, sl_files) is None and r_state.get("phase2_done_cycle", 1 if cycle == 1 else 0) == cycle:
        data = read_json(tasks_path, {}) or {}
        existing_tasks = data.get("tasks") if isinstance(data, dict) else (data if isinstance(data, list) else [])
        if isinstance(existing_tasks, list) and existing_tasks:
            llm.say("debugger", f"Phase 2 Delegation already completed ({tasks_rel}); skipping Phase 2 and resuming with {len(existing_tasks)} task(s).")
            r_state["phase2_done_cycle"] = cycle
            if hasattr(run, "save"):
                run.save()
            return existing_tasks

    llm.banner("debugger", f"SLICE {sl_idx} REPAIR — PHASE 2/4: DELEGATION",
               f"Grouping errors into bounded debugger instances and scheduling waves for '{sl_name}' ({sl_id})")
    if tasks_path.exists():
        try:
            tasks_path.unlink()
        except OSError:
            pass

    del_prompt = f"""You are executing **PHASE 2: DELEGATION** of the 4-Phase Slice Repair Pipeline for slice '{sl_name}' ({sl_id}).

Your job is to read the Phase 1 Diagnostics Report below and delegate groups of errors (tasks) to separate, isolated instances of the debugger agent by writing `{tasks_rel}`.

PHASE 1 DIAGNOSTICS REPORT (`SLICE_DIAGNOSTICS.md`):
{diagnostics_md}

AVAILABLE SLICE VERIFICATION CHECKS:
{chr(10).join(f"- {f['check']}" for f in slice_failures)}

DELEGATION & WAVE SCHEDULING RULES:
1. Determine how many debugger agent instances are needed so each instance has a clean, bounded scope (typically 1 to 3 closely related files sharing a root cause; never assign unrelated frontend and backend files to the same instance).
2. Schedule **Dependency Waves** (`"wave": 1`, `"wave": 2`, etc.):
   - **Wave 1** runs first (e.g., shared types, backend models/services, or shared test fixtures/permissions).
   - **Wave 2** runs only AFTER Wave 1 instances have completed their tasks (e.g., UI pages/components or test assertions that depend on Wave 1 fixes).
   - Every task ID in `"depends_on"` MUST exist in `DEBUGGER_TASKS.json`, have no dependency cycles, and be scheduled in a strictly earlier wave (`wave > dep_wave`).
   - Tasks in the same wave MUST have **disjoint `target_files`** so they can execute safely without file-write collisions.
3. For each task, specify a fast `narrow_verify_cmd` that verifies ONLY that task's target file(s) (for example, running `pytest path/to/test_file.py` for a backend test task, or `npx tsc --noEmit` for a frontend TypeScript task).

================================================================================
IN-FLIGHT MECHANICAL VALIDATION BEFORE DONE:
================================================================================
Immediately after creating or editing `{tasks_rel}`:
1. Run the hardcoded mechanical validator using your `run_command` tool:
```tool
{{"action": "run_command", "command": "python validate_debugger_tasks.py"}}
```
2. If the validator reports ANY syntax errors, broken dependency links, dependency cycles, wave ordering violations, unknown target file paths, or same-wave file collisions:
   Fix them in `{tasks_rel}` immediately. Do NOT declare `DONE:` with failing checks.
3. Once the validator exits 0 with NO errors, finish with `DONE:`.

Write `{tasks_rel}` using a `FILE: {tasks_rel}` block in this exact JSON format:
FILE: {tasks_rel}
```json
{{
  "tasks": [
    {{
      "task_id": "task_1_short_name",
      "wave": 1,
      "depends_on": [],
      "domain": "frontend|backend",
      "title": "Concise description of error group",
      "target_files": ["exact/relative/path/to/file"],
      "error_summary": "Specific errors, line numbers, and root cause from SLICE_DIAGNOSTICS.md",
      "complexity": "simple|complex",
      "narrow_verify_cmd": "exact command to verify this task"
    }}
  ]
}}
```
Finish with `DONE:` after writing `{tasks_rel}`."""

    run_agent(run, "debugger", del_prompt, read_only=True, gate_overwrite=False,
              max_steps=30, strict_max_steps=True,
              must_write=[tasks_rel], validate=lambda: _valid_debugger_tasks(run, sl_files),
              label=f"phase2_delegate_{sl_id}")

    # Post-delegation mechanical graph check: run validate_debugger_tasks.py and report back to Phase 2 Delegation if any issue remains
    MAX_DELEGATION_FIX_ROUNDS = 3
    for fix_round in range(1, MAX_DELEGATION_FIX_ROUNDS + 1):
        if not tasks_path.exists():
            break
        val_err = _valid_debugger_tasks(run, sl_files)
        if val_err is None:
            break
        llm.say("debugger", f"Post-delegation validation failed (round {fix_round}/{MAX_DELEGATION_FIX_ROUNDS}); reporting back to Phase 2 Delegation:\n{val_err}")
        remediate_prompt = f"""Mechanical validation (`python validate_debugger_tasks.py`) found graph/wave defects in `{tasks_rel}` after Phase 2 Delegation:

{val_err}

CURRENT `{tasks_rel}`:
{tasks_path.read_text(encoding='utf-8', errors='replace')}

Repair `{tasks_rel}` immediately so that:
1. Every `depends_on` entry references an existing `task_id` in `{tasks_rel}` (no broken links or self-dependencies).
2. There are zero dependency cycles (`A -> B -> A`).
3. Every dependent task is scheduled in a strictly higher wave number than all of its `depends_on` tasks (`wave > dep_wave`).
4. Every target file in `target_files` is a valid existing repository path, and NO two tasks in the same wave share any file in `target_files` (merge tasks touching the same file or move one to a later wave).

Rewrite `FILE: {tasks_rel}`, run `python validate_debugger_tasks.py` until it exits 0, and finish with `DONE:`."""
        run_agent(run, "debugger", remediate_prompt, read_only=True, gate_overwrite=False,
                  max_steps=20, strict_max_steps=True,
                  must_write=[tasks_rel], validate=lambda: _valid_debugger_tasks(run, sl_files),
                  label=f"phase2_delegate_remediate_{sl_id}_{fix_round}")

    data = read_json(tasks_path, {}) or {}
    tasks = data.get("tasks") if isinstance(data, dict) else (data if isinstance(data, list) else [])
    if not isinstance(tasks, list) or not tasks:
        # Fallback task synthesis if DEBUGGER_TASKS.json was not written (e.g. mocked run_agent in unit tests)
        fallback_files = [f.get("path") for f in sl_files if f.get("path")] or ["(slice)"]
        default_cmd = slice_failures[0]["check"] if slice_failures else ""
        tasks = [{
            "task_id": f"task_1_{sl_id}",
            "wave": 1,
            "depends_on": [],
            "domain": "backend",
            "title": f"Repair failing checks in {sl_name}",
            "target_files": fallback_files,
            "error_summary": "\n".join(f.get("output", "") for f in slice_failures),
            "complexity": "simple",
            "narrow_verify_cmd": default_cmd,
        }]
    r_state["phase2_done_cycle"] = cycle
    if hasattr(run, "save"):
        run.save()
    llm.say("master", f"Phase 2 Delegation scheduled {len(tasks)} debugger task instance(s) across "
                      f"{len({int(t.get('wave', 1)) for t in tasks if isinstance(t, dict)})} wave(s).")
    return tasks


def run_slice_planning(run: Run, sl_idx: int, sl_id: str, sl_name: str,
                       tasks: list[dict], diagnostics_md: str, cycle: int = 1) -> dict[str, str]:
    """Phase 3 (Tactical Planning): Each debugger instance contemplates its assigned task and writes a plan."""
    llm.banner("debugger", f"SLICE {sl_idx} REPAIR — PHASE 3/4: TACTICAL PLANNING",
               f"Generating isolated tactical repair plans for {len(tasks)} task(s) in '{sl_name}' ({sl_id})")
    plans_dir = run.work / "plans"
    plans_dir.mkdir(parents=True, exist_ok=True)
    plans_by_id: dict[str, str] = {}
    r_state = _get_slice_repair_state(run, sl_id)

    def plan_one_task(task_obj: dict) -> tuple[str, str]:
        t_id = str(task_obj.get("task_id") or "task_1")
        plan_rel = f"{C.WORK_DIR_NAME}/plans/PLAN_{t_id}.md"
        plan_path = run.repo / plan_rel
        t_files = as_list(task_obj.get("target_files"))
        t_title = str(task_obj.get("title") or t_id)
        t_summary = str(task_obj.get("error_summary") or "")
        t_cmd = str(task_obj.get("narrow_verify_cmd") or "")

        # Resume check: reuse existing non-empty plan file if already written in this cycle
        if plan_path.exists() and plan_path.stat().st_size > 20 and r_state.get("plans_cycle", cycle) == cycle:
            llm.say("debugger", f"Phase 3 Tactical Plan for {t_id} already exists ({plan_rel}); reusing.")
            return t_id, plan_path.read_text(encoding="utf-8", errors="replace")

        plan_prompt = f"""You are a dedicated **PHASE 3: TACTICAL PLANNER** debugger instance assigned exclusively to Task `{t_id}` ({t_title}) in slice '{sl_name}' ({sl_id}).

YOUR ASSIGNED TASK:
- Task ID: `{t_id}`
- Wave: {task_obj.get('wave', 1)}
- Target File(s): {', '.join(map(str, t_files))}
- Narrow Verification Command: `{t_cmd}`
- Assigned Error Group Summary:
{t_summary}

EXCERPT FROM PHASE 1 DIAGNOSTICS (`SLICE_DIAGNOSTICS.md`):
{diagnostics_md}

CALIBRATED PLANNING INSTRUCTIONS:
1. Read the target file(s) ({', '.join(map(str, t_files))}) around the failing lines so your plan cites exact code snippets.
2. Do NOT edit repository source/test files in this phase (you are in read-only mode; only write `{plan_rel}`).
3. **Calibrate your planning depth to the difficulty of each error**:
   - **FOR SIMPLE, DETERMINISTIC FIXES** (e.g., broken relative import path, simple TypeScript `Number()`/`String()` type cast, `@pytest.fixture(autouse=True)` syntax fix, adding a missing permission string to a test fixture):
     State the exact fix directly as-is under **Hypothesis 1 (Primary Fix)**. There is NO need for deep elaboration or inventing artificial alternative hypotheses when you are confident in a straightforward diagnosis.
   - **FOR COMPLEX OR AMBIGUOUS ERRORS** (where you are not 100% confident in a single fix, or where a change carries risk of cascading errors):
     Contemplate multiple solutions/hypotheses (**Hypothesis 1 (Primary Fix)** and **Hypothesis 2 (Fallback Fix)**), rank them in order of confidence, and provide:
     * **Justification for testing each hypothesis**: Why it addresses the root cause and adheres to the specification/conventions.
     * **Error-proliferation & negative consequence analysis**: What negative consequences or regression cascades it could cause, and the **exact mechanism** by which it might cause them.
4. Include exact `SEARCH` and `REPLACE` snippets in `{plan_rel}` so the Phase 4 Executor instance can apply them immediately in a clean context window.
5. WHILE NOT YOUR MAIN PURPOSE, IF YOU HAPPEN TO FIND (WHILE DOING YOUR JOB) ANY PROBLEM/ERROR/ISSUE/CONTRADICTION BEYOND YOUR SCOPE, APPEND IT IN TRUTHS.TXT UPON ANALYZING THE REASON AND CAUSE FOR IT AS WELL AS JUSTIFICATION FOR HOW IT'S A PROBLEM, YOU DO NOT HAVE TO WRITE A SOLUTION FOR IT. DO NOT DELIBERATELY GO OUTSIDE YOUR JOB AND SEARCH FOR EXTRA PROBLEMS.
6. READ TRUTHS.TXT TO CHECK IF ANY AGENT INSTANCE PRIOR TO YOU HAD DOCUMENTED YOUR PROBLEM AS IT MIGHT BE USEFUL FOR YOU.

Write `FILE: {plan_rel}` enclosed in 4 backticks (````markdown ... ````) so nested code snippets do not prematurely close the file, and finish with `DONE:`."""

        run_agent(run, "debugger", plan_prompt, read_only=True, gate_overwrite=False,
                  max_steps=256, strict_max_steps=True,
                  must_write=[plan_rel], label=f"phase3_plan_{t_id}")
        if plan_path.exists():
            return t_id, plan_path.read_text(encoding="utf-8", errors="replace")
        return t_id, f"# Tactical Plan for {t_id}\nTarget files: {', '.join(map(str, t_files))}\nErrors:\n{t_summary}\n"

    results = parallel(plan_one_task, [t for t in tasks if isinstance(t, dict)])
    for t_id, p_text in results:
        plans_by_id[t_id] = p_text
    r_state["phase3_done_cycle"] = cycle
    r_state["plans_cycle"] = cycle
    if hasattr(run, "save"):
        run.save()
    return plans_by_id


def run_slice_execution(run: Run, sl_idx: int, sl_id: str, sl_name: str,
                        tasks: list[dict], plans_by_id: dict[str, str],
                        cycle: int = 1) -> list[dict]:
    """Phase 4 (Execution): Fresh-context debugger executors run wave-by-wave using the Ranked-Fallback Hybrid."""
    llm.banner("debugger", f"SLICE {sl_idx} REPAIR — PHASE 4/4: EXECUTION (RANKED-FALLBACK HYBRID)",
               f"Executing {len(tasks)} tactical repair plan(s) wave-by-wave with fresh context windows")
    r_state = _get_slice_repair_state(run, sl_id)
    if r_state.get("exec_cycle") != cycle:
        r_state["exec_cycle"] = cycle
        r_state["completed_exec_tasks"] = {}
    completed_exec: dict[str, dict] = r_state.setdefault("completed_exec_tasks", {})

    by_wave: dict[int, list[dict]] = {}
    for t in tasks:
        if isinstance(t, dict):
            w_num = int(t.get("wave") or 1)
            by_wave.setdefault(w_num, []).append(t)

    execution_report: list[dict] = []
    for w_num in sorted(by_wave.keys()):
        wave_tasks = by_wave[w_num]
        llm.banner("debugger", f"PHASE 4 EXECUTION — WAVE {w_num}",
                   "\n".join(f"- {t.get('task_id')}: {t.get('title')} ({', '.join(as_list(t.get('target_files')))})"
                             for t in wave_tasks))

        def execute_one_task(task_obj: dict) -> dict:
            t_id = str(task_obj.get("task_id") or "task_1")
            if t_id in completed_exec and isinstance(completed_exec[t_id], dict):
                llm.say("debugger", f"Phase 4 Execution for {t_id} already completed in cycle {cycle}; skipping.")
                return completed_exec[t_id]

            t_files = as_list(task_obj.get("target_files"))
            t_title = str(task_obj.get("title") or t_id)
            t_cmd = str(task_obj.get("narrow_verify_cmd") or "")
            plan_text = plans_by_id.get(t_id, "")

            exec_prompt = f"""You are a fresh-context **PHASE 4: EXECUTOR** debugger instance assigned exclusively to Task `{t_id}` ({t_title}) in slice '{sl_name}' ({sl_id}).

YOUR BOUNDED SCOPE:
- Task ID: `{t_id}` (Wave {w_num})
- Target File(s): {', '.join(map(str, t_files))}
- Narrow Verification Command: `{t_cmd}`
TREAT THIS BOUNDED SCOPE AS A GUIDELINE, NOT A STRICT INSTRUCTION, IT MAY BE THAT THE PLAN DIDN'T TAKE INTO ACCOUNT CERTAIN TRUTHS WHICH YOU MIGHT DISCOVER, IN SUCH CASES, APPEND TO TRUTHS.TXT (AS A NEW POINT) WHAT YOU DISCOVERED, ALONG WITH YOUR CONTEXT AND YOUR TASK ID, EVEN IF THE TRUTH DIDN'T CAUSE YOU TO MODIFY ANY FILE BEYOND YOUR SCOPE. IF IT DID CAUSE YOU TO MODIFY ANY FILE BEYOND YOUR SCOPE FOR FIXING THE ERRORS, THEN JUSTIFY (IN TRUTHS.TXT) WHY YOU DID THAT AND HOW THE PLAN YOU WERE GIVEN DID NOT TAKE THAT INTO ACCOUNT. ADDITIONALLY, IT MAY ALSO BE TRUE THAT A TEST CASE IS WRONG, IN WHICH CASE YOU MAY MODIFY THE TEST CASE, ESPECIALLY IF IT'S A SMALL FORMATTING ERROR RATHER THAN LOGICAL ONE, HOWEVER, TO MODIFY A TEST CASE, YOU MUST NOT ONLY APPEND TO TRUTHS.TXT OF WHAT YOU DID WITH STRONG JUSTIFICATION ON WHY YOU DID IT, BUT ALSO, TO DETERMINE THAT THE TEST CASE REALLY IS WRONG, YOU MUST READ THE REQUIREMENTS FILE AND CONFIRM WITH HIGH CONFIDENCE. IF IN CASE YOU'RE LOST THEN YOU MAY READ TRUTHS.TXT, AS IT MAY CONTAIN DISCOVERED TRUTHS FROM PREVIOUS CYCLE WHERE THE AGENT INSTANCE WAS TASKED EXACTLY WHAT YOU ARE WITH THIS SAME PROMPT.
DO NOT GET STUCK IN ANALYSIS PARALYSIS, ONCE YOU'RE CERTAIN AND CONFIDENT ABOUT THE EDITS TO MAKE, MAKE THEM IMMEDIATELY, USE THE EDIT TOOL FORMAT EXACTLY AS SPECIFIED, BECAUSE IF YOU KEEP THINKING FOREVER, THE EDITS TO MAKE WHICH ARE IN YOUR THOUGHTS WOULD EVENTUALLY GET TRUNCATED AS NUMBER OF STEPS OR TURNS INCREASES.

TACTICAL PLAN (`PLAN_{t_id}.md`):
{plan_text}

STRICT RANKED-FALLBACK HYBRID EXECUTION PROTOCOL:
1. **Apply Hypothesis 1 (Primary Fix)**:
   - Apply the planned fix to `{', '.join(map(str, t_files))}` immediately using surgical `EDIT:` blocks.
   - Run the narrow verification command via `run_command`: `{t_cmd}`
2. **If Narrow Verification Passes**:
   - Conclude immediately with `DONE: FIXED (Hypothesis 1) - <concise summary>`.
3. **If Hypothesis 1 Fails (Bounded Single Fallback)**:
   - Check if `PLAN_{t_id}.md` defines a **Hypothesis 2 (Fallback Fix)** (or if the compiler/test output points to an obvious syntax/import typo in your edit).
   - You have **AT MOST ONE fallback attempt**: revert Hypothesis 1, apply Hypothesis 2 with `EDIT:`, and re-run `{t_cmd}`.
   - If Hypothesis 2 passes, conclude immediately with `DONE: FIXED (Hypothesis 2) - <concise summary>`.
4. **Fast Failure & Clean Escalation**:
   - If Hypothesis 2 also fails (or no fallback exists) and you don't have a strong justified hypothesis written in TRUTHS.TXT either, revert the broken edit so the file is left clean and conclude immediately with:
     `DONE: FAILED - PENDING_REPLAN (<exact error output>)`
   - Do NOT invent a weak or not confident 3rd hypothesis, do NOT modify files outside your task scope unless confident, and do NOT loop on `read_file`."""

            res = run_agent(run, "debugger", exec_prompt, max_steps=256,
                            strict_max_steps=True, halt_on_step_limit=False,
                            gate_overwrite=True, label=f"phase4_exec_{t_id}")
            summary_str = str(res.summary or res.error or "")
            failed_flag = ("PENDING_REPLAN" in summary_str.upper()) or (not res.finished)
            task_result = {
                "task_id": t_id,
                "wave": w_num,
                "target_files": t_files,
                "status": "failed_pending_replan" if failed_flag else "completed",
                "wrote": res.wrote,
                "summary": tools.clip(summary_str, 600),
            }
            completed_exec[t_id] = task_result
            if hasattr(run, "save"):
                run.save()
            return task_result

        wave_results = parallel(execute_one_task, wave_tasks)
        execution_report.extend(wave_results)

    write_json(run.file("REPAIR_REPORT.json"), {"slice_id": sl_id, "cycle": cycle, "tasks": execution_report})
    return execution_report


def run_four_phase_slice_repair(run: Run, sl_idx: int, sl_id: str, sl_name: str,
                                sl_files: list[dict], checks: list[str],
                                slice_failures: list[dict]) -> bool:
    """Orchestrate the 4-Phase Slice Repair Pipeline: Documentation -> Delegation -> Planning -> Execution."""
    max_macro_cycles = 6
    r_state = _get_slice_repair_state(run, sl_id)
    r_state["in_progress"] = True
    start_cycle = max(1, int(r_state.get("cycle", 1)))
    prior_report: list[dict] | None = r_state.get("prior_report")

    for cycle in range(start_cycle, max_macro_cycles + 1):
        r_state["cycle"] = cycle
        if hasattr(run, "save"):
            run.save()
        llm.banner("master",
                   f"SLICE {sl_idx} 4-PHASE DEBUGGER PIPELINE (CYCLE {cycle}/{max_macro_cycles})",
                   f"Slice '{sl_name}' ({sl_id}) failed {len(slice_failures)} check(s). "
                   f"Running: 1. Documentation -> 2. Delegation -> 3. Planning -> 4. Execution")

        # Phase 1: Documentation
        diagnostics_md = run_slice_documentation(
            run, sl_idx, sl_id, sl_name, sl_files, slice_failures, prior_report=prior_report, cycle=cycle
        )

        # Phase 2: Delegation
        tasks = run_slice_delegation(
            run, sl_idx, sl_id, sl_name, sl_files, slice_failures, diagnostics_md, cycle=cycle
        )

        # Phase 3: Tactical Planning
        plans_by_id = run_slice_planning(
            run, sl_idx, sl_id, sl_name, tasks, diagnostics_md, cycle=cycle
        )

        # Phase 4: Execution (Ranked-Fallback Hybrid)
        prior_report = run_slice_execution(
            run, sl_idx, sl_id, sl_name, tasks, plans_by_id, cycle=cycle
        )
        r_state["prior_report"] = prior_report

        # Authoritative Verifier Gate across all slice checks
        recheck_passed = True
        new_slice_failures = []
        for c in checks:
            code, out, secs = run.ws.run(c, agent="verifier")
            if code == 0:
                llm.say("verifier", f"Slice {sl_idx} check '{c}' (after 4-Phase Cycle {cycle}): PASS ({secs:.1f}s)")
            else:
                recheck_passed = False
                llm.say("verifier", f"Slice {sl_idx} check '{c}' (after 4-Phase Cycle {cycle}): STILL FAILING (exit {code})\n{tools.clip(out, 600)}")
                failure_record = {
                    "slice_id": sl_id,
                    "check": c,
                    "exit": code,
                    "output": out[-1000:],
                    "full_output": out,
                }
                new_slice_failures.append(failure_record)
                run.state.setdefault("slice_failures", []).append({
                    "slice_id": sl_id,
                    "check": c,
                    "exit": code,
                    "output": out[-1000:],
                })

        if recheck_passed:
            r_state["in_progress"] = False
            r_state["completed"] = True
            if hasattr(run, "save"):
                run.save()
            llm.say("master", f"Slice {sl_idx} ({sl_id}) recovered and passed all checks on 4-Phase Cycle {cycle}.")
            return True

        slice_failures = new_slice_failures
        r_state["slice_failures"] = slice_failures
        if cycle < max_macro_cycles:
            # Prepare clean slate for next macro cycle's artifacts while preserving prior_report
            for f_clean in (run.file("SLICE_DIAGNOSTICS.md"), run.file("DEBUGGER_TASKS.json")):
                if f_clean.exists():
                    try:
                        f_clean.unlink()
                    except OSError:
                        pass
            plans_dir = run.work / "plans"
            if plans_dir.exists():
                for pf in plans_dir.glob("PLAN_*.md"):
                    try:
                        pf.unlink()
                    except OSError:
                        pass
            r_state["cycle"] = cycle + 1
            r_state["completed_exec_tasks"] = {}
            if hasattr(run, "save"):
                run.save()

    r_state["in_progress"] = False
    if hasattr(run, "save"):
        run.save()
    return False


def phase_implement(run: Run) -> None:
    if run.done("implement"):
        return
    approved_hash = run.state.get("plan_audit_approved_hash")
    if approved_hash and run.file("FILE_PLAN.json").exists():
        current_plan_hash = get_plan_hash(run)
        if current_plan_hash != approved_hash:
            raise ValueError(
                f"FILE_PLAN.json was modified after plan audit approval! "
                f"Approved SHA-256: {approved_hash}, current SHA-256: {current_plan_hash}"
            )
    slices = plan_slices(run)
    all_files = plan_files(run)
    if slices:
        llm.banner("master", "VERTICAL SLICE IMPLEMENTATION", f"Executing {len(slices)} vertical feature slices end-to-end")
        for i, sl in enumerate(slices, 1):
            sl_id = sl.get("id") or f"slice_{i}"
            sl_name = sl.get("name") or f"Slice {i}"
            sl_files = sl.get("files", [])
            req_str = ", ".join(sl.get("requirements", []))
            llm.banner("master", f"SLICE {i}/{len(slices)}: {sl_name}",
                       f"Requirements: {req_str}\n" + "\n".join(f"- {f.get('path')} ({f.get('agent')})" for f in sl_files))

            # 1. Execute all coder agents (backend, frontend, integrator, tester) in dependency waves within this slice
            work = [f for f in sl_files if f.get("agent") in CODER_AGENTS]
            for w_idx, wave in enumerate(waves(work), 1):
                todo = [f for f in wave if f["path"] not in run.state["files_done"]]
                if todo:
                    parallel(lambda f: implement_one(run, f, all_files), todo)

            # 2. Slice-level micro-verification
            checks = sl.get("checks", [])
            if not checks:
                llm.say("master", f"HALTING IMPLEMENTATION: Slice {i} ({sl_id}) has no verification checks defined. Failing closed to prevent unverified progression.")
                run.state["implementation_halted"] = True
                run.state["failed_slice_id"] = sl_id
                run.state.setdefault("slice_failures", []).append({
                    "slice_id": sl_id,
                    "check": "(none)",
                    "exit": 1,
                    "output": f"Slice '{sl_name}' ({sl_id}) contains {len(sl_files)} file(s) but has zero verification checks defined. Failing closed.",
                })
                if hasattr(run, "save"):
                    run.save()
                return

            r_state = _get_slice_repair_state(run, sl_id)
            diag_file = run.file("SLICE_DIAGNOSTICS.md")
            cached_failures = r_state.get("slice_failures") or [
                f for f in run.state.get("slice_failures", []) if isinstance(f, dict) and f.get("slice_id") == sl_id
            ]
            has_in_progress_repair = (
                bool(r_state.get("in_progress"))
                or (diag_file.exists() and diag_file.stat().st_size > 100 and not (run.work / "checkpoints" / sl_id / "checkpoint.json").exists())
            )

            if has_in_progress_repair and cached_failures:
                llm.say("verifier", f"Resuming in-progress 4-Phase Debugger Pipeline for Slice {i} ({sl_id}) without re-running initial checks.")
                slice_passed = False
                slice_failures = cached_failures
            else:
                slice_passed = True
                slice_failures = []
                for c in checks:
                    code, out, secs = run.ws.run(c, agent="verifier")
                    if code == 0:
                        llm.say("verifier", f"Slice {i} check '{c}': PASS ({secs:.1f}s)")
                    else:
                        slice_passed = False
                        llm.say("verifier", f"Slice {i} check '{c}': FAIL (exit {code})\n{tools.clip(out, 600)}")
                        failure_record = {
                            "slice_id": sl_id,
                            "check": c,
                            "exit": code,
                            "output": out[-1000:],
                            "full_output": out,
                        }
                        slice_failures.append(failure_record)
                        run.state.setdefault("slice_failures", []).append({
                            "slice_id": sl_id,
                            "check": c,
                            "exit": code,
                            "output": out[-1000:],
                        })
                if not slice_passed:
                    r_state["slice_failures"] = slice_failures
                    if hasattr(run, "save"):
                        run.save()

            # 3. Four-Phase Debugger Repair Pipeline (Documentation -> Delegation -> Planning -> Execution)
            if not slice_passed:
                slice_passed = run_four_phase_slice_repair(
                    run, i, sl_id, sl_name, sl_files, checks, slice_failures
                )

            # 4. Physical snapshot checkpoint ONLY if slice verification passed; otherwise halt
            if slice_passed:
                save_slice_checkpoint(run, sl_id, sl_files)
            else:
                llm.say("master", f"HALTING IMPLEMENTATION: Slice {i} ({sl_id}) failed micro-checks after repair attempt.")
                run.state["implementation_halted"] = True
                run.state["failed_slice_id"] = sl_id
                if hasattr(run, "save"):
                    run.save()
                return
    else:
        work = [f for f in all_files if f.get("agent") in CODER_AGENTS]
        for i, wave in enumerate(waves(work), 1):
            todo = [f for f in wave if f["path"] not in run.state["files_done"]]
            llm.banner("master", f"IMPLEMENTATION WAVE {i}", "\n".join(f"- {f['path']} ({f['agent']})" for f in wave))
            parallel(lambda f: implement_one(run, f, all_files), todo)
            py_files = [f["path"] for f in wave if f["path"].endswith(".py") and (run.repo / f["path"]).exists()]
            if py_files:
                code, out, _ = run.ws.run(f"{sys.executable} -m py_compile " + " ".join(py_files[:10]), agent="verifier")
                if code == 0:
                    save_slice_checkpoint(run, f"wave_{i}", wave)
                else:
                    llm.say("verifier", f"Wave {i} verification failed (exit {code}); skipping checkpoint.")
            else:
                save_slice_checkpoint(run, f"wave_{i}", wave)

    missing = [f["path"] for f in all_files if f.get("agent") in CODER_AGENTS and not (run.repo / f["path"]).exists()]
    if missing:
        llm.say("master", f"files still missing after implementation: {missing}")
    run.state["missing_files"] = missing
    run.mark("implement")


# ---------------------------------------------------------------- integrate
def phase_integrate(run: Run) -> None:
    if run.state.get("implementation_halted"):
        llm.say("master", "Skipping integration: implementation was halted due to verification failure.")
        return
    if run.done("integrate"):
        return
    files = plan_files(run)
    mine = [f for f in files if f["agent"] == "integrator"]
    raw_d = read_json(run.file("DESIGN.json"), {}) or {}
    d = raw_d if isinstance(raw_d, dict) else {}
    created = sorted(run.ws.changed)
    task = f"""Integrate the new feature into the system so it is reachable end to end, then generate and
verify the database changes.

INTEGRATION ITEMS FROM THE PLAN:
{json.dumps(mine, indent=1, ensure_ascii=False)}

INTEGRATION TOUCHPOINTS FROM THE DESIGN:
{json.dumps(d.get('integration', []), indent=1, ensure_ascii=False)}
MODULE: {json.dumps(d.get('module', {}), ensure_ascii=False)}
NAVIGATION: {json.dumps(d.get('navigation', []), ensure_ascii=False)}
PERMISSIONS: {json.dumps(d.get('permissions', []), ensure_ascii=False)}

FILES WRITTEN SO FAR:
{chr(10).join('- ' + p for p in created)}

CONVENTIONS GUIDE (integration touchpoints and checks):
{run.text('CONVENTIONS.md')}

Do, in order: (1) wire every touchpoint exactly like the existing modules (read each file before editing);
(2) generate database migrations with the framework's own command and read its output; (3) regenerate
derived artifacts the repository keeps in sync (schemas, manifests) with the repository's commands;
(4) run the framework's system/consistency checks and fix what fails. Then DONE: with what you wired."""
    run_agent(run, "integrator", task, max_steps=int(getattr(C, "INTEGRATOR_MAX_STEPS", 256)), label="system integration")
    run.mark("integrate")


# ---------------------------------------------------------------- tests
def phase_tests(run: Run) -> None:
    if run.state.get("implementation_halted"):
        llm.say("master", "Skipping tests: implementation was halted due to verification failure.")
        return
    if run.done("tests"):
        return
    files = plan_files(run)
    tests = [f for f in files if f["agent"] == "tester"]
    code_files = [p for p in run.ws.changed if not re.search(r"(^|/)tests?/|test_|\.test\.|\.spec\.", p)]
    if not tests:
        tests = [{"path": "", "purpose": "the complete test suite for the new code", "requirements": required_ids(run),
                  "depends_on": code_files, "interface": "", "agent": "tester"}]
    defects: list[str] = list(run.state.get("test_defects", []))

    def write_test(t: dict):
        key = "test:" + (t["path"] or "suite")
        if key in run.state["files_done"]:
            return
        targets = [d for d in t["depends_on"] if (run.repo / d).exists()] or code_files[:12]
        task = f"""Write and run tests{(' in ' + t['path']) if t['path'] else ' for the new code'}.

PURPOSE: {t.get('purpose', '')}
REQUIREMENTS TO PROVE: {', '.join(t['requirements'][:60])}
CODE UNDER TEST (read these files first): {', '.join(targets)}

Follow the repository's testing conventions (fixtures, factories, how identity/external services are faked):
{run.text('CONVENTIONS.md')}

=== FULL TEXT OF THE REQUIREMENTS ===
{req_text(run, t['requirements'][:60], 12000)}

Cover: every rule/formula with boundary values, every valid and invalid state transition, permission checks
per role, validation errors, and complete multi-step workflows. Run the tests with the repository's test
runner. Tests must assert what the REQUIREMENTS say: if a test fails because the code is wrong, keep the
test and add a line to your DONE summary starting with "CODE DEFECT:" naming the file and the problem.
Fix only genuine mistakes in the tests themselves."""
        res = run_agent(run, "tester", task, max_steps=int(getattr(C, "TESTER_MAX_STEPS", 256)), must_write=[t["path"]] if t["path"] else None,
                        label=t["path"] or "test suite")
        for line in (res.summary or "").splitlines():
            if "CODE DEFECT" in line.upper():
                defects.append(line.strip())
        run.state["files_done"][key] = {"ok": res.finished, "summary": tools.clip(res.summary or res.error, 600)}
        run.save()

    parallel(write_test, tests)
    run.state["test_defects"] = defects
    # the verifier adds checks for the new code (its tests, type-check/build if the frontend changed)
    run_agent(run, "verifier", f"""New code and tests were added to the repository:
{chr(10).join('- ' + p for p in sorted(run.ws.changed))}

Update {C.WORK_DIR_NAME}/checks.json: keep every existing entry and add checks that specifically run the NEW
tests (backend and frontend) and any check that now applies (e.g. frontend type-check/build if frontend files
changed). Confirm each new command starts correctly with run_command. Same format:
{CHECKS_FORMAT.format(work=C.WORK_DIR_NAME)}
then DONE:.""", read_only=True, max_steps=int(getattr(C, "VERIFIER_MAX_STEPS", 256)), validate=lambda: _valid_checks(run), label="update checks")
    c_raw = read_json(run.file("checks.json"), {}) or {}
    run.state["checks"] = c_raw if isinstance(c_raw, list) else (c_raw.get("checks", run.state.get("checks", [])) if isinstance(c_raw, dict) else run.state.get("checks", []))
    run.mark("tests")


# ---------------------------------------------------------------- audit
def owner_of(run: Run, path: str) -> str:
    for f in plan_files(run):
        if f["path"] == path and f["agent"] != "tester":
            return f["agent"]
    raw_d = read_json(run.file("DESIGN.json"), {}) or {}
    d = raw_d if isinstance(raw_d, dict) else {}
    fr = str((d.get("module") or {}).get("frontend_root") or "")
    if (fr and path.startswith(fr)) or path.endswith((".tsx", ".ts", ".jsx", ".js", ".vue", ".svelte", ".css")):
        return "frontend_coder"
    return "backend_coder"


def changed_texts(run: Run) -> dict[str, str]:
    out = {}
    for p in sorted(run.ws.changed):
        f = run.repo / p
        if f.is_file() and f.stat().st_size < 400_000:
            out[p] = f.read_text(encoding="utf-8", errors="replace")
    return out


# Allowed statuses produced by the auditor model (model is never permitted to emit audit_unavailable)
MODEL_AUDIT_STATUSES = {"implemented", "partial", "missing"}
ALL_TRACE_STATUSES = {"implemented", "partial", "missing", "audit_unavailable"}


def validate_audit_batch(
    raw_data: Any,
    expected_ids: list[str],
    repo_path: Path | None = None,
    require_relevant: bool = False,
) -> tuple[bool, list[dict], list[str]]:
    """
    Deterministic validation of an audit batch JSON output.
    Returns (is_valid, valid_entries, error_messages).
    """
    errors: list[str] = []
    if not raw_data:
        return False, [], ["Audit results file is empty or missing."]
    items = raw_data if isinstance(raw_data, list) else (raw_data.get("results", []) if isinstance(raw_data, dict) else [])
    if not isinstance(items, list):
        return False, [], ["Audit results must be a list under 'results' or a top-level list."]

    expected_set = set(expected_ids)
    seen_ids: set[str] = set()
    valid_entries: list[dict] = []

    for item in items:
        if not isinstance(item, dict):
            errors.append(f"Invalid entry type: {type(item).__name__} (expected dict)")
            continue
        rid = str(item.get("id", "")).strip()
        if not rid:
            errors.append("Entry missing 'id' field.")
            continue
        if rid not in expected_set:
            errors.append(f"Unexpected requirement ID '{rid}' (not part of requested batch).")
            continue
        if rid in seen_ids:
            errors.append(f"Duplicate requirement ID '{rid}' in batch.")
            continue
        seen_ids.add(rid)

        rel_raw = item.get("relevant")
        if rel_raw is None:
            if require_relevant:
                errors.append(f"Requirement '{rid}' missing required 'relevant' field (must be 'yes' or 'no').")
                continue
        elif isinstance(rel_raw, bool):
            errors.append(f"Requirement '{rid}' has non-string 'relevant' value ({rel_raw}); must be 'yes' or 'no'.")
            continue
        else:
            rel_norm = str(rel_raw).strip().lower()
            if rel_norm not in {"yes", "no"}:
                errors.append(f"Requirement '{rid}' has invalid 'relevant' value '{rel_raw}' (must be 'yes' or 'no').")
                continue
            item["relevant"] = rel_norm

        status = str(item.get("status", "")).strip().lower()
        if status == "audit_unavailable":
            errors.append(f"Requirement '{rid}': 'audit_unavailable' cannot be emitted by the auditor; you must inspect the code and decide implemented, partial, or missing.")
            continue
        if status not in MODEL_AUDIT_STATUSES:
            errors.append(f"Requirement '{rid}' has invalid status '{status}' (must be implemented|partial|missing).")
            continue

        evidence = item.get("evidence", [])
        if status == "implemented":
            ev_list = [str(e).strip() for e in as_list(evidence) if str(e).strip()]
            if not ev_list:
                errors.append(f"Requirement '{rid}' marked 'implemented' without code evidence (file:line required).")
                continue
            invalid_ev = []
            normalized_ev = []
            for ev in ev_list:
                m = re.match(r"^([a-zA-Z0-9_\-./\\]+):(\d+)(?:-\d+)?(?:\s*.*)?$", ev)
                if not m:
                    invalid_ev.append(f"'{ev}' (missing :line format)")
                elif repo_path is not None:
                    f_clean = m.group(1).replace("\\", "/").strip().lstrip("./")
                    file_p = repo_path / f_clean
                    actual_path = file_p if file_p.is_file() else (Path(f_clean) if Path(f_clean).is_file() else None)
                    if actual_path is None:
                        invalid_ev.append(f"'{ev}' (file does not exist on disk)")
                    else:
                        try:
                            line_num = int(m.group(2))
                            total_lines = sum(1 for _ in actual_path.open(encoding="utf-8", errors="replace"))
                            if line_num < 1 or line_num > total_lines:
                                invalid_ev.append(f"'{ev}' (line {line_num} out of bounds 1..{total_lines})")
                            else:
                                normalized_ev.append(f"{f_clean}:{line_num}")
                        except Exception:
                            pass
                else:
                    line_num = int(m.group(2))
                    f_clean = m.group(1).replace("\\", "/").strip().lstrip("./")
                    normalized_ev.append(f"{f_clean}:{line_num}")
            if normalized_ev:
                item["evidence"] = normalized_ev
            elif invalid_ev:
                errors.append(f"Requirement '{rid}' has invalid evidence: {', '.join(invalid_ev)}")
                continue

        valid_entries.append(item)

    missing = [rid for rid in expected_ids if rid not in seen_ids]
    if missing:
        errors.append(f"Missing required audit entries for: {', '.join(missing)}")

    is_valid = len(errors) == 0 and len(seen_ids) == len(expected_set)
    return is_valid, valid_entries, errors


def read_file_unbounded(repo_path: Path, rel_path: str) -> str:
    """Reads a repository source file in full with no file size or character limits."""
    f = repo_path / rel_path
    if f.is_file():
        try:
            return f.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return ""
    return ""


def audit_batch(run: Run, batch: list[str], k: int, round_no: int, manifest: dict[str, Any] | None = None) -> list[dict]:
    out_file = f"{C.WORK_DIR_NAME}/audit/round{round_no}_batch{k:02d}.json"
    p_file = run.repo / out_file
    if p_file.exists():
        data = read_json(p_file, {}) or {}
        is_valid, valid_entries, _ = validate_audit_batch(data, batch, repo_path=run.repo)
        if is_valid:
            llm.say("auditor", f"reusing audit batch {k} ({len(valid_entries)} results)")
            return valid_entries

    batch_key = f"batch_{k:02d}"
    batch_info = (manifest or {}).get(batch_key, {})
    cand_files = batch_info.get("files", [])

    if cand_files:
        inter_dir = run.repo / C.WORK_DIR_NAME / "audit" / "intermediate"
        inter_dir.mkdir(parents=True, exist_ok=True)
        collected_intermediate: list[dict] = []

        for f_idx, target_path in enumerate(cand_files, 1):
            safe_name = re.sub(r"[^\w\-.]", "_", target_path)
            inter_file_rel = f"{C.WORK_DIR_NAME}/audit/intermediate/r{round_no}_b{k:02d}_f{f_idx:02d}_{safe_name}.json"
            inter_p = run.repo / inter_file_rel

            if inter_p.exists():
                d = read_json(inter_p, {}) or {}
                if isinstance(d, dict) and isinstance(d.get("results"), list) and d["results"]:
                    collected_intermediate.extend(d["results"])
                    continue

            # Read target candidate file with NO size cap and prefix 1-based line numbers
            file_text = read_file_unbounded(run.repo, target_path)
            numbered_text = (
                "\n".join(f"{ln}: {line}" for ln, line in enumerate(file_text.splitlines(), 1))
                if file_text
                else ""
            )

            task = f"""Audit these requirements against the ACTUAL code quickly and decisively: {', '.join(batch)}

=== REQUIREMENT TEXT ===
{req_text(run, batch)}

=== CANDIDATE CODE (inspect other files ONLY if necessary) ===
--- {target_path} ---
{numbered_text or '(file empty or missing on disk: search the code for them)'}

All files changed by the network: {', '.join(sorted(run.ws.changed))}

For EACH requirement decide: whether it is relevant to `{target_path}` (`"relevant": "yes"` or `"no"`), and its status (`implemented` with concrete file:line evidence, `partial`, or `missing`). Require model/service/API/UI evidence ONLY when that requirement specifies those layers (do NOT demand UI screens or API endpoints for internal data models or backend-only business rules). Check server-side enforcement, API exposure, UI support for user-facing parts, and permissions.

IMPORTANT AUDIT RULES (FOLLOW STRICTLY):
1. RELEVANCE FIELD ("relevant": "yes" | "no"): Include `"relevant": "yes"` or `"no"` in every entry of `"results"`:
   - Set `"relevant": "yes"` if `{target_path}` is responsible for implementing, enforcing, exposing, validating, rendering, or testing any architectural slice of that requirement. Cite exact existing `file:line` evidence (never guess or estimate line numbers) and report genuine gaps/bugs in `{target_path}` inside `"defects"`.
   - Set `"relevant": "no"` ONLY when the requirement belongs purely to other files/layers and is NOT part of `{target_path}`'s responsibility. When `"relevant"` is `"no"`, set `"status": "missing"`, `"evidence": []`, and `"defects": []` (do NOT emit out-of-scope defects saying `{target_path}` lacks another module's logic). NEVER set `"relevant": "no"` to hide a genuinely missing requirement that `{target_path}` should own.
2. NO FIXES: Emit ONLY "file" and "problem" inside "defects". Do NOT include a "fix" field and do NOT spend
   time figuring out or suggesting how to fix issues.
3. MODERATE PROBLEM DETAIL: When reporting a defect, describe "problem" in moderate detail — clearly state
   which requirement rule, field, validation, edge case, or check is missing, broken, or unenforced and
   where in the code it fails (symbol names, condition, line range). Avoid vague one-liners and avoid long essays.
4. WORK FAST — DO NOT OVERTHINK OR WASTE TIME: The candidate file above is already provided in full with exact
   1-based line numbers (`1: ...`). Read other files only when strictly necessary to check a reference or call
   target; avoid unnecessary tool calls, redundant reads, or prolonged deliberation. Immediately write {inter_file_rel} and finish with DONE:.

Write:
FILE: {inter_file_rel}
```json
{{"results": [{{"id": "", "relevant": "yes|no", "status": "implemented|partial|missing", "evidence": ["file:line"],
  "defects": [{{"file": "affected file path", "problem": "moderately detailed description of the problem"}}]}}]}}
```
then DONE:.

=== FILE-LEVEL AUDIT ADDENDUM ===
You are currently evaluating candidate file: `{target_path}`.
Because requirements span multiple layers (e.g., data models define persistence and constraints,
services enforce business rules and workflows, serializers handle validation, and UI components
render user interaction), this single file may not implement the entire requirement on its own, and
some requirements in this batch belong entirely to other candidate files.
Focus your evaluation strictly on the slice of each requirement that applies to this specific file's
architectural layer and responsibilities. Mark non-applicable requirements as `"relevant": "no"` with
`"status": "missing"`, `"evidence": []`, `"defects": []` instead of logging out-of-scope defects. For
relevant requirements (`"relevant": "yes"`), record any genuine defect or gap belonging to this file's
responsibility in moderate detail (without proposing fixes), and cite concrete `file:line` evidence for
the obligations this file fulfills."""

            def _validate_inter(p=inter_p, b=batch, rp=run.repo):
                d_val, parse_err = _read_audit_json(p)
                if parse_err:
                    return parse_err
                ok_i, _, errs_i = validate_audit_batch(d_val, b, repo_path=rp, require_relevant=True)
                return None if ok_i else "; ".join(errs_i[:4])

            run_agent(run, "auditor", task, read_only=True, max_steps=int(getattr(C, "AUDITOR_MAX_STEPS", 256)),
                      must_write=[inter_file_rel], validate=_validate_inter,
                      label=f"audit b{k} ({Path(target_path).name})")
            d = read_json(inter_p, {}) or {}
            if isinstance(d, dict) and isinstance(d.get("results"), list):
                collected_intermediate.extend(d["results"])

        # Deterministic aggregation of per-file intermediate findings into the final batch format
        aggregated: list[dict] = []
        for rid in batch:
            r_entries = [e for e in collected_intermediate if isinstance(e, dict) and str(e.get("id")) == rid]
            ev_list: list[str] = []
            defects_list: list[dict] = []
            saw_yes = False
            saw_legacy_activity = False
            for e in r_entries:
                rel_raw = e.get("relevant")
                if rel_raw is None:
                    rel_norm = ""
                elif isinstance(rel_raw, bool):
                    rel_norm = "yes" if rel_raw else "no"
                else:
                    rel_norm = str(rel_raw).strip().lower()

                if rel_norm == "no":
                    # Candidate file is not relevant to this requirement: do not pollute defects/evidence
                    continue
                if rel_norm == "yes":
                    saw_yes = True

                entry_ev = [str(ev).strip() for ev in as_list(e.get("evidence")) if str(ev).strip()]
                entry_defects = [
                    {dk: dv for dk, dv in dfx.items() if dk != "fix"}
                    for dfx in as_list(e.get("defects"))
                    if isinstance(dfx, dict) and dfx.get("problem")
                ]
                if not rel_norm and (entry_ev or entry_defects):
                    saw_legacy_activity = True
                for ev_s in entry_ev:
                    if ev_s not in ev_list:
                        ev_list.append(ev_s)
                defects_list.extend(entry_defects)

            if defects_list:
                status = "partial" if ev_list else "missing"
            elif ev_list:
                status = "implemented"
            else:
                status = "missing"

            aggregated.append({
                "id": rid,
                "relevant": "yes" if (saw_yes or saw_legacy_activity) else "no",
                "status": status,
                "evidence": ev_list,
                "defects": defects_list,
            })

        batch_deliverable = {"results": aggregated}
        p_file.parent.mkdir(parents=True, exist_ok=True)
        p_file.write_text(json.dumps(batch_deliverable, indent=2), encoding="utf-8")

    else:
        # Fallback if no planned files mapped to this batch in FILE_PLAN.json
        task = f"""Audit these requirements against the ACTUAL code quickly and decisively: {', '.join(batch)}

=== REQUIREMENT TEXT ===
{req_text(run, batch)}

=== CANDIDATE CODE (search and read targeted files as needed) ===
(no file in FILE_PLAN.json specifically claims these requirements: locate the relevant code quickly)

All files changed by the network: {', '.join(sorted(run.ws.changed))}

For EACH requirement decide: `"relevant"` (`"yes"` if applicable to this codebase/scope, `"no"` if inapplicable)
and status: `implemented` (enforced on the real code path, with file:line evidence), `partial`, or `missing`.
Require model/service/API/UI evidence ONLY when that requirement specifies those layers (do NOT demand UI
screens or API endpoints for internal data models or backend-only business rules). Check server-side
enforcement, API exposure, UI support for user-facing parts, and permissions.

IMPORTANT AUDIT RULES (FOLLOW STRICTLY):
1. RELEVANCE FIELD ("relevant": "yes" | "no"): Every entry in `"results"` MUST include `"relevant": "yes"` or
   `"relevant": "no"`. Use `"no"` (with `"status": "missing"`, `"evidence": []`, `"defects": []`) only when a
   requirement is wholly inapplicable to this repository/scope; otherwise use `"yes"`.
2. NO FIXES: Emit ONLY "file" and "problem" inside "defects". Do NOT include a "fix" field and do NOT spend
   time figuring out or suggesting how to fix issues.
3. MODERATE PROBLEM DETAIL: When reporting a defect, describe "problem" in moderate detail — clearly state
   which requirement rule, field, validation, edge case, or check is missing, broken, or unenforced and
   where in the code it fails (symbol names, condition, line range). Avoid vague one-liners and avoid long essays.
4. WORK FAST — DO NOT OVERTHINK OR WASTE TIME: Use targeted searches, avoid broad directory scans or redundant
   reads, and write {out_file} and DONE: immediately once each requirement is verified.

Write:
FILE: {out_file}
```json
{{"results": [{{"id": "", "relevant": "yes|no", "status": "implemented|partial|missing", "evidence": ["file:line"],
  "defects": [{{"file": "affected file path", "problem": "moderately detailed description of the problem"}}]}}]}}
```
then DONE:."""
        run_agent(run, "auditor", task, read_only=True, max_steps=int(getattr(C, "AUDITOR_MAX_STEPS", 256)), must_write=[out_file], label=f"audit batch {k}")

    data, parse_err = _read_audit_json(p_file)
    if parse_err:
        is_valid, valid_results, errors = False, [], [parse_err]
    else:
        is_valid, valid_results, errors = validate_audit_batch(data or {}, batch, repo_path=run.repo, require_relevant=True)

    if not is_valid:
        err_msg = "\n- ".join(errors[:6])
        diag = diagnose_agent_failure(run, "auditor", error=f"audit validation failed: {err_msg}", missing_files=[out_file])
        retry_task = f"""The audit results in {out_file} failed schema validation:
- {err_msg}

{diag}

Write the corrected audit results directly into {out_file} covering EXACTLY these requirements: {', '.join(batch)}.
Rules:
- Exactly one result per requested ID
- Valid 'relevant': 'yes' or 'no'
- Valid status: 'implemented', 'partial', or 'missing'
- If 'implemented', cite concrete existing 'file:line' in 'evidence'
- In 'defects', include ONLY 'file' and 'problem' (NO 'fix' field); describe each problem in moderate detail
- Work fast without overthinking and finish with DONE: immediately
- No unexpected or duplicate IDs

FILE: {out_file}
```json
{{"results": [{{"id": "REQ_ID", "relevant": "yes|no", "status": "implemented|partial|missing", "evidence": ["file:line"], "defects": [{{"file": "affected file path", "problem": "moderately detailed description of the problem"}}]}}]}}
```
then finish with DONE:."""
        run_agent(run, "auditor", retry_task, read_only=True, max_steps=int(getattr(C, "AUDITOR_MAX_STEPS", 256)), must_write=[out_file], label=f"audit batch {k} (retry)")
        data, parse_err = _read_audit_json(p_file)
        if parse_err:
            is_valid, valid_results, errors = False, [], [parse_err]
        else:
            is_valid, valid_results, errors = validate_audit_batch(data or {}, batch, repo_path=run.repo, require_relevant=True)

    # Strip any 'fix' field from newly written batch outputs if an LLM still emitted one
    had_fix = False
    for entry in valid_results:
        cleaned_defs = []
        for dfx in as_list(entry.get("defects")):
            if isinstance(dfx, dict):
                if "fix" in dfx:
                    had_fix = True
                    cleaned_defs.append({dk: dv for dk, dv in dfx.items() if dk != "fix"})
                else:
                    cleaned_defs.append(dfx)
        if isinstance(entry, dict) and "defects" in entry:
            entry["defects"] = cleaned_defs
    if had_fix and p_file.exists():
        p_file.write_text(json.dumps({"results": valid_results}, indent=2), encoding="utf-8")

    found_ids = {str(r.get("id")) for r in valid_results}
    still_missing = [rid for rid in batch if rid not in found_ids]

    # Honest audit reporting: do not fabricate 'implemented' or 'partial' statuses
    for mid in still_missing:
        valid_results.append({
            "id": mid,
            "relevant": "yes",
            "status": "audit_unavailable",
            "evidence": [],
            "defects": [{"file": "(audit)", "problem": f"Auditor failed to produce verified audit output for {mid}"}],
        })
        llm.say("auditor", f"Audit unavailable after retries for {mid} (recorded as audit_unavailable)")

    return valid_results


def phase_audit(run: Run) -> None:
    if run.state.get("implementation_halted"):
        llm.say("master", "Skipping audit: implementation was halted due to verification failure.")
        return
    if run.done("audit"):
        return
    trace: dict[str, dict] = run.state.get("trace", {})
    ids = required_ids(run)
    pending = [i for i in ids if trace.get(i, {}).get("status") != "implemented"]
    completed_rounds = int(run.state.get("audit_round_completed", 0) or 0)
    round_batches: dict[str, list[list[str]]] = run.state.setdefault("audit_round_batches", {})
    audit_dir = run.repo / C.WORK_DIR_NAME / "audit"

    for round_no in range(1, C.AUDIT_ROUNDS + 1):
        if round_no <= completed_rounds:
            pending = [i for i in ids if trace.get(i, {}).get("status") != "implemented"]
            continue
        BATCH_SIZE = 10
        r_key = str(round_no)
        if r_key in round_batches and isinstance(round_batches[r_key], list) and round_batches[r_key]:
            batches = round_batches[r_key]
        else:
            existing_batch_files = sorted(
                audit_dir.glob(f"round{round_no}_batch*.json"),
                key=lambda p: int(m.group(1)) if (m := re.search(r"batch(\d+)$", p.stem)) else 0,
            ) if audit_dir.exists() else []
            reconstructed: list[list[str]] = []
            covered_ids: set[str] = set()
            for bf in existing_batch_files:
                d_bf = read_json(bf, {}) or {}
                res_bf = d_bf.get("results", []) if isinstance(d_bf, dict) else []
                b_ids = [str(item.get("id")) for item in res_bf if isinstance(item, dict) and item.get("id")]
                if b_ids:
                    reconstructed.append(b_ids)
                    covered_ids.update(b_ids)
            if reconstructed:
                remaining_pending = [i for i in pending if i not in covered_ids]
                batches = reconstructed + [remaining_pending[i:i + BATCH_SIZE] for i in range(0, len(remaining_pending), BATCH_SIZE)]
            else:
                batches = [pending[i:i + BATCH_SIZE] for i in range(0, len(pending), BATCH_SIZE)]
            round_batches[r_key] = batches
            run.save()

        total_reqs_in_round = sum(len(b) for b in batches)
        llm.banner("auditor", f"COMPLIANCE AUDIT, ROUND {round_no}", f"{total_reqs_in_round} requirement(s) to audit")
        stubs = tools.find_stubs(run.ws, sorted(run.ws.changed))

        manifest_path = run.repo / C.WORK_DIR_NAME / "audit" / "AUDIT_BATCH_MANIFEST.json"
        plan_path = run.file("FILE_PLAN.json")
        manifest = build_audit_manifest(plan_path, batches, manifest_path, repo_path=run.repo)
        llm.say("auditor", f"Built audit manifest with {len(manifest)} batches ({BATCH_SIZE} reqs/batch) -> {manifest_path.name}")

        audit_workers = int(getattr(C, "AUDIT_PARALLEL_CALLS", 5))
        results = parallel(
            lambda kb: audit_batch(run, kb[1], kb[0], round_no, manifest),
            list(enumerate(batches, 1)),
            workers=audit_workers,
        )
        defects_by_file: dict[str, list[str]] = {}
        for res in results:
            for r in res:
                rid = str(r.get("id", ""))
                if not rid:
                    continue
                trace[rid] = {"status": r.get("status", "unknown"), "evidence": as_list(r.get("evidence"))[:6]}
                for dfx in as_list(r.get("defects")):
                    if isinstance(dfx, dict):
                        f = str(dfx.get("file") or "").strip().lstrip("./") or "(new file)"
                        prob_txt = str(dfx.get("problem") or "").strip()
                        fix_txt = str(dfx.get("fix") or "").strip()
                        msg = f"[{rid}] {prob_txt}" + (f" -> FIX: {fix_txt}" if fix_txt else "")
                        defects_by_file.setdefault(f, []).append(msg)
        for s in stubs:
            defects_by_file.setdefault(s["file"], []).append(
                f"[stub] line {s['line']}: {s['kind']}: `{s['text']}` -> FIX: implement it completely")
        run.state["trace"] = trace
        run.save()
        n = sum(len(v) for v in defects_by_file.values())
        statuses = [trace.get(i, {}).get("status", "unknown") for i in ids]
        llm.say("auditor", f"implemented {statuses.count('implemented')}, partial {statuses.count('partial')}, "
                           f"missing {statuses.count('missing')}; {n} defect(s) in {len(defects_by_file)} file(s)")
        if not defects_by_file:
            break

        done_remed = set((run.state.get("audit_remediate_done") or {}).get(r_key, []))

        def remediate(item):
            path, items = item
            if path in done_remed:
                llm.say("master", f"reusing completed remediation for {path}")
                return
            agent = owner_of(run, path) if path != "(new file)" else "backend_coder"
            rem_steps = (
                int(getattr(C, "BACKEND_CODER_MAX_STEPS", 256)) if agent == "backend_coder"
                else int(getattr(C, "FRONTEND_CODER_MAX_STEPS", 256)) if agent == "frontend_coder"
                else int(getattr(C, "INTEGRATOR_MAX_STEPS", 256)) if agent == "integrator"
                else 64
            )
            diag = diagnose_agent_failure(run, agent, error=f"{len(items)} defect(s) in {path}", missing_files=[path] if not (run.repo / path).exists() else None)
            llm._thread_slot.sem = llm._remediate_slots
            try:
                res_rem = run_agent(run, agent, f"""The compliance auditor found these defects. Fix every one completely
(this may require changes in other files too: models, services, API, UI, migrations).

FILE: {path}
DEFECTS:
{chr(10).join('- ' + x for x in items)}

{diag}

=== REQUIREMENT TEXT ===
{req_text(run, list({x[1:x.index(']')] for x in items if x.startswith('[') and not x.startswith('[stub')}))}

=== CONVENTIONS GUIDE ===
{run.text('CONVENTIONS.md')}

Read the code first. After changing models, generate the migration with the framework's command. Run a quick
check of what you changed. Then DONE: listing each defect and how it was fixed.""", max_steps=rem_steps,
                      label=f"fix {path}")
            finally:
                llm._thread_slot.sem = None
            if getattr(res_rem, "finished", False) and not getattr(res_rem, "error", ""):
                run.mark_remediate_done(round_no, path)

        remediate_workers = int(getattr(C, "REMEDIATE_PARALLEL_CALLS", 6))
        parallel(remediate, sorted(defects_by_file.items()), workers=remediate_workers)
        run.state["audit_round_completed"] = round_no
        run.save()
        pending = [i for i in ids if trace.get(i, {}).get("status") != "implemented"]
        if not pending:
            break
    run.mark("audit")


# ---------------------------------------------------------------- verify / debug
ENV_FAILURE = re.compile(
    r"connection refused|could not connect to server|is the server running|ECONNREFUSED|"
    r"OperationalError: (could not|connection)|Name or service not known|No module named pytest|"
    r"command not found|is not recognized as an internal or external command|ENOENT.*spawn", re.I)


def required_failures(run: Run, results: dict) -> dict:
    """Failures the new code is accountable for: not failing at baseline (or error signature changed), not environmental."""
    base = run.state.get("baseline", {})
    base_sigs = run.state.get("baseline_signatures", {})
    out = {}
    for k, v in results.items():
        if v.get("ok"):
            continue
        # If check failed at baseline, inspect if its error signature changed
        if not base.get(k, True):
            cur_sig = _error_signature(v.get("output", ""))
            base_sig = base_sigs.get(k)
            # If the normalized error signature is identical to baseline, it is an unchanged pre-existing issue
            if base_sig and cur_sig == base_sig:
                continue
            # If error signature changed, new changes altered or regressed this check!
        elif k not in base and ENV_FAILURE.search(v.get("output", "")) and \
                not re.search(r"(Error|error).*\.(py|ts|tsx|js):\d+", v.get("output", "")[:2000]):
            continue                    # a new check that only fails because a service is down
        out[k] = v
    return out


def phase_verify(run: Run) -> bool:
    """Run every check; returns True when all required checks pass."""
    checks = run.state.get("checks", [])
    rnd = len(run.state.get("verify_rounds", []))
    if not checks:
        files = [p for p in run.ws.changed if p.endswith(".py")]
        checks = [{"name": "python_compile", "command": f"{sys.executable} -m py_compile " + " ".join(files)}] if files else []
    results = run_checks(run, checks, f"VERIFICATION ROUND {rnd + 1}")
    fails = required_failures(run, results)
    run.state.setdefault("verify_rounds", []).append(
        {k: {"ok": v["ok"], "code": v["code"]} for k, v in results.items()})
    run.state["last_results"] = results
    run.save()
    return not fails


def _triage_tier(check_name: str) -> tuple[int, str]:
    name = check_name.lower()
    if any(w in name for w in ("boot", "startup", "system_check", "check_system", "manage.py check", "django_system")):
        return 1, "Tier 1: Framework Boot & System Check (Root Blocker)"
    if any(w in name for w in ("makemigration", "migration", "migrate", "fk", "foreign_key")):
        return 2, "Tier 2: Database Schema & Migrations"
    if any(w in name for w in ("pytest", "unittest", "test_backend", "service_test", "permission", "manifest", "nav")):
        return 3, "Tier 3: Backend Logic & Tests"
    if any(w in name for w in ("typecheck", "tsc", "build", "vite", "webpack", "compile")):
        return 4, "Tier 4: Frontend Typecheck & Build"
    if any(w in name for w in ("frontend_test", "jest", "vitest", "cypress")):
        return 5, "Tier 5: Frontend Tests"
    return 6, "Tier 6: Linters & Boundary Checks"


def phase_debug(run: Run) -> None:
    results = run.state.get("last_results", {})
    fails = required_failures(run, results)
    pre = [k for k, v in results.items() if not v["ok"] and k not in fails]
    rnd = len(run.state.get("verify_rounds", []))
    sorted_fails = sorted(fails.items(), key=lambda kv: _triage_tier(kv[0])[0])

    triage_manifest_lines = ["RECOMMENDED TRIAGE ORDER (Architectural Dependency Hierarchy):"]
    for k, v in sorted_fails:
        tier_num, tier_label = _triage_tier(k)
        triage_manifest_lines.append(f"- [{tier_label}] {k} (exit code: {v['code']})")
    triage_manifest = "\n".join(triage_manifest_lines)

    body = "\n\n".join(
        f"### {k} [{_triage_tier(k)[1]}]\ncommand: {v['command']}\nexit code: {v['code']}\n{v['output']}"
        for k, v in sorted_fails
    )
    debug_diag = diagnose_agent_failure(run, "debugger", error=f"verification round {rnd} failed with {len(sorted_fails)} failing checks")
    task = f"""Verification round {rnd} failed. Fix the root causes in the code and resolve test/fixture discrepancies against the authoritative specification (never weaken requirements or disable checks).

{triage_manifest}

{debug_diag}

NOTE ON TRIAGE:
Resolving Tier 1 blockers (Framework Boot / System Check) often clears downstream migration, pytest, and lint failures automatically.
You have global visibility of all failure outputs below and the full discretion to determine the optimal repair sequence based on root causes.

DETAILED FAILING CHECKS (GLOBAL VISIBILITY):
{body}

{('PRE-EXISTING FAILURES (they also failed before any change; ignore unless the new code is involved): ' + ', '.join(pre)) if pre else ''}
{('DEFECTS REPORTED BY THE TESTER:' + chr(10) + chr(10).join(run.state.get('test_defects', []))) if run.state.get('test_defects') else ''}

FILES CHANGED BY THE NETWORK: {', '.join(sorted(run.ws.changed))}

Tackle the highest-priority failing tier first. Diagnose each failure (read the files and lines in the output), fix the root cause with surgical EDIT: blocks, re-run the failing command yourself with run_command until it passes, avoid touching unrelated platform modules, then DONE: with the cause and fix of each failure."""
    run_agent(run, "debugger", task, max_steps=C.DEBUGGER_MAX_STEPS, label=f"repair round {rnd}")
    run.save()


# ---------------------------------------------------------------- report
def phase_report(run: Run) -> str:
    results = run.state.get("last_results", {})
    base = run.state.get("baseline", {})
    trace = run.state.get("trace", {})
    ids = required_ids(run)
    statuses = [trace.get(i, {}).get("status", "not audited") for i in ids]
    created = sorted(run.ws.created)
    modified = sorted(set(run.ws.changed) - set(run.ws.created))
    m = requirements(run)
    titles = {r["id"]: r.get("title", "") for r in m.get("requirements", [])}
    plan_by_req: dict[str, list[str]] = {}
    for f in plan_files(run):
        for rid in docs.find_ids(" ".join(f["requirements"])):
            plan_by_req.setdefault(rid, []).append(f["path"])
    lines = [
        "# Multi-agent engineering report\n",
        f"**Task:** {run.task}\n",
        f"**Repository:** `{run.repo}`  ",
        f"**Specifications:** {', '.join(str(s) for s in run.specs) or '(task text)'}  ",
        f"**Duration:** {(time.time() - run.started) / 60:.0f} min this session; "
        f"{llm.STATS['calls']} model calls, {llm.STATS['fallbacks']} fallbacks, "
        f"{llm.STATS['continuations']} continuations\n",
        "## Verification (before → after)\n| check | before | after |\n|---|---|---|",
    ]
    for k, v in results.items():
        b = base.get(k)
        lines.append(f"| {k} | {'—' if b is None else ('PASS' if b else 'FAIL')} | {'PASS' if v['ok'] else 'FAIL'} |")
    # 1. Requirement-to-test traceability verification on disk
    for i in ids:
        t = trace.get(i, {})
        status = t.get("status", "not audited")
        ev = as_list(t.get("evidence", []))
        test_candidates = [
            f for f in plan_by_req.get(i, []) if "test" in f.lower()
        ] + [
            str(e) for e in ev if "test" in str(e).lower()
        ]
        def _test_file_exists(cand: str) -> bool:
            f_part = cand.split(":")[0].strip().lstrip("./")
            return bool(f_part and (run.repo / f_part).is_file())

        has_verified_test = any(_test_file_exists(c) for c in test_candidates)
        if status == "implemented" and not has_verified_test:
            t["status"] = "partial (untested)"

    # 2. Consistent status metrics computed AFTER adjustments
    final_statuses = [trace.get(i, {}).get("status", "not audited") for i in ids]
    impl_cnt = final_statuses.count("implemented")
    untested_cnt = final_statuses.count("partial (untested)")
    part_cnt = final_statuses.count("partial") + untested_cnt
    miss_cnt = final_statuses.count("missing")
    unavail_cnt = final_statuses.count("audit_unavailable")
    not_aud_cnt = final_statuses.count("not audited")

    part_desc = f"partial {part_cnt}" + (f" (incl. {untested_cnt} untested)" if untested_cnt else "")
    coverage_desc = f"implemented {impl_cnt} · {part_desc} · missing {miss_cnt}"
    if unavail_cnt:
        coverage_desc += f" · unavailable {unavail_cnt}"
    if not_aud_cnt:
        coverage_desc += f" · not audited {not_aud_cnt}"
    coverage_desc += f" (of {len(ids)})\n"

    lines += [f"\n## Requirements coverage\n{coverage_desc}",
              "| ID | title | status | files | evidence |\n|---|---|---|---|---|"]
    for i in ids:
        t = trace.get(i, {})
        status = t.get("status", "not audited")
        ev = as_list(t.get("evidence", []))
        lines.append(f"| {i} | {str(titles.get(i, ''))[:60].replace('|', '/')} | {status} | "
                     f"{', '.join(plan_by_req.get(i, []))[:120]} | {', '.join(map(str, ev))[:120]} |")
    lines += [f"\n## Files created ({len(created)})", *[f"- `{p}`" for p in created],
              f"\n## Files modified ({len(modified)})", *[f"- `{p}`" for p in modified],
              "\n## Design decisions"]
    raw_d = read_json(run.file("DESIGN.json"), {}) or {}
    d = raw_d if isinstance(raw_d, dict) else {}
    lines += [f"- **{x.get('question')}** {x.get('decision')}" for x in as_list(d.get("decisions")) if isinstance(x, dict)]
    lines += ["\n## Commands run by the agents",
              *[f"- `{c['command']}` → exit {c['exit']} ({c['agent']})" for c in run.ws.commands[-60:]],
              "\n## Model usage", *[f"- {k}: {v} call(s)" for k, v in sorted(llm.STATS["by_model"].items())]]
    report = "\n".join(lines)
    try:
        summary = llm.ask("master", run.prompts.get("master", P.BASE_PROMPTS["master"]),
                          f"Write the executive summary (max 25 lines) of this engineering run for the user: what was "
                          f"built, how the requirements are covered, what the verification shows, what remains open "
                          f"and why, and how to try the feature by hand (which roles see what). Be honest and "
                          f"specific; do not claim anything the data below does not show.\n\n{report}").text
        report = report.replace("## Verification", f"## Summary\n{summary}\n\n## Verification", 1)
    except llm.AllModelsFailed:
        pass
    run.file("REPORT.md").write_text(report, encoding="utf-8")
    run.mark("report")
    return report


# ====================================================================== graph
class GState(TypedDict, total=False):
    verified: bool
    fix_round: int
    stalled: int
    last_sig: str
    fail_count: int
    prev_fail_count: int
    passed_count: int
    prev_passed_count: int


def route(s: GState) -> str:
    """Pure routing function: decisions based entirely on GState."""
    if s.get("verified"):
        return "report"
    fix_round = s.get("fix_round", 0)
    stalled = s.get("stalled", 0)
    # Single consistent hard cap from config (C.MAX_FIX_ROUNDS) and single consecutive stall cap (3)
    if fix_round >= C.MAX_FIX_ROUNDS or stalled >= 3:
        llm.say("master", f"Stopping repair loop (rounds={fix_round}/{C.MAX_FIX_ROUNDS}, stalled={stalled}/3)")
        return "report"
    return "debug"


def build_graph(run: Run, only: list[str] | None = None):
    def node(name, fn):
        def _f(s: GState) -> GState:
            if only and name not in only:
                return {}
            fn(run)
            return {}
        return _f

    def verify_node(s: GState) -> GState:
        if only and "verify" not in only:
            return {"verified": True, "stalled": 0, "fail_count": 0, "passed_count": 0}
        ok = phase_verify(run)
        res = run.state.get("last_results", {})
        fails = required_failures(run, res)
        checks = run.state.get("checks", [])
        fail_count = len(fails)
        prev_fail_count = s.get("fail_count", 999)
        passed_count = sum(1 for c in checks if c.get("required", True) and res.get(c["name"], {}).get("ok"))
        prev_passed_count = s.get("passed_count", 0)

        sig = hashlib.md5(json.dumps({k: v["output"][-400:] for k, v in fails.items()},
                                     sort_keys=True).encode()).hexdigest()
        fix_round = s.get("fix_round", 0)
        if fix_round == 0:
            stalled = 0
        elif (passed_count > prev_passed_count) or (fail_count < prev_fail_count):
            stalled = 0
            llm.say("master", f"Verified repair progress: failing checks reduced to {fail_count} (passed={passed_count}, was {prev_passed_count})")
        else:
            stalled = s.get("stalled", 0) + 1
            if sig == s.get("last_sig"):
                llm.say("master", f"Repair stalled: identical failure signature repeated (stall {stalled}/3)")
            else:
                llm.say("master", f"Repair round did not reduce failures (failing={fail_count}, passed={passed_count}, stall {stalled}/3)")

        return {
            "verified": ok,
            "last_sig": sig,
            "stalled": stalled,
            "fail_count": fail_count,
            "prev_fail_count": prev_fail_count,
            "passed_count": passed_count,
            "prev_passed_count": prev_passed_count,
        }

    def debug_node(s: GState) -> GState:
        phase_debug(run)
        return {"fix_round": s.get("fix_round", 0) + 1}

    g = StateGraph(GState)
    order = ["master", "checks", "inspect", "requirements", "plan", "implement", "integrate", "tests", "audit"]
    fns = {"master": phase_master, "checks": phase_checks, "inspect": phase_inspect,
           "requirements": phase_requirements, "plan": phase_plan, "implement": phase_implement,
           "integrate": phase_integrate, "tests": phase_tests, "audit": phase_audit}
    for n in order:
        g.add_node(n, node(n, fns[n]))
    g.add_node("verify", verify_node)
    g.add_node("debug", debug_node)
    g.add_node("report", node("report", phase_report))
    g.add_edge(START, order[0])
    for a, b in zip(order, order[1:]):
        g.add_edge(a, b)
    g.add_edge(order[-1], "verify")
    g.add_conditional_edges("verify", route, ["report", "debug"])
    g.add_edge("debug", "verify")
    g.add_edge("report", END)
    return g.compile()


# ====================================================================== workspace discovery
CODE_MARKERS = (".git", "manage.py", "package.json", "pyproject.toml", "pom.xml", "build.gradle", "go.mod",
                "Cargo.toml", "composer.json", "Gemfile", "setup.py", "requirements.txt", "Makefile")


def _tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]{3,}", s.lower())
            if t not in {"main", "clean", "final", "bundle", "the", "and", "for", "with", "new", "src"}}


def discover(task: str) -> tuple[Path | None, list[Path]]:
    roots = []
    for r in (Path.cwd(), C.HERE.parent, C.HERE):
        if r.resolve() not in roots:
            roots.append(r.resolve())
    repos, specs = [], []
    for root in roots:
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            name = d.name.lower()
            if name.startswith(".") or "unrelated" in name or d.resolve() == C.HERE or name in tools.IGNORE_DIRS:
                continue
            score = len(_tokens(d.name) & _tokens(task))
            if any((d / m).exists() for m in CODE_MARKERS):
                repos.append((score, d.resolve()))
            elif any(p.suffix.lower() in docs.DOC_EXT | {".md", ".txt", ".puml"} for p in d.glob("*")):
                specs.append((score, d.resolve()))
    repos = sorted(set(repos), key=lambda x: -x[0])
    specs = sorted(set(specs), key=lambda x: -x[0])
    repo = None
    if repos and repos[0][0] > 0 and (len(repos) == 1 or repos[0][0] > repos[1][0]):
        repo = repos[0][1]
    elif len(repos) == 1:
        repo = repos[0][1]
    elif repos and sys.stdin.isatty():
        print("\nWhich folder is the target repository?")
        for i, (_, p) in enumerate(repos, 1):
            print(f"  {i}. {p}")
        ans = input("Number: ").strip()
        if ans.isdigit() and 1 <= int(ans) <= len(repos):
            repo = repos[int(ans) - 1][1]
    spec_dirs = [p for s, p in specs if s > 0][:1]
    return repo, spec_dirs


def ask_prompt() -> str:
    print("=" * 78)
    print("Multi-Agent Repository Engineering Network")
    print("=" * 78)
    print("[MASTER] What should the network build? Paste the task (empty line to finish),")
    print("         or press Enter on an empty first line to use the default specification-driven task.\n")
    lines = []
    try:
        while True:
            line = input("Prompt > " if not lines else "       > ")
            if not line.strip():
                break
            lines.append(line)
    except EOFError:
        pass
    return "\n".join(lines).strip() or C.DEFAULT_PROMPT


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Multi-agent repository engineering network")
    ap.add_argument("prompt", nargs="*", help="the task (asked interactively if omitted)")
    ap.add_argument("--repo", help="target repository folder")
    ap.add_argument("--specs", nargs="*", default=None, help="specification files or folders")
    ap.add_argument("--fresh", action="store_true", help="ignore saved progress and plan again")
    ap.add_argument("--from-phase", choices=PHASES, help="redo from this phase on")
    ap.add_argument("--only", nargs="*", choices=PHASES, help="run only these phases")
    ap.add_argument("--no-commit", action="store_true", help="do not create git checkpoint commits")
    ap.add_argument("--yes", "-y", action="store_true", help="do not ask for confirmation")
    a = ap.parse_args(argv)

    task = " ".join(a.prompt).strip()
    repo = Path(a.repo) if a.repo else None
    if not task and repo and (repo / C.WORK_DIR_NAME / "state.json").exists():
        saved_state = read_json(repo / C.WORK_DIR_NAME / "state.json", {}) or {}
        if isinstance(saved_state, dict) and saved_state.get("task"):
            task = saved_state["task"]
    task = task or ask_prompt()
    specs = [Path(s) for s in a.specs] if a.specs is not None else None
    if repo is None or specs is None:
        found_repo, found_specs = discover(task)
        repo = repo or found_repo
        specs = specs if specs is not None else found_specs
    if not repo or not repo.is_dir():
        raise SystemExit("[MASTER] could not determine the target repository: pass --repo <folder>")
    for s in specs:
        if not s.exists():
            raise SystemExit(f"[MASTER] specification path not found: {s}")
    print(f"\n[MASTER] Task:\n{task}\n")
    print(f"[MASTER] Repository:     {repo.resolve()}")
    print(f"[MASTER] Specifications: {', '.join(str(s.resolve()) for s in specs) or '(none: the task text is the spec)'}")
    for agent in C.AGENT_NAMES:
        chain = C.agent_chain(agent)
        print(f"[MASTER] {agent:<15} {chain[0][0] + ':' + chain[0][1] if chain else 'NO MODEL (set API keys)'}"
              f"{'  (+' + str(len(chain) - 1) + ' backups)' if len(chain) > 1 else ''}")
    if not a.yes and sys.stdin.isatty():
        if input("\n[MASTER] Start? [Y/n] ").strip().lower() in ("n", "no"):
            return
    run = Run(task, repo, specs, fresh=a.fresh, commit=False if a.no_commit else None)
    if a.from_phase:
        run.reset_from(a.from_phase)
    if run.commit_enabled:
        print("[MASTER] git checkpoints: one commit per phase (undo with git reset/revert)")
    graph = build_graph(run, a.only)
    graph.invoke({"fix_round": 0, "stalled": 0}, {"recursion_limit": 200})
    rep = run.file("REPORT.md")
    if rep.exists():
        print("\n" + tools.clip(rep.read_text(encoding="utf-8"), 6000))
        print(f"\n[MASTER] Full report: {rep}")


if __name__ == "__main__":
    main()
