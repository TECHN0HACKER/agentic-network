"""
Model access for every agent: streaming, live thoughts, per-agent fallback.

chat(agent, messages) walks that agent's chain (PRIMARY, then BACKUPs from
config.py) and returns the first complete answer:

  * streams the answer, so a busy endpoint is detected by silence
    (FIRST_TOKEN_TIMEOUT) instead of a long request timeout;
  * shows the model's reasoning live (reasoning_content / reasoning / <think>);
  * on timeout, 5xx, quota, 404, "request too large": THIS agent moves to its
    next model; the failed model rests for MODEL_COOLDOWN seconds;
  * short rate-limit waits are waited out on the same model;
  * an answer cut off by the output limit is continued automatically;
  * a max_tokens value the endpoint refuses is lowered and retried.
"""
from __future__ import annotations

import base64
import json
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from openai import OpenAI

import config as C

if sys.platform == "win32":
    import os
    os.system("")                                # turn on ANSI colours in the Windows console
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

_lock = threading.Lock()
_print_lock = threading.Lock()
_clients: dict[tuple[str, str], OpenAI] = {}
_demote_counter = 0
_demoted: dict[tuple[str, str], int] = {}           # model -> demotion rank (higher = placed later in priority list)
_demoted_at: dict[tuple[str, str], float] = {}      # model -> timestamp when demoted (for cooldown expiry)
_demoted_turns: dict[tuple[str, str], int] = {}     # model -> number of chat turns elapsed since demoted
_resting: dict[tuple[str, str], float] = {}         # backwards compatibility


def _demote(model_key: tuple[str, str]) -> None:
    global _demote_counter
    with _lock:
        _demote_counter += 1
        _demoted[model_key] = _demote_counter
        _demoted_at[model_key] = time.time()
        _demoted_turns[model_key] = 0


def _refresh_demotions() -> None:
    """Auto-recover demoted models when their cooldown expires or after DEMOTE_RESET_TURNS turns."""
    with _lock:
        if not _demoted:
            _demoted_at.clear()
            _demoted_turns.clear()
            return
        now = time.time()
        cooldown_sec = float(getattr(C, "MODEL_COOLDOWN", 600.0))
        reset_turns = int(getattr(C, "DEMOTE_RESET_TURNS", 10))
        expired = []
        for m in list(_demoted.keys()):
            turns = _demoted_turns.get(m, 0) + 1
            _demoted_turns[m] = turns
            age = now - _demoted_at.get(m, now)
            if (cooldown_sec > 0 and age >= cooldown_sec) or (reset_turns > 0 and turns >= reset_turns):
                expired.append(m)
        for m in expired:
            _demoted.pop(m, None)
            _demoted_at.pop(m, None)
            _demoted_turns.pop(m, None)
_missing: set[tuple[str, str]] = set()          # 404 / no access, for this run
_dead_keys: set[str] = set()                    # provider whose key was refused
_max_tokens: dict[tuple[str, str], int] = {}    # learned per-model output limits
_slots = threading.Semaphore(max(1, C.PARALLEL_CALLS))
_audit_slots = threading.Semaphore(max(1, int(getattr(C, "AUDIT_PARALLEL_CALLS", 5))))
_remediate_slots = threading.Semaphore(max(1, int(getattr(C, "REMEDIATE_PARALLEL_CALLS", 6))))
_thread_slot = threading.local()

STATS = {"calls": 0, "failures": 0, "fallbacks": 0, "continuations": 0, "rate_waits": 0,
         "by_model": {}}
TRANSCRIPT_DIR: Path | None = None              # set by the orchestrator
FAKE = None                                     # tests: callable(agent, messages) -> str


class AllModelsFailed(RuntimeError):
    pass


@dataclass
class Reply:
    text: str
    thought: str = ""
    model: str = ""
    seconds: float = 0.0
    attempts: list = field(default_factory=list)


# ---------------------------------------------------------------- console
COLORS = {"master": "95", "inspector": "36", "planner": "94", "backend_coder": "92",
          "frontend_coder": "96", "integrator": "93", "tester": "33", "auditor": "91",
          "verifier": "37", "debugger": "35"}


def _c(agent: str, text: str) -> str:
    if not sys.stdout.isatty():
        return text
    return f"\033[{COLORS.get(agent, '0')}m{text}\033[0m"


def say(agent: str, msg: str) -> None:
    if not C.VERBOSE:
        return
    with _print_lock:
        print(_c(agent, f"[{agent.upper()}] {msg}"), flush=True)


def banner(agent: str, title: str, body: str = "") -> None:
    if not C.VERBOSE:
        return
    with _print_lock:
        print(_c(agent, "=" * 78), flush=True)
        print(_c(agent, f"[{agent.upper()} - {title}]"), flush=True)
        if body:
            print(body.rstrip(), flush=True)
        print(_c(agent, "=" * 78), flush=True)


class _ThoughtPrinter:
    """Prints an agent's reasoning line by line as it streams in."""

    def __init__(self, agent: str, model: str):
        self.agent, self.model, self.buf, self.started, self.total = agent, model, "", False, 0

    def feed(self, text: str) -> None:
        if C.THOUGHTS == "off" or not C.VERBOSE or not text:
            return
        self.total += len(text)
        if C.THOUGHTS == "summary" and self.total > 600:
            return
        self.buf += text
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self._emit(line)

    def _emit(self, line: str) -> None:
        with _print_lock:
            if not self.started:
                print(_c(self.agent, f"[{self.agent.upper()} - THOUGHT] ({self.model})"), flush=True)
                self.started = True
            if line.strip():
                print(_c(self.agent, "  · ") + line.rstrip(), flush=True)

    def close(self) -> None:
        if self.buf.strip():
            self._emit(self.buf)
        self.buf = ""


def get_in_flight_state(agent: str = "", task_token: str = "") -> str:
    if TRANSCRIPT_DIR is not None:
        target_file = None
        if agent:
            if task_token:
                p_tok = TRANSCRIPT_DIR.parent / f"IN_FLIGHT_{agent}_{task_token}.json"
                if p_tok.exists():
                    target_file = p_tok
            else:
                p_role = TRANSCRIPT_DIR.parent / f"IN_FLIGHT_{agent}.json"
                if p_role.exists():
                    target_file = p_role
        if target_file is not None and target_file.exists():
            try:
                data = json.loads(target_file.read_text(encoding="utf-8"))
                return (
                    f"\n[IN-FLIGHT CONTEXT FROM PREVIOUS ATTEMPT]:\n"
                    f"Agent: {data.get('agent', agent)}\n"
                    f"Active Task: {data.get('task')}\n"
                    f"Target File: {data.get('active_file')}\n"
                    f"Completed Actions: {json.dumps(data.get('completed_actions', []))}\n"
                    f"Recent Findings: {json.dumps(data.get('recent_observations', []))}\n"
                    f"Pending Actions: {json.dumps(data.get('pending_actions', []))}\n"
                    f"Resume directly from where the previous model left off without re-scanning unchanged directories.\n"
                )
            except Exception:
                pass
    return ""


# ---------------------------------------------------------------- clients
def _client(prov: str, agent: str, model: str = "") -> OpenAI:
    key = C.provider_key(prov, agent)
    first_to = C.get_first_token_timeout(model) if model else C.FIRST_TOKEN_TIMEOUT
    read_timeout = float(first_to)
    cache_key = (prov, key, read_timeout)
    with _lock:
        if cache_key not in _clients:
            _clients[cache_key] = OpenAI(
                base_url=C.PROVIDERS[prov]["base_url"], api_key=key, max_retries=0,
                timeout=httpx.Timeout(connect=20.0, read=read_timeout,
                                      write=60.0, pool=60.0))
        return _clients[cache_key]


def _field(obj, *names):
    for n in names:
        v = getattr(obj, n, None)
        if v:
            return v
    extra = getattr(obj, "model_extra", None) or {}
    for n in names:
        if extra.get(n):
            return extra[n]
    return None


class _Truncated(Exception):
    pass


class _ThoughtLoopDetected(Exception):
    """Raised when an autoregressive repetitive loop is detected in a model's thoughts."""

    def __init__(self, line: str, count: int, interval: int):
        super().__init__(
            f"Autoregressive thought loop detected: line '{line}' repeated {count} times "
            f"with fixed interval of {interval} lines"
        )
        self.line = line
        self.count = count
        self.interval = interval


class ThoughtLoopDetector:
    """Detects autoregressive repetitive loops in a model's thoughts.

    Applies only during and for a model's thoughts (not visible response text).
    The unit forming the basis for detection is a non-empty line of thought.
    Triggers if a line has been repeated over 10 times (>10 occurrences) AND
    for the past 10 occurrences, it occurred regularly at a fixed interval of lines after.
    """

    def __init__(self):
        self.buf = ""
        self.line_count = 0
        self.occurrences: dict[str, list[int]] = {}

    def feed(self, text: str) -> tuple[bool, str, int, int]:
        """Feed a chunk of streaming thought text.

        Returns:
            (is_loop, line, count, interval)
            If no loop detected: (False, "", 0, 0)
        """
        if not text:
            return False, "", 0, 0
        self.buf += text
        while "\n" in self.buf:
            raw_line, self.buf = self.buf.split("\n", 1)
            line = raw_line.strip()
            if not line:
                continue
            idx = self.line_count
            self.line_count += 1
            occ = self.occurrences.setdefault(line, [])
            occ.append(idx)
            if len(occ) > 10:
                # The past 10 occurrences (last 11 entries) define 10 consecutive intervals
                intervals = [occ[-i] - occ[-i - 1] for i in range(1, 11)]
                if len(set(intervals)) == 1 and intervals[0] > 0:
                    return True, line, len(occ), intervals[0]
        return False, "", 0, 0

    def close(self) -> tuple[bool, str, int, int]:
        """Flush any trailing thought in the buffer and evaluate."""
        if self.buf.strip():
            return self.feed("\n")
        return False, "", 0, 0


def _stream_once(agent, prov, model, messages, max_tokens, temperature):
    """One streamed request. Returns (answer, thought, finish_reason)."""
    client = _client(prov, agent, model)
    kwargs = dict(model=model, messages=messages, stream=True, max_tokens=max_tokens)
    if temperature is not None:
        kwargs["temperature"] = temperature
    printer = _ThoughtPrinter(agent, f"{prov}:{model}")
    thought_detector = ThoughtLoopDetector()
    answer, thought, finish = [], [], None
    in_think = False
    pending = ""

    def _feed_thought(piece: str) -> None:
        if not piece:
            return
        thought.append(piece)
        printer.feed(piece)
        is_loop, r_line, r_count, r_int = thought_detector.feed(piece)
        if is_loop:
            raise _ThoughtLoopDetected(r_line, r_count, r_int)
    start = time.time()
    first_token_timeout = C.get_first_token_timeout(model) if model else C.FIRST_TOKEN_TIMEOUT
    inter_token_timeout = float(getattr(C, "INTER_TOKEN_TIMEOUT", 60.0))
    first_token_time = None
    last_token_time = start
    stream = None
    stop_watchdog = threading.Event()
    watchdog_error: list[str] = []

    def _watchdog():
        while not stop_watchdog.wait(0.5):
            now_w = time.time()
            if not watchdog_error:
                if now_w - start > C.MAX_CALL_SECONDS:
                    watchdog_error.append(f"answer took longer than {C.MAX_CALL_SECONDS:.0f}s")
                elif first_token_time is None and now_w - start > first_token_timeout:
                    watchdog_error.append(f"no first token received after {first_token_timeout:.0f}s (gateway idle/queued)")
                elif first_token_time is not None and now_w - last_token_time > inter_token_timeout:
                    watchdog_error.append(f"stream stalled: no token received for {inter_token_timeout:.0f}s")
            if watchdog_error and stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
                return

    watchdog_thread = threading.Thread(target=_watchdog, daemon=True)
    watchdog_thread.start()
    try:
        stream = client.chat.completions.create(**kwargs)
        for chunk in stream:
            if watchdog_error:
                raise TimeoutError(watchdog_error[0])
            now = time.time()
            if now - start > C.MAX_CALL_SECONDS:
                raise TimeoutError(f"answer took longer than {C.MAX_CALL_SECONDS:.0f}s")
            if first_token_time is None and now - start > first_token_timeout:
                raise TimeoutError(f"no first token received after {first_token_timeout:.0f}s (gateway idle/queued)")
            if first_token_time is not None and now - last_token_time > inter_token_timeout:
                raise TimeoutError(f"stream stalled: no token received for {inter_token_timeout:.0f}s")
            if not chunk.choices:
                continue
            ch = chunk.choices[0]
            delta = ch.delta
            if delta is not None:
                r = _field(delta, "reasoning_content", "reasoning")
                if r:
                    _feed_thought(r)
                piece = delta.content or ""
                if piece:
                    # split <think>...</think> out of the visible answer (tags may span chunks)
                    pending += piece
                    while pending:
                        tag = "</think>" if in_think else "<think>"
                        k = pending.find(tag)
                        if k < 0:
                            keep = max((n for n in range(1, len(tag)) if pending.endswith(tag[:n])), default=0)
                            head = pending[:len(pending) - keep]
                            if in_think:
                                _feed_thought(head)
                            else:
                                answer.append(head)
                            pending = pending[len(pending) - keep:] if keep else ""
                            break
                        if in_think:
                            _feed_thought(pending[:k])
                        else:
                            answer.append(pending[:k])
                        pending = pending[k + len(tag):]
                        in_think = not in_think
                if r or piece:
                    now_tok = time.time()
                    if first_token_time is None:
                        first_token_time = now_tok
                    last_token_time = now_tok
            if ch.finish_reason:
                finish = ch.finish_reason
        if watchdog_error:
            raise TimeoutError(watchdog_error[0])
        is_loop, r_line, r_count, r_int = thought_detector.close()
        if is_loop:
            raise _ThoughtLoopDetected(r_line, r_count, r_int)
    except Exception as exc:
        if isinstance(exc, _ThoughtLoopDetected):
            raise
        if watchdog_error and not isinstance(exc, TimeoutError):
            raise TimeoutError(watchdog_error[0]) from exc
        if first_token_time is None and not isinstance(exc, TimeoutError) and "timeout" in f"{type(exc).__name__}: {exc}".lower():
            raise TimeoutError(f"no first token received after {first_token_timeout:.0f}s (gateway idle/queued)") from exc
        raise
    finally:
        stop_watchdog.set()
        printer.close()
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
    if pending and not in_think:
        answer.append(pending)
    elapsed = time.time() - start
    first_token_str = f" (first token: {first_token_time - start:.2f}s)" if first_token_time else ""
    say(agent, f"[{prov}:{model}] Response received in {elapsed:.2f}s{first_token_str}")
    return "".join(answer), "".join(thought), finish


def _classify(e: Exception) -> str:
    """busy | missing | badkey | too_large | max_tokens | rate | bad_request | other"""
    s = f"{type(e).__name__}: {e}".lower()
    code = getattr(e, "status_code", None)
    if code == 429 or "rate limit" in s or "ratelimit" in s or "quota" in s:
        return "rate"
    if code in (404, 410) or "not found" in s or "does not exist" in s or "notfound" in s or "gone" in s or "no longer exists" in s:
        return "missing"
    if code in (401, 403) or "unauthorized" in s or "invalid api key" in s:
        return "badkey"
    if code == 413 or "too large" in s or "context length" in s or "context_length" in s \
            or "maximum context" in s or "reduce the length" in s or "tokens per minute" in s:
        return "too_large"
    if "max_tokens" in s or "max_completion_tokens" in s or "maximum output" in s:
        return "max_tokens"
    if code and 500 <= code < 600 or "timeout" in s or "timed out" in s or "overloaded" in s \
            or "connection" in s or "unavailable" in s or "remoteprotocol" in s \
            or "tool choice is none" in s or "model called a tool" in s:
        return "busy"
    if code == 400 or code == 422:
        return "bad_request"
    return "other"


def _retry_after(e: Exception) -> float | None:
    text = str(e)
    try:
        h = e.response.headers.get("retry-after")  # type: ignore[attr-defined]
        if h:
            return float(h)
    except Exception:
        pass
    m = re.search(r"(?:try again in|retry in|retryDelay\W*)\s*((?:[\d.]+\s*(?:ms|h|m|s)\s*)+)", text, re.I)
    if not m:
        return None
    units = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    return sum(float(n) * units[u] for n, u in re.findall(r"([\d.]+)\s*(ms|h|m|s)", m.group(1)))


def _context_fit(e: Exception) -> int | None:
    """From provider error messages, extract the maximum allowable tokens that fit."""
    s = str(e)
    # Check for direct 'must be less than or equal to <N>'
    m_le = re.search(r"less than or equal to [`'\"]?(\d+)[`'\"]?", s)
    if m_le:
        val = int(m_le.group(1))
        return val if val >= 512 else None
    m = re.search(r"maximum context length is (\d+)", s)
    a = re.search(r"(\d+) in the messages", s) or re.search(r"messages resulted in (\d+)", s)
    if m and a:
        room = int(m.group(1)) - int(a.group(1)) - 64
        return room if room >= 2048 else None
    return None


def _log_transcript(agent: str, model: str, messages: list, reply: str, thought: str) -> None:
    if TRANSCRIPT_DIR is None:
        return
    try:
        TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
        sys_msg = next((m.get("content") for m in messages if m.get("role") == "system"), "")
        last_user = next((m.get("content") for m in reversed(messages) if m.get("role") == "user"), "")
        if not isinstance(last_user, str):
            last_user = "[multimodal]"
        log_path = TRANSCRIPT_DIR / f"{agent}.md"
        is_new = not log_path.exists() or log_path.stat().st_size == 0
        with log_path.open("a", encoding="utf-8") as f:
            if is_new and sys_msg:
                f.write(f"# Transcript: {agent.upper()}\n\n## System Prompt\n{sys_msg}\n\n## Turns\n")
            f.write(f"\n\n---------- {time.strftime('%H:%M:%S')} {model} ----------\n")
            f.write("### input (last user message)\n" + last_user[-6000:] + "\n")
            if thought:
                f.write("### thought\n" + thought[-4000:] + "\n")
            f.write("### answer\n" + reply + "\n")
    except OSError:
        pass


def _fit_messages_to_model(messages: list[dict], prov: str, model: str, output_limit: int) -> list[dict]:
    """Ensure input messages fit within this model's maximum supported context window."""
    max_input_tokens = C.max_input_tokens_for_model(prov, model)
    max_chars = int(max_input_tokens * 3.2)
    total_chars = sum(len(str(m.get("content", ""))) for m in messages)
    if total_chars <= max_chars or len(messages) <= 3:
        return messages

    msgs = [dict(m) for m in messages]
    keep_tail = 4
    # First pass: compact intermediate messages
    for i in range(2, max(2, len(msgs) - keep_tail)):
        c = msgs[i].get("content", "")
        if isinstance(c, str) and not c.startswith("[compacted]"):
            msgs[i]["content"] = "[compacted] " + c[:2000]

    # Second pass: if still exceeds budget, remove oldest intermediate messages
    while sum(len(str(m.get("content", ""))) for m in msgs) > max_chars and len(msgs) > 4:
        del msgs[2:4]
        if len(msgs) > 2:
            msgs[2]["content"] = "[earlier steps removed for context window]\n" + str(msgs[2].get("content", ""))

    return msgs


def chat(agent: str, messages: list[dict], *, max_tokens: int | None = None,
         temperature: float | None = 0.2, chain: list[tuple[str, str]] | None = None,
         allow_continuation: bool = True, task_token: str = "") -> Reply:
    """Ask `agent`'s model chain; first complete answer wins."""
    if FAKE is not None:
        STATS["calls"] += 1
        STATS["by_model"]["FAKE"] = STATS["by_model"].get("FAKE", 0) + 1
        return Reply(text=FAKE(agent, messages), model="fake")
    chain = chain or C.agent_chain(agent)
    if not chain:
        raise AllModelsFailed(f"{agent}: no model available (set API keys in .env)")
    attempts = []
    t0 = time.time()
    _refresh_demotions()
    # Models are prioritized by chain order, with timed-out / failed models moved to the end of the priority list
    order = sorted([m for m in chain if m not in _missing], key=lambda m: _demoted.get(m, 0))
    for i, (prov, model) in enumerate(order):
        if C.PROVIDERS[prov]["key_env"] in _dead_keys:
            continue
        msgs = list(messages)
        if i > 0:
            STATS["fallbacks"] += 1
            say(agent, f"switching to backup model {prov}:{model}")
            handoff = get_in_flight_state(agent, task_token=task_token)
            if handoff:
                if msgs and msgs[-1].get("role") == "user":
                    msgs[-1] = {"role": "user", "content": msgs[-1]["content"] + "\n\n" + handoff}
                else:
                    msgs.append({"role": "user", "content": handoff})
        model_max = C.max_tokens_for_model(prov, model)
        limit = _max_tokens.get((prov, model)) or (min(max_tokens, model_max) if max_tokens else model_max)
        msgs = _fit_messages_to_model(msgs, prov, model, limit)
        collected, thoughts = "", ""
        rate_tries = 0
        too_large_tries = 0
        conts = 0
        thought_loop_retries = 0
        max_thought_loop_retries = int(getattr(C, "MAX_THOUGHT_LOOP_RETRIES", 3))
        while True:
            t_req = time.time()
            try:
                say(agent, f"[{prov}:{model}] Sending request...")
                slot_sem = getattr(_thread_slot, "sem", None) or (_audit_slots if agent == "auditor" else _slots)
                with slot_sem:
                    with _lock:
                        STATS["calls"] += 1
                        STATS["by_model"][f"{prov}:{model}"] = STATS["by_model"].get(f"{prov}:{model}", 0) + 1
                    text, thought, finish = _stream_once(agent, prov, model, msgs, limit, temperature)
                collected += text
                thoughts += thought
                if finish == "length":
                    if conts < C.CONTINUATIONS and allow_continuation:
                        conts += 1
                        STATS["continuations"] += 1
                        say(agent, f"Output reached token limit; requesting concise continuation ({conts}/{C.CONTINUATIONS})")
                        continuation_prompt = (
                            "Your previous response was cut off by the output token limit. "
                            "Do NOT repeat any already emitted text or restart files from the beginning. "
                            "Directly continue and finish the open construct: if inside a FILE: block, emit the remaining code and closing fence; "
                            "if inside a tool block, complete the JSON and closing fence; then emit DONE:."
                        )
                        msgs = list(messages) + [
                            {"role": "assistant", "content": collected if collected.strip() else "[Output truncated during generation]"},
                            {"role": "user", "content": continuation_prompt}
                        ]
                        continue
                    else:
                        # Output remained truncated after max continuations:
                        # NEVER return truncated/corrupt code as a valid completion!
                        raise TimeoutError(f"output remained truncated after {conts} continuations; falling back to next model")
                if not collected.strip():
                    raise RuntimeError("empty answer")
                _log_transcript(agent, f"{prov}:{model}", messages, collected, thoughts)
                with _lock:
                    _demoted.pop((prov, model), None)
                    _demoted_at.pop((prov, model), None)
                    _demoted_turns.pop((prov, model), None)
                return Reply(text=collected.strip(), thought=thoughts, model=f"{prov}:{model}",
                             seconds=time.time() - t0, attempts=attempts)
            except _ThoughtLoopDetected as tle:
                say(agent, f"[{prov}:{model}] Autoregressive thought loop detected: line '{tle.line[:60]}' repeated {tle.count} times (every {tle.interval} lines)")
                if thought_loop_retries < max_thought_loop_retries:
                    thought_loop_retries += 1
                    say(agent, f"[{prov}:{model}] Terminating turn and resending request ({thought_loop_retries}/{max_thought_loop_retries})...")
                    time.sleep(0.5)
                    continue
                else:
                    say(agent, f"[{prov}:{model}] Thought loop persisted after {thought_loop_retries} retries; falling back to next model")
                    _demote((prov, model))
                    STATS["failures"] += 1
                    attempts.append((f"{prov}:{model}", "thought_loop", str(tle)[:200]))
                    break
            except Exception as e:  # noqa: BLE001 - every failure means: try the next model
                elapsed = time.time() - t_req
                kind = _classify(e) if not isinstance(e, (TimeoutError,)) else "busy"
                if str(e) == "empty answer":
                    kind = "busy"
                attempts.append((f"{prov}:{model}", kind, str(e)[:200]))
                if kind == "max_tokens" and limit > 2048:
                    fit = _context_fit(e)
                    limit = fit if (fit and fit < limit) else limit // 2
                    _max_tokens[(prov, model)] = limit
                    continue
                if kind == "too_large":
                    fit = _context_fit(e)
                    if fit and fit < limit:
                        limit = fit
                        continue
                    if len(msgs) > 3 and too_large_tries < 1:
                        too_large_tries += 1
                        del msgs[2:min(4, len(msgs) - 1)]
                        continue
                    _demote((prov, model))
                elif kind == "rate":
                    wait = _retry_after(e)
                    if wait is not None and wait <= C.MAX_RATE_WAIT and rate_tries < 3:
                        rate_tries += 1
                        STATS["rate_waits"] += 1
                        say(agent, f"{prov}:{model} rate limit after {elapsed:.2f}s: waiting {wait:.0f}s")
                        time.sleep(wait + 0.5)
                        continue
                    _demote((prov, model))
                elif kind == "missing":
                    _missing.add((prov, model))
                elif kind == "badkey":
                    _dead_keys.add(C.PROVIDERS[prov]["key_env"])
                elif kind in ("busy", "other"):
                    _demote((prov, model))
                else:
                    _demote((prov, model))
                STATS["failures"] += 1
                say(agent, f"{prov}:{model} failed after {elapsed:.2f}s ({kind}: {str(e)[:110]}; moved to end of priority list)")
                break
    raise AllModelsFailed(f"{agent}: every model failed: " +
                          "; ".join(f"{m} {k}" for m, k, _ in attempts))


def ask(agent: str, system: str, user: str, **kw) -> Reply:
    return chat(agent, [{"role": "system", "content": system}, {"role": "user", "content": user}], **kw)


# ---------------------------------------------------------------- vision
_vision_failures = 0
_MAX_VISION_FAILURES = 3


def describe_image(data: bytes, mime: str, prompt: str) -> str:
    """Transcribe an image with the first vision model that answers."""
    global _vision_failures
    if FAKE is not None or _vision_failures >= _MAX_VISION_FAILURES:
        return ""
    url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt},
                                             {"type": "image_url", "image_url": {"url": url}}]}]
    chain = []
    for ref in C.VISION_MODELS:
        prov, model = C._parse(ref)
        if prov in C.PROVIDERS and C.provider_key(prov):
            chain.append((prov, model))
    if not chain:
        return ""
    try:
        reply = chat("inspector", messages, chain=chain, temperature=0.0, max_tokens=None, allow_continuation=False)
        _vision_failures = 0
        return reply.text
    except AllModelsFailed:
        _vision_failures += 1
        if _vision_failures >= _MAX_VISION_FAILURES:
            say("inspector", "Vision models unavailable after 2 attempts; skipping remaining diagram images to avoid stalling")
        return ""

