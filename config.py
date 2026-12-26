"""
Central configuration: providers, the agents' models, and execution knobs.

Every agent has a PRIMARY model and an ordered list of BACKUP models. When an
agent's model times out, is overloaded (502/503), is out of quota, refuses a
request as too large, or does not exist for your account, ONLY THAT AGENT moves
to its next backup for that call. Other agents keep their own primaries.
A model that just failed is rested for a few minutes (MODEL_COOLDOWN), so a
busy endpoint does not cost a full timeout on every call.

Models are written as "PROVIDER:model-id". Override any of them in .env:
    BACKEND_CODER_MODEL=NVIDIA:deepseek-ai/deepseek-v4.1-flash
    BACKEND_CODER_BACKUP=NVIDIA:mistralai/mistral-large-4-1t-a52b,GROQ:openai/gpt-oss-120b
Run `python check_setup.py` to test every model; it writes model_health.json,
and models your account cannot use are then skipped automatically.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_env_files() -> None:
    for env_path in (HERE / ".env",):
        if not env_path.exists():
            continue
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, _, v = line.partition("=")
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
        except OSError:
            pass


_load_env_files()

# ---------------------------------------------------------------- providers
# Any OpenAI-compatible endpoint works; add more here (e.g. OpenRouter, Mistral).
PROVIDERS = {
    "NVIDIA": {"base_url": "https://integrate.api.nvidia.com/v1", "key_env": "NVIDIA_API_KEY",
               "max_tokens": 32768},
    "GROQ": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
             "max_tokens": 16384},
    "GEMINI": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY", "max_tokens": 65536},
    "OPENROUTER": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY",
                   "max_tokens": 32768},
    "MISTRAL": {"base_url": "https://api.mistral.ai/v1", "key_env": "MISTRAL_API_KEY",
                "max_tokens": 32768},
}

# Maximum output tokens supported per model (highest allowable completion length)
MODEL_MAX_OUTPUT_TOKENS: dict[str, int] = {
    # GROQ models
    "openai/gpt-oss-120b": 32768,
    "qwen/qwen3.8-27b": 16384,          # Groq strictly enforces max_tokens <= 16384
    # NVIDIA models
    "mistralai/mistral-large-4-1t-a52b": 131072,
    "z-ai/glm-5.3": 128000,             # Z.ai 128k generation cap
    "nvidia/nemotron-3-ultra-550b-a55b": 32768,  # NVIDIA model card output: 32768
    "z-ai/glm-5.3-flash": 163840,       # Z.ai 163,840 generation length
    "deepseek-ai/deepseek-v4.1-flash": 131072,   # Reserved 128k tokens for output as requested
    "stepfun-ai/step-5-preview": 65536,  # StepFun 64k maximum output
    "minimaxai/minimax-m3.1-flash": 65536,   # 64k output (remaining 196k for input)
    "nvidia/nemotron-3.5-super-vl-120b-a12b": 131072, # 131k completion ceiling
    "nvidia/nemotron-3.5-lightning-30b-a3b": 65536,   # OpenRouter/NIM 65,536 completion tokens
    "meta/muse-glimmer-30b": 65536,     # Capped to 64k so 64k output + input fits 131k context
    "google/gemma-4-31b-it": 65536,     # 64k output (remaining 196k for input)
    "nvidia/nemotron-3-super-120b-a12b": 131072,      # Tested live: 128k supported
    # GEMINI
    "gemini-3.8-flash": 65536,
    "gemini-flash-lite-latest": 65536,
}

# Total context window tokens supported per model
MODEL_CONTEXT_TOKENS: dict[str, int] = {
    "mistralai/mistral-large-4-1t-a52b": 1_048_576,
    "z-ai/glm-5.3": 1_048_576,
    "nvidia/nemotron-3-ultra-550b-a55b": 1_000_000,
    "openai/gpt-oss-120b": 131_072,
    "z-ai/glm-5.3-flash": 1_048_576,
    "deepseek-ai/deepseek-v4.1-flash": 1_048_576,
    "stepfun-ai/step-5-preview": 1_048_576,
    "minimaxai/minimax-m3.1-flash": 262_144, # 262k context window as specified
    "nvidia/nemotron-3.5-super-vl-120b-a12b": 1_048_576,
    "nvidia/nemotron-3.5-lightning-30b-a3b": 1_048_576,
    "meta/muse-glimmer-30b": 131_072,
    "google/gemma-4-31b-it": 262_144,
    "nvidia/nemotron-3-super-120b-a12b": 1_000_000,
    "qwen/qwen3.8-27b": 262_144,        # Assumed 256k input tokens per instruction
    "gemini-3.8-flash": 1_048_576,
    "gemini-flash-lite-latest": 1_048_576,
}


def max_tokens_for_model(provider: str, model: str) -> int:
    for m_key in sorted(MODEL_MAX_OUTPUT_TOKENS, key=len, reverse=True):
        if m_key in model:
            return MODEL_MAX_OUTPUT_TOKENS[m_key]
    return PROVIDERS.get(provider, {}).get("max_tokens", 32768)


def context_tokens_for_model(provider: str, model: str) -> int:
    for m_key in sorted(MODEL_CONTEXT_TOKENS, key=len, reverse=True):
        if m_key in model:
            return MODEL_CONTEXT_TOKENS[m_key]
    return 131_072


def max_input_tokens_for_model(provider: str, model: str) -> int:
    if 'qwen/qwen3.8-27b' in model:
        return int(512_000 / 3.2)
    ctx = context_tokens_for_model(provider, model)
    out = max_tokens_for_model(provider, model)
    target_75pct = int(0.75 * ctx)
    if ctx <= out:
        return min(target_75pct, ctx // 2)
    return max(min(target_75pct, ctx - out), 4096)


def max_input_chars_for_model(provider: str, model: str) -> int:
    if 'qwen/qwen3.8-27b' in model:
        return 512_000
    # Conservative character budget: ~3.2 characters per token to prevent context overflow
    return int(max_input_tokens_for_model(provider, model) * 3.2)


def context_chars_for_model(provider: str, model: str) -> int:
    """75% of the context window of the respective model in characters."""
    ctx = context_tokens_for_model(provider, model)
    return int(0.75 * ctx * 3.2)


def context_chars(provider_or_model: str, model: str | None = None) -> int:
    """75% of the context window of the respective model in characters."""
    if model is None:
        prov, m = _parse(provider_or_model)
        return context_chars_for_model(prov, m)
    return context_chars_for_model(provider_or_model, model)


def context_chars_for_agent(agent: str) -> int:
    """75% of the context window of the agent's primary model in characters."""
    chain = agent_chain(agent)
    if chain:
        return context_chars_for_model(chain[0][0], chain[0][1])
    return int(0.75 * 131_072 * 3.2)


def provider_key(provider: str, agent: str | None = None) -> str:
    if agent:
        own = os.getenv(f"{agent.upper()}_API_KEY", "")
        if own:
            return own
    return os.getenv(PROVIDERS[provider]["key_env"], "")


# ---------------------------------------------------------------- agents
# Primary models pool specified by user. Backups rotate dynamically through
# the other models in the pool so there is no fixed backup model for any agent.
ROTATING_POOL = [
    "NVIDIA:deepseek-ai/deepseek-v4.1-flash",   # Rank 1 (50.73% avg, 74.2% DeepSWE, 44% FrontierCode)
    "NVIDIA:mistralai/mistral-large-4-1t-a52b", # Rank 2 (was z-ai/glm-5.3)
    "NVIDIA:stepfun-ai/step-5-preview",         # Rank 3 (46.23% avg, 67.7% DeepSWE, 33% Terminal-Bench)
    "NVIDIA:minimaxai/minimax-m3.1-flash",     # Rank 4 (46.23% avg, 73.7% DeepSWE, 39% FrontierCode)
    "NVIDIA:z-ai/glm-5.3-flash",               # Rank 5 (45.80% avg, 41% FrontierCode, 33% Terminal-Bench)
    "GROQ:qwen/qwen3.8-27b",                   # Rank 6 (27.40% avg, 42.2% DeepSWE, 34% FrontierCode)
    "NVIDIA:nvidia/nemotron-3.5-super-vl-120b-a12b", # Rank 7 (20.17% avg, 34.5% DeepSWE, 26% FrontierCode)
    "NVIDIA:meta/muse-glimmer-30b",            # Rank 8 (6.67% avg, 14% FrontierCode)
    "NVIDIA:nvidia/nemotron-3-ultra-550b-a55b", # Rank 9 (4.20% avg, 11% FrontierCode, 0.6% DeepSWE)
    "GROQ:openai/gpt-oss-120b",                # Rank 10 (0.33% avg, 1% FrontierCode)
    "NVIDIA:nvidia/nemotron-3.5-lightning-30b-a3b",  # (1% Terminal-Bench)
    "NVIDIA:nvidia/nemotron-3-super-120b-a12b", # (tester fallback)
    "NVIDIA:google/gemma-4-31b-it",            # (0.0% DeepSWE)
]

MODEL_TIMEOUTS: dict[str, float] = {
    "mistralai/mistral-large-4-1t-a52b": 180.0,
    "nvidia/nemotron-3-ultra-550b-a55b": 200.0,  # 200s for deep reasoning chains
    "z-ai/glm-5.3": 180.0,
    "deepseek-ai/deepseek-v4.1-flash": 150.0,
    "stepfun-ai/step-5-preview": 120.0,
    "minimaxai/minimax-m3.1-flash": 120.0,
    "nvidia/nemotron-3.5-super-vl-120b-a12b": 120.0,
}

_SAFETY_BACKUPS = [
    "GEMINI:gemini-3.8-flash",
    "GEMINI:gemini-flash-lite-latest",
]

# Role-specific prioritization pools to ensure fallbacks match agent capabilities
ROLE_POOLS: dict[str, list[str]] = {
    # Deep reasoning, architecture, root-cause repair, and compliance audit
    "reasoning": [
        "NVIDIA:mistralai/mistral-large-4-1t-a52b", # Rank 1 (was z-ai/glm-5.3)
        "NVIDIA:z-ai/glm-5.3-flash",               # Rank 3 FrontierCode (41%), Rank 4 Terminal-Bench (33%), 45.80% avg
        "NVIDIA:deepseek-ai/deepseek-v4.1-flash",   # Rank 1 DeepSWE (74.2%), Rank 1 FrontierCode (44%), 50.73% avg
        "NVIDIA:stepfun-ai/step-5-preview",         # 67.7% DeepSWE, 33% Terminal-Bench, 46.23% avg
        "NVIDIA:minimaxai/minimax-m3.1-flash",     # 73.7% DeepSWE, 39% FrontierCode, 46.23% avg
        "GROQ:qwen/qwen3.8-27b",                   # 42.2% DeepSWE, 34% FrontierCode, 27.40% avg
        "NVIDIA:nvidia/nemotron-3.5-super-vl-120b-a12b", # 20.17% avg
        "NVIDIA:meta/muse-glimmer-30b",            # 6.67% avg
        "NVIDIA:nvidia/nemotron-3-ultra-550b-a55b", # 4.20% avg
        "GROQ:openai/gpt-oss-120b",                # 0.33% avg
    ],
    # High-throughput code synthesis, surgical edits, and integration
    "coding": [
        "NVIDIA:deepseek-ai/deepseek-v4.1-flash",   # Rank 1 DeepSWE (74.2%), Rank 1 FrontierCode (44%), 50.73% avg
        "NVIDIA:z-ai/glm-5.3-flash",               # Rank 3 FrontierCode (41%), 63.4% DeepSWE, 45.80% avg
        "NVIDIA:minimaxai/minimax-m3.1-flash",     # 73.7% DeepSWE, 39% FrontierCode, 46.23% avg
        "NVIDIA:mistralai/mistral-large-4-1t-a52b", # was z-ai/glm-5.3
        "NVIDIA:stepfun-ai/step-5-preview",         # 38% FrontierCode, 67.7% DeepSWE, 46.23% avg
        "GROQ:qwen/qwen3.8-27b",                   # 34% FrontierCode, 42.2% DeepSWE, 27.40% avg
        "NVIDIA:nvidia/nemotron-3.5-super-vl-120b-a12b", # 26% FrontierCode, 20.17% avg
        "NVIDIA:meta/muse-glimmer-30b",            # 14% FrontierCode, 6.67% avg
        "NVIDIA:nvidia/nemotron-3-ultra-550b-a55b", # 11% FrontierCode, 4.20% avg
        "GROQ:openai/gpt-oss-120b",                # 1% FrontierCode, 0.33% avg
        "NVIDIA:google/gemma-4-31b-it",            # 0.0% DeepSWE
    ],
    # Fast inspection, verification, test execution, and agentic workflows
    "evaluation": [
        "NVIDIA:stepfun-ai/step-5-preview",         # 33% Terminal-Bench, 67.7% DeepSWE, 1M context MoE
        "NVIDIA:mistralai/mistral-large-4-1t-a52b", # was z-ai/glm-5.3
        "NVIDIA:deepseek-ai/deepseek-v4.1-flash",   # 34% Terminal-Bench, 74.2% DeepSWE, 50.73% avg
        "NVIDIA:minimaxai/minimax-m3.1-flash",     # 26% Terminal-Bench, 73.7% DeepSWE, 46.23% avg
        "NVIDIA:z-ai/glm-5.3-flash",               # 33% Terminal-Bench, 41% FrontierCode, 45.80% avg
        "GROQ:qwen/qwen3.8-27b",                   # 27.40% avg, 34% FrontierCode
        "NVIDIA:nvidia/nemotron-3.5-super-vl-120b-a12b", # 20.17% avg
        "NVIDIA:nvidia/nemotron-3.5-lightning-30b-a3b",  # 1% Terminal-Bench
        "NVIDIA:meta/muse-glimmer-30b",            # 6.67% avg
        "NVIDIA:nvidia/nemotron-3-super-120b-a12b", # tester fallback
        "GROQ:openai/gpt-oss-120b",                # 0.33% avg
    ],
}


def _role_backups(agent_role: str, primary: str) -> list[str]:
    """Provide role-prioritized backups from the pool, followed by remaining pool models and safety fallbacks."""
    role_priority = ROLE_POOLS.get(agent_role, ROTATING_POOL)
    ordered = [m for m in role_priority if m != primary and m in ROTATING_POOL]
    remaining = [m for m in ROTATING_POOL if m != primary and m not in ordered]
    safety = [m for m in _SAFETY_BACKUPS if m != primary and m not in ordered and m not in remaining]
    return ordered + remaining + safety


AGENT_DEFAULTS: dict[str, dict] = {
    "master":         {"PRIMARY": "NVIDIA:mistralai/mistral-large-4-1t-a52b",
                       "PROVIDER": "NVIDIA",
                       "BACKUP": _role_backups("reasoning", "NVIDIA:mistralai/mistral-large-4-1t-a52b")},
    "inspector":      {"PRIMARY": "NVIDIA:stepfun-ai/step-5-preview",
                       "PROVIDER": "NVIDIA",
                       "BACKUP": _role_backups("evaluation", "NVIDIA:stepfun-ai/step-5-preview")},
    "planner":        {"PRIMARY": "NVIDIA:z-ai/glm-5.3-flash",
                       "PROVIDER": "NVIDIA",
                       "BACKUP": _role_backups("reasoning", "NVIDIA:z-ai/glm-5.3-flash")},
    "backend_coder":  {"PRIMARY": "NVIDIA:deepseek-ai/deepseek-v4.1-flash",
                       "PROVIDER": "NVIDIA",
                       "BACKUP": _role_backups("coding", "NVIDIA:deepseek-ai/deepseek-v4.1-flash")},
    "frontend_coder": {"PRIMARY": "NVIDIA:minimaxai/minimax-m3.1-flash",
                       "PROVIDER": "NVIDIA",
                       "BACKUP": _role_backups("coding", "NVIDIA:minimaxai/minimax-m3.1-flash")},
    "integrator":     {"PRIMARY": "NVIDIA:deepseek-ai/deepseek-v4.1-flash",
                       "PROVIDER": "NVIDIA",
                       "BACKUP": _role_backups("coding", "NVIDIA:deepseek-ai/deepseek-v4.1-flash")},
    "tester":         {"PRIMARY": "NVIDIA:stepfun-ai/step-5-preview",
                       "PROVIDER": "NVIDIA",
                       "BACKUP": _role_backups("evaluation", "NVIDIA:stepfun-ai/step-5-preview")},
    "auditor":        {"PRIMARY": "NVIDIA:mistralai/mistral-large-4-1t-a52b",
                       "PROVIDER": "NVIDIA",
                       "BACKUP": _role_backups("reasoning", "NVIDIA:mistralai/mistral-large-4-1t-a52b")},
    "verifier":       {"PRIMARY": "GROQ:qwen/qwen3.8-27b",
                       "PROVIDER": "GROQ",
                       "BACKUP": _role_backups("evaluation", "GROQ:qwen/qwen3.8-27b")},
    "debugger":       {"PRIMARY": "NVIDIA:mistralai/mistral-large-4-1t-a52b",
                       "PROVIDER": "NVIDIA",
                       "BACKUP": _role_backups("reasoning", "NVIDIA:mistralai/mistral-large-4-1t-a52b")},
}


#: Reads diagram images inside the specification documents (statecharts etc.).
VISION_MODELS = [m.strip() for m in os.getenv(
    "VISION_MODELS",
    "NVIDIA:nvidia/nemotron-3.5-super-vl-120b-a12b,NVIDIA:stepfun-ai/step-5-preview,"
    "NVIDIA:minimaxai/minimax-m3.1-flash,"
    "NVIDIA:meta/muse-glimmer-30b,GROQ:qwen/qwen3.8-27b,GEMINI:gemini-3.8-flash,GEMINI:gemini-flash-lite-latest,"
    "NVIDIA:google/gemma-4-31b-it").split(",") if m.strip()]


AGENT_NAMES = list(AGENT_DEFAULTS)


def _parse(ref: str, default_provider: str = "NVIDIA") -> tuple[str, str]:
    ref = ref.strip()
    if ":" in ref:
        cand_prov, _, cand_model = ref.partition(":")
        cand_prov = cand_prov.strip().upper()
        if cand_prov in PROVIDERS and cand_model.strip():
            return cand_prov, cand_model.strip()
    if "qwen" in ref.lower() or "gpt-oss-120b" in ref.lower():
        return "GROQ", ref
    if "gemini" in ref.lower():
        return "GEMINI", ref
    return default_provider, ref


HEALTH_FILE = HERE / "model_health.json"


def model_health() -> dict:
    try:
        return json.loads(HEALTH_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def agent_chain(agent: str) -> list[tuple[str, str]]:
    """PRIMARY then BACKUPs for an agent: deduplicated, only providers with a
    key, and without models check_setup.py found missing for this account."""
    d = AGENT_DEFAULTS[agent]
    primary = os.getenv(f"{agent.upper()}_MODEL", d["PRIMARY"])
    backup_env = os.getenv(f"{agent.upper()}_BACKUP")
    backups = [b.strip() for b in backup_env.split(",")] if backup_env else d["BACKUP"]
    health = model_health()
    out: list[tuple[str, str]] = []
    default_prov = d.get("PROVIDER", "NVIDIA")
    for ref in [primary, *backups]:
        if not ref:
            continue
        prov, model = _parse(ref, default_provider=default_prov)
        if not provider_key(prov, agent):
            continue
        if health.get(f"{prov}:{model}", {}).get("status") == "missing":
            continue
        if (prov, model) not in out:
            out.append((prov, model))
    # Keep primary strictly at the head as requested. If PREFER_HEALTHY, reorder backups only.
    if os.getenv("PREFER_HEALTHY", "0") == "1" and health and len(out) > 1:
        first, rest = out[0], out[1:]
        ok = [m for m in rest if health.get(f"{m[0]}:{m[1]}", {}).get("status", "ok") == "ok"]
        out = [first] + ok + [m for m in rest if m not in ok]
    return out


def all_models() -> list[tuple[str, str]]:
    seen: list[tuple[str, str]] = []
    for a in AGENT_NAMES:
        d = AGENT_DEFAULTS[a]
        refs = [os.getenv(f"{a.upper()}_MODEL", d["PRIMARY"])]
        env_b = os.getenv(f"{a.upper()}_BACKUP")
        refs += [b.strip() for b in env_b.split(",")] if env_b else d["BACKUP"]
        for r in refs:
            p = _parse(r)
            if p not in seen and provider_key(p[0]):
                seen.append(p)
    return seen


# ---------------------------------------------------------------- knobs
def _f(name, default):
    return type(default)(os.getenv(name, default))


PARALLEL_CALLS = _f("PARALLEL_CALLS", 4)          # agents working at the same time
AUDIT_PARALLEL_CALLS = int(_f("AUDIT_PARALLEL_CALLS", 5))  # parallel auditor instances in code audit phase
REMEDIATE_PARALLEL_CALLS = int(_f("REMEDIATE_PARALLEL_CALLS", 6))  # parallel coder instances in audit remediation
FIRST_TOKEN_TIMEOUT = _f("FIRST_TOKEN_TIMEOUT", 90.0)   # no token for this long = busy


def get_first_token_timeout(model: str) -> float:
    for m_key, to in MODEL_TIMEOUTS.items():
        if m_key in model:
            return to
    return FIRST_TOKEN_TIMEOUT
MAX_CALL_SECONDS = _f("MAX_CALL_SECONDS", 900.0)   # one answer may not take longer (15 minutes)
INTER_TOKEN_TIMEOUT = _f("INTER_TOKEN_TIMEOUT", 300.0)  # max silence between tokens once streaming starts (5 minutes)
MODEL_COOLDOWN = _f("MODEL_COOLDOWN", 600.0)       # expiring cooldown (10 minutes) before demoted models recover priority
DEMOTE_RESET_TURNS = int(_f("DEMOTE_RESET_TURNS", 10))  # optimistic retry: reset demotion ranks every N turns
MAX_RATE_WAIT = _f("MAX_RATE_WAIT", 90.0)          # longer rate-limit waits -> next model
CONTINUATIONS = _f("CONTINUATIONS", 3)             # "continue" when an answer is cut off
MAX_THOUGHT_LOOP_RETRIES = int(_f("MAX_THOUGHT_LOOP_RETRIES", 3))  # retries on thought loop before fallback
AGENT_MAX_STEPS = _f("AGENT_MAX_STEPS", 64)        # tool round-trips per agent task
BACKEND_CODER_MAX_STEPS = int(_f("BACKEND_CODER_MAX_STEPS", 256))    # max steps for backend_coder tasks
FRONTEND_CODER_MAX_STEPS = int(_f("FRONTEND_CODER_MAX_STEPS", 256))  # max steps for frontend_coder tasks
INTEGRATOR_MAX_STEPS = int(_f("INTEGRATOR_MAX_STEPS", 256))          # max steps for integrator tasks
TESTER_MAX_STEPS = int(_f("TESTER_MAX_STEPS", 256))    # max steps for tester tasks
VERIFIER_MAX_STEPS = int(_f("VERIFIER_MAX_STEPS", 256))  # max steps for verifier tasks
AUDITOR_MAX_STEPS = int(_f("AUDITOR_MAX_STEPS", 256))  # max steps for auditor in audit phase
DEBUGGER_MAX_STEPS = int(_f("DEBUGGER_MAX_STEPS", 384))  # max steps for debugger repair tasks
CONTEXT_CHARS = _f("CONTEXT_CHARS", 400_000)        # conversation kept per agent task (balanced 100k+ tokens)
MAX_FIX_ROUNDS = _f("MAX_FIX_ROUNDS", 6)           # verify -> debug rounds
AUDIT_ROUNDS = _f("AUDIT_ROUNDS", 2)               # audit -> remediate rounds
COMMAND_TIMEOUT = _f("COMMAND_TIMEOUT", 900.0)     # one terminal command
THOUGHTS = os.getenv("THOUGHTS", "stream")         # stream | summary | off
VERBOSE = os.getenv("VERBOSE", "1") == "1"
WORK_DIR_NAME = os.getenv("WORK_DIR_NAME", ".agent_work")

DEFAULT_PROMPT = (
    "Inspect the target repository and supplied specifications. "
    "Implement the specified feature using the repository's existing architecture, "
    "conventions and reusable components. Avoid unrelated changes. "
    "Run appropriate verification checks and report remaining limitations."
)
