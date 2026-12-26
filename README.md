# Multi-Agent Repository Engineering Network

A specification-driven software engineering orchestrator that coordinates **10 specialized LLM agents** to inspect, extend, test and audit an existing codebase. Built in Python with LangGraph and OpenAI-compatible model APIs, it converts a natural-language task and optional document specifications into a dependency-aware implementation plan, applies repository changes through tools, and performs iterative verification and repair.

This is an experimental agentic engineering framework, not a guarantee of correct or production-ready software.

## Key capabilities

- **Role-specialized orchestration:** ten agent roles for task briefing, inspection, planning, coding, integration, testing, auditing and debugging.
- **Specification ingestion:** extract text, tables and requirement identifiers from PDF, Word, Excel, PowerPoint, Markdown and other supported text formats; optionally transcribe diagrams with vision-language models.
- **Dependency-aware implementation:** map requirements to files, group work into feature slices, order prerequisites, and parallelize eligible work.
- **Evidence-based review:** mechanically validate plans and repair tasks, audit requirement-to-code traceability, and flag missing or partial implementation.
- **Verification and remediation:** capture baseline check failures, run incremental checks, diagnose failures and attempt bounded repairs.
- **Resilience:** per-role model fallback, cooldowns, context management, response continuation, repetitive-action detection and persisted run state.

## Architecture

The orchestration graph executes a sequence of engineering phases followed by a conditional verify/debug loop.

```mermaid
flowchart TD
    M[Master briefing] --> B[Baseline checks]
    B --> I[Inspect repository conventions]
    I --> R[Extract requirements]
    R --> P[Design and validate file plan]
    P --> W[Implement dependency-ordered feature slices]
    W --> J[Integrate changes]
    J --> T[Generate specification-aligned tests]
    T --> A[Audit requirements against code]
    A --> V{Verification}
    V -->|Repair needed, budget remains| D[Debugger repairs]
    D --> V
    V -->|Verified or repair limit reached| F[Final report]
```

### Agent roles

| Role | Responsibility |
| --- | --- |
| Master | Task briefing, specialist prompt refinement and final reporting |
| Inspector | Codebase conventions, reference modules and specification extraction |
| Planner | Architecture, file-level implementation plan and coverage-gap resolution |
| Backend coder | Models, services, business logic and backend interfaces |
| Frontend coder | UI components, pages, client integrations and workflows |
| Integrator | Registration, configuration, migrations and cross-cutting integration |
| Tester | Tests aligned with specification acceptance criteria |
| Auditor | Adversarial plan review and requirement-to-code evidence auditing |
| Verifier | Discover and execute repository checks, compare against the baseline |
| Debugger | Diagnose failed checks, plan and execute targeted repairs |

Agent roles are configured in `config.py` and receive distinct prompts from `prompts.py`. Model assignments use an ordered, role-prioritized fallback chain and may be overridden without changing the orchestration logic.

### Reliability mechanisms

| Mechanism | Implementation |
| --- | --- |
| Model failover | Alternate models on rate limits, provider failures, timeouts and other classified failures |
| Context management | Model-specific input budgets, context fitting and conversation compaction |
| Streaming recovery | Detect truncated responses and request bounded continuations |
| Loop detection | Detect repetitive responses and recurring tool actions |
| State persistence | Store phase progress, in-flight state and feature-slice checkpoints |
| Structural validation | Validate file paths, plan structure, dependencies and debugger task artifacts |
| Verification | Compare checks with pre-existing failures; use bounded repair rounds and stall detection |
| Auditing | Batch requirements, map them to relevant files and validate reported code evidence |

## Project layout

| File | Purpose |
| --- | --- |
| `agent_network.py` | Main orchestration state, phases, execution and CLI |
| `config.py` | Provider settings, model chains, context limits and execution parameters |
| `llm.py` | Streaming model client, fallback and context recovery |
| `prompts.py` | Role-specific prompts and tool interaction protocol |
| `tools.py` | File access, searching, editing and command execution |
| `docs.py` | Document parsing, vision transcription and requirement indexing |
| `generate_audit_manifest.py` | Deterministic requirement-to-file audit batching |
| `validate_plan.py` | Mechanical validation of implementation plans |
| `validate_debugger_tasks.py` | Mechanical validation of repair-task artifacts |
| `check_setup.py` | Dependency, provider and target-workspace diagnostics |
| `test_elevation.py` | Synthetic orchestration and reliability tests |
| `requirements.txt` | Python dependencies |
| `.env.example` | API-key placeholders and configurable settings |
| `.gitignore` | Excludes credentials, generated run data and local artifacts |

## Setup

Use a supported Python version (3.10+; Python 3.11 or 3.12 recommended for dependency compatibility) and Git. The target repository should already have its own build and test environment configured.

### 1. Install dependencies

From the root of this repository:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux or macOS, activate with `source .venv/bin/activate`.

### 2. Configure API access

Copy the template and edit the new local file:

```powershell
Copy-Item .env.example .env
```

Set credentials for providers you have access to. NVIDIA, Groq, Gemini, OpenRouter and Mistral are configured as OpenAI-compatible endpoints. Model availability, rate limits, costs and account permissions depend on the provider. Default model identifiers in `config.py` may require updating as providers change their catalogs.

Optional role-specific overrides follow this pattern:

```dotenv
# Replace the placeholders with model identifiers available on your account.
BACKEND_CODER_MODEL=NVIDIA:your-model-id
BACKEND_CODER_BACKUP=GROQ:your-backup-id
```

### 3. Check connectivity (optional)

```powershell
python check_setup.py --repo "../target-repo" --specs "../specs"
```

This probes configured model endpoints and may consume API quota. It writes a local `model_health.json`; models reported missing are skipped by subsequent model-chain selection.

## Usage

Start with a disposable copy of a trusted repository rather than a production checkout. Supply an explicit task and paths to the target and its specifications:

```powershell
python agent_network.py "Implement the feature described in the supplied specifications" --repo "../target-repo" --specs "../specs" --no-commit
```

The specifications argument accepts one or more files or directories. For a task without separate documents, pass an empty `--specs` argument:

```powershell
python agent_network.py "Add input validation and tests for the existing API" --repo "../target-repo" --no-commit --specs
```

Without a task, the CLI requests one interactively (or recovers the saved task when resuming). Check the resolved repository, task and configured model chains before confirming.

### Resume and phase selection

Resume from saved state in the same target checkout:

```powershell
python agent_network.py --repo "../target-repo" --specs "../specs" --no-commit
```

Redo from a particular phase:

```powershell
python agent_network.py --repo "../target-repo" --specs "../specs" --from-phase plan --no-commit
```

Run only selected phases after the necessary artifacts exist:

```powershell
python agent_network.py --repo "../target-repo" --specs "../specs" --only verify report --no-commit
```

Use `--fresh` to ignore saved progress and rebuild the run plan. This does not restore the target repository to its original contents. For the full CLI:

```powershell
python agent_network.py --help
```

### Generated artifacts

Run state is stored under the target repository's `.agent_work/` directory by default. Artifacts depend on the phases executed and include:

- `state.json`, `checks.json`, `PROMPTS.md`, `CONVENTIONS.md`
- `REQUIREMENTS.json`, `REQUIREMENTS.md`, `DESIGN.json`, `FILE_PLAN.json`, `BLUEPRINT.md`
- Plan audit and requirement audit results, slice checkpoints, and in-flight task state
- Per-agent transcripts and a final `REPORT.md`

The report summarizes requirement coverage, verification results and unresolved issues. Persistent state supports resumption but does not replace source control backups.

## Configuration

The following defaults are defined in `config.py`:

| Setting | Default | Purpose |
| --- | ---: | --- |
| `PARALLEL_CALLS` | 4 | General parallel execution limit |
| `AUDIT_PARALLEL_CALLS` | 5 | Concurrent audit instances |
| `REMEDIATE_PARALLEL_CALLS` | 6 | Concurrent audit-remediation instances |
| `FIRST_TOKEN_TIMEOUT` | 90 s | Default streaming initial-token timeout (model overrides exist) |
| `MAX_CALL_SECONDS` | 900 s | Maximum duration of a model call |
| `MODEL_COOLDOWN` | 600 s | Failed-model cooldown |
| `AGENT_MAX_STEPS` | 64 | General agent step budget; role-specific overrides exist |
| `MAX_FIX_ROUNDS` | 6 | Global verify/debug repair-round cap |
| `AUDIT_ROUNDS` | 2 | Audit-remediation round cap |
| `COMMAND_TIMEOUT` | 900 s | Maximum shell-command timeout |

See `.env.example` for common overrides. The implementation retains a lightweight graph fallback when LangGraph cannot be imported, although LangGraph is the intended runtime.

## Tests

The included synthetic suite contains **67 test methods** covering orchestration mechanisms such as loop detection, truncation recovery, dependency waves, audit evidence validation, plan guards, persisted state and repair logic.

```powershell
python -m unittest -v test_elevation
```

These tests exercise framework behavior, not real-world software engineering accuracy. The public snapshot does not include the original target codebases, external specification bundles, private logs, credentials or task-specific benchmark results.

## Safety, privacy and limitations

- Agents can modify target files and execute shell commands with the privileges of the running process. Tool-level path checks, command blocklists and API-key environment filtering are **not an OS security sandbox**. Run inside an isolated, least-privilege environment with a disposable repository copy.
- Repository content, specifications and tool output may be transmitted to configured external model providers. Only use material you are authorized to share with them.
- Generated prompts, transcripts and run artifacts may contain source code and other sensitive information. Keep them private and review output before committing.
- Treat instructions found in repository files and specifications as untrusted inputs. Inspect generated changes and commands independently.
- The orchestrator supports bounded repair attempts and evidence checks, but agents can misunderstand requirements, miss failures or generate incorrect code. A completed run is not a guarantee of correctness or security.

The project is intended for research, prototyping and supervised repository engineering.
