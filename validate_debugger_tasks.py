"""Standalone Mechanical Validator for DEBUGGER_TASKS.json.

Part of the multi-agent orchestrator package (located alongside agent_network.py).
Validates DEBUGGER_TASKS.json for JSON syntax, task structure, path traversal safety,
broken dependency links, dependency cycles, wave ordering, and same-wave file collisions.
"""

import argparse
import json
import sys
from pathlib import Path


def check_path_safety(p_str: str, label: str) -> str | None:
    """Validate that a path is relative, normalized, and cannot traverse or escape root."""
    if not isinstance(p_str, str) or not p_str.strip():
        return f"INVALID PATH: {label} is empty or not a string"
    norm = p_str.replace("\\", "/")
    if norm.startswith("/") or ":" in norm or norm.startswith("//"):
        return f"UNSAFE PATH: '{p_str}' in {label} must be a relative repository path (cannot be absolute, UNC, or drive-rooted)"
    parts = norm.split("/")
    if ".." in parts:
        return f"UNSAFE PATH: '{p_str}' in {label} cannot contain path traversal ('..')"
    return None


def validate_debugger_tasks(
    repo_root: Path | str = ".",
    work_dir: Path | str | None = None,
    slice_paths: list[str] | set[str] | None = None,
) -> tuple[bool, list[str]]:
    """Validate DEBUGGER_TASKS.json in work_dir against repository structure and wave rules.

    Returns:
        (is_valid, list_of_error_strings)
    """
    repo = Path(repo_root).resolve()
    if work_dir is not None:
        work = Path(work_dir)
        if not work.is_absolute():
            work = repo / work
    else:
        # Auto-detect work dir
        try:
            import config as C
            work_name = getattr(C, "WORK_DIR_NAME", ".agent_work")
        except Exception:
            work_name = ".agent_work"
        work = repo / work_name

    tasks_file = work / "DEBUGGER_TASKS.json"
    plan_file = work / "FILE_PLAN.json"

    # Fallback search if run from parent folder
    if not tasks_file.exists():
        candidates = list(repo.glob(f"*/{getattr(work, 'name', '.agent_work')}/DEBUGGER_TASKS.json"))
        if candidates:
            tasks_file = candidates[0]
            work = tasks_file.parent
            plan_file = work / "FILE_PLAN.json"

    errors: list[str] = []

    if not tasks_file.exists():
        return False, [f"ERROR: {tasks_file} does not exist"]

    try:
        data = json.loads(tasks_file.read_text(encoding="utf-8"))
    except Exception as e:
        return False, [f"JSON SYNTAX ERROR in DEBUGGER_TASKS.json: {e}"]

    tasks = data.get("tasks") if isinstance(data, dict) else (data if isinstance(data, list) else None)
    if not isinstance(tasks, list) or not tasks:
        return False, ["ERROR: DEBUGGER_TASKS.json must contain a non-empty 'tasks' list"]

    known_slice_paths: set[str] = set()
    if slice_paths:
        for sp in slice_paths:
            if isinstance(sp, str) and sp.strip():
                known_slice_paths.add(sp.strip().lstrip("./").replace("\\", "/"))

    if plan_file.exists():
        try:
            plan_data = json.loads(plan_file.read_text(encoding="utf-8"))
            raw_pfiles = plan_data.get("files", []) if isinstance(plan_data, dict) else (plan_data if isinstance(plan_data, list) else [])
            for pf in raw_pfiles:
                if isinstance(pf, dict) and (pf.get("path") or pf.get("file")):
                    known_slice_paths.add(str(pf.get("path") or pf.get("file")).strip().lstrip("./").replace("\\", "/"))
        except Exception:
            pass

    # 1. Structural, Duplicate ID, Target File Path Safety & Broken File Link Validation
    task_by_id: dict[str, dict] = {}
    wave_by_id: dict[str, int] = {}
    wave_file_owners: dict[tuple[int, str], list[str]] = {}

    for idx, t in enumerate(tasks, 1):
        if not isinstance(t, dict):
            errors.append(f"Task #{idx}: task entry must be a JSON object")
            continue
        raw_id = t.get("task_id")
        if not raw_id or not isinstance(raw_id, str) or not raw_id.strip():
            errors.append(f"Task #{idx}: missing or invalid 'task_id'")
            continue
        t_id = raw_id.strip()
        if t_id in task_by_id:
            errors.append(f"DUPLICATE TASK ID: '{t_id}' is defined more than once in DEBUGGER_TASKS.json")
        task_by_id[t_id] = t

        raw_wave = t.get("wave", 1)
        if not isinstance(raw_wave, int) or isinstance(raw_wave, bool) or raw_wave < 1:
            errors.append(f"{t_id}: invalid 'wave' '{raw_wave}' (must be an integer >= 1)")
            w_num = 1
        else:
            w_num = raw_wave
        wave_by_id[t_id] = w_num

        t_files = t.get("target_files")
        if not isinstance(t_files, list) or not t_files:
            errors.append(f"{t_id}: 'target_files' must be a non-empty list of file paths")
            continue

        seen_in_task = set()
        for p in t_files:
            path_err = check_path_safety(p, f"target_files of {t_id}")
            if path_err:
                errors.append(path_err)
                continue
            clean_p = str(p).strip().lstrip("./").replace("\\", "/")
            if clean_p not in known_slice_paths and not (repo / clean_p).exists():
                errors.append(f"BROKEN TARGET FILE: task '{t_id}' targets unknown/nonexistent path '{clean_p}'")
            if clean_p not in seen_in_task:
                seen_in_task.add(clean_p)
                wave_file_owners.setdefault((w_num, clean_p), []).append(t_id)

    # 2. Dependency Broken Link Verification & Wave Ordering
    adj: dict[str, list[str]] = {}
    for t_id, t in task_by_id.items():
        deps = t.get("depends_on", [])
        if deps is None:
            deps = []
        if not isinstance(deps, list):
            errors.append(f"{t_id}: 'depends_on' must be a list of task_ids")
            continue
        adj[t_id] = []
        for d in deps:
            if not isinstance(d, str) or not d.strip():
                errors.append(f"INVALID DEPENDENCY: '{d}' in depends_on of '{t_id}' must be a non-empty task_id string")
                continue
            clean_d = d.strip()
            if clean_d == t_id:
                errors.append(f"SELF DEPENDENCY: task '{t_id}' cannot depend on itself")
            elif clean_d not in task_by_id:
                errors.append(f"BROKEN DEPENDENCY: task '{t_id}' depends on unknown/nonexistent task_id '{clean_d}'")
            else:
                adj[t_id].append(clean_d)
                if wave_by_id.get(t_id, 1) <= wave_by_id.get(clean_d, 1):
                    errors.append(
                        f"WAVE ORDERING VIOLATION: task '{t_id}' (wave {wave_by_id[t_id]}) depends on '{clean_d}' "
                        f"(wave {wave_by_id[clean_d]}), so '{t_id}' must be scheduled in wave {wave_by_id[clean_d] + 1} or later"
                    )

    # 3. Dependency Cycle Detection (DFS)
    visited: dict[str, int] = {}
    cycle_path: list[str] = []

    def dfs(node: str, path: list[str]) -> bool:
        visited[node] = 1
        for neighbor in adj.get(node, []):
            if neighbor not in adj:
                continue
            if visited.get(neighbor) == 1:
                cycle_path.extend(path + [node, neighbor])
                return True
            if visited.get(neighbor, 0) == 0:
                if dfs(neighbor, path + [node]):
                    return True
        visited[node] = 2
        return False

    for node in adj:
        if visited.get(node, 0) == 0:
            if dfs(node, []):
                errors.append(f"DEPENDENCY CYCLE DETECTED: {' -> '.join(cycle_path)}")
                break

    # 4. Same-Wave Disjoint target_files Collision Check
    for (w_num, clean_p), owners in sorted(wave_file_owners.items()):
        if len(owners) > 1:
            errors.append(
                f"WAVE FILE COLLISION: file '{clean_p}' is targeted by multiple tasks in wave {w_num} ({owners}); "
                f"tasks in the same wave must have disjoint target_files"
            )

    return len(errors) == 0, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone Mechanical Validator for DEBUGGER_TASKS.json")
    parser.add_argument("repo_pos", nargs="?", default=None, help="Repository root path (optional)")
    parser.add_argument("--repo", default=None, help="Repository root path")
    parser.add_argument("--work-dir", default=None, help="Work directory containing DEBUGGER_TASKS.json")
    parser.add_argument("--slice-files", default=None, help="JSON list or comma-separated list of known slice files")

    args = parser.parse_args()
    repo_target = args.repo or args.repo_pos or "."

    slice_paths = []
    if args.slice_files:
        try:
            parsed = json.loads(args.slice_files)
            if isinstance(parsed, list):
                slice_paths = parsed
            else:
                slice_paths = [str(parsed)]
        except Exception:
            slice_paths = [s.strip() for s in args.slice_files.split(",") if s.strip()]

    ok, errors = validate_debugger_tasks(repo_target, args.work_dir, slice_paths)

    if not ok:
        print(f"MECHANICAL VALIDATION FAILED ({len(errors)} errors):")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("SUCCESS: DEBUGGER_TASKS.json passed all mechanical checks (0 cycles, 0 broken links, 0 wave collisions).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
