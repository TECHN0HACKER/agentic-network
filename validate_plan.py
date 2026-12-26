"""Standalone Mechanical Plan Validator.

Part of the multi-agent orchestrator package (located alongside agent_network.py).
Validates FILE_PLAN.json for JSON syntax, path traversal safety, duplicate paths, mandatory fields,
agent assignments, broken dependencies, dependency cycles, and 100% requirement ID coverage.
"""

import argparse
import json
import sys
from pathlib import Path

REQUIRED_KINDS = {
    "functional",
    "business_rule",
    "use_case",
    "workflow",
    "ui",
    "data",
    "report",
    "notification",
    "rule",
    "constraint",
    "validation",
}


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


def validate_plan(repo_root: Path | str = ".", work_dir: Path | str | None = None) -> tuple[bool, list[str]]:
    """Validate FILE_PLAN.json in work_dir against repository structure and requirements.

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

    plan_file = work / "FILE_PLAN.json"
    req_file = work / "REQUIREMENTS.json"

    # Fallback search if run from parent folder
    if not plan_file.exists():
        candidates = list(repo.glob(f"*/{getattr(work, 'name', '.agent_work')}/FILE_PLAN.json"))
        if candidates:
            plan_file = candidates[0]
            work = plan_file.parent
            req_file = work / "REQUIREMENTS.json"

    errors: list[str] = []

    if not plan_file.exists():
        return False, [f"ERROR: {plan_file} does not exist"]

    try:
        plan = json.loads(plan_file.read_text(encoding="utf-8"))
    except Exception as e:
        return False, [f"JSON SYNTAX ERROR in FILE_PLAN.json: {e}"]

    files = plan.get("files", []) if isinstance(plan, dict) else (plan if isinstance(plan, list) else None)
    if not isinstance(files, list) or not files:
        return False, ["ERROR: FILE_PLAN.json must contain a non-empty 'files' list"]

    # 1. Structural, Type & Path Traversal Validation
    planned_paths = set()
    for i, f in enumerate(files):
        if not isinstance(f, dict):
            errors.append(f"Entry {i}: file entry must be a JSON object")
            continue

        p = f.get("path") or f.get("file")
        if not p or not isinstance(p, str):
            errors.append(f"Entry {i}: missing or invalid 'path'")
            continue

        path_err = check_path_safety(p, f"entry {i}")
        if path_err:
            errors.append(path_err)

        clean_p = p.strip().lstrip("./").replace("\\", "/")
        if clean_p in planned_paths:
            errors.append(f"DUPLICATE PATH: '{clean_p}' is defined more than once in FILE_PLAN.json")
        planned_paths.add(clean_p)

        # Action validation
        action = f.get("action", "create")
        if action not in ("create", "modify"):
            errors.append(f"{clean_p}: invalid action '{action}' (must be 'create' or 'modify')")

        # Mandatory fields
        for field in ("agent", "purpose", "interface", "requirements", "depends_on"):
            if field not in f:
                errors.append(f"{clean_p}: missing mandatory field '{field}'")
        if f.get("agent") not in ("backend_coder", "frontend_coder", "integrator", "tester"):
            errors.append(f"{clean_p}: invalid agent '{f.get('agent')}'")

    # 2. Dependency Path Safety & Broken Link Verification
    adj: dict[str, list[str]] = {}
    for f in files:
        if not isinstance(f, dict):
            continue
        p = str(f.get("path") or f.get("file") or "").strip().lstrip("./").replace("\\", "/")
        deps = f.get("depends_on", [])
        if not isinstance(deps, list):
            errors.append(f"{p}: 'depends_on' must be a list")
            continue
        adj[p] = []
        for d in deps:
            dep_path_err = check_path_safety(d, f"depends_on of {p}")
            if dep_path_err:
                errors.append(dep_path_err)
                continue
            clean_d = str(d).strip().lstrip("./").replace("\\", "/")
            if clean_d not in planned_paths and not (repo / clean_d).exists():
                errors.append(f"BROKEN DEPENDENCY: {p} depends on unknown/nonexistent path '{clean_d}'")
            else:
                adj[p].append(clean_d)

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

    # 4. Requirement ID Coverage & Hallucination Check (Filtered by REQUIRED_KINDS)
    if req_file.exists():
        try:
            req_data = json.loads(req_file.read_text(encoding="utf-8"))
            raw_reqs = req_data.get("requirements", [])
            all_known_ids = {r.get("id") for r in raw_reqs if isinstance(r, dict) and r.get("id")}

            # Normative required IDs matching required_ids(run)
            normative_ids = set()
            for r in raw_reqs:
                if not isinstance(r, dict):
                    continue
                kind = str(r.get("kind", "")).lower()
                if kind in REQUIRED_KINDS or (kind == "other" and r.get("source") != "index"):
                    normative_ids.add(r["id"])

            plan_impl_ids = set()
            plan_test_ids = set()
            for f in files:
                if not isinstance(f, dict):
                    continue
                reqs = f.get("requirements", [])
                if isinstance(reqs, list):
                    for req in reqs:
                        if req not in all_known_ids:
                            errors.append(f"HALLUCINATED ID: '{req}' in {f.get('path')} does not exist in specification")
                    if f.get("agent") == "tester" or "test" in str(f.get("path", "")):
                        plan_test_ids.update(reqs)
                    else:
                        plan_impl_ids.update(reqs)

            uncovered_impl = normative_ids - plan_impl_ids
            uncovered_test = normative_ids - plan_test_ids
            if uncovered_impl:
                errors.append(f"UNCOVERED IMPLEMENTATION: {len(uncovered_impl)} normative requirement IDs not implemented (e.g. {list(uncovered_impl)[:5]})")
            if uncovered_test:
                errors.append(f"UNCOVERED TESTS: {len(uncovered_test)} normative requirement IDs not covered by tests (e.g. {list(uncovered_test)[:5]})")
        except Exception as e:
            errors.append(f"Could not verify requirement coverage: {e}")

    return len(errors) == 0, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone Mechanical Plan Validator")
    parser.add_argument("repo_pos", nargs="?", default=None, help="Repository root path (optional)")
    parser.add_argument("--repo", default=None, help="Repository root path")
    parser.add_argument("--work-dir", default=None, help="Work directory containing FILE_PLAN.json")

    args = parser.parse_args()
    repo_target = args.repo or args.repo_pos or "."
    ok, errors = validate_plan(repo_target, args.work_dir)

    if not ok:
        print(f"MECHANICAL VALIDATION FAILED ({len(errors)} errors):")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(f"SUCCESS: FILE_PLAN.json passed all mechanical checks (0 cycles, 0 broken paths).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
