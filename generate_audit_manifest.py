#!/usr/bin/env python3
"""
generate_audit_manifest.py - Generates AUDIT_BATCH_MANIFEST.json.

Deterministically maps each audit batch of requirements (default: 10 per batch)
to the code files planned to implement any of those requirements in FILE_PLAN.json.
Uses strictly the 'requirements' field in FILE_PLAN.json documents (no regex
searching on repository source files).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_audit_manifest(
    file_plan_path: Path,
    batches: list[list[str]],
    out_manifest_path: Path,
    repo_path: Path | None = None,
) -> dict[str, Any]:
    """
    Builds a deterministic mapping from batch key to candidate implementation files
    based strictly on FILE_PLAN.json's 'requirements' field.
    """
    if not file_plan_path.exists():
        raise FileNotFoundError(f"Plan file not found: {file_plan_path}")

    raw_plan = json.loads(file_plan_path.read_text(encoding="utf-8"))
    files = raw_plan.get("files", []) if isinstance(raw_plan, dict) else []

    manifest: dict[str, Any] = {}
    for idx, batch in enumerate(batches, 1):
        batch_key = f"batch_{idx:02d}"
        want_reqs = set(batch)
        matched_files: list[str] = []

        for f in files:
            f_reqs = set(f.get("requirements", []))
            if want_reqs & f_reqs:
                p = f.get("path")
                if p:
                    matched_files.append(p)

        # Deduplicate while preserving deterministic sorted order
        unique_files = sorted(set(matched_files))
        manifest[batch_key] = {
            "batch_index": idx,
            "requirements": batch,
            "files": unique_files,
        }

    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    out_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate audit batch manifest from FILE_PLAN.json.")
    parser.add_argument("--plan", required=True, type=Path, help="Path to FILE_PLAN.json")
    parser.add_argument("--reqs", required=True, type=Path, help="Path to REQUIREMENTS.json")
    parser.add_argument("--out", required=True, type=Path, help="Path to write AUDIT_BATCH_MANIFEST.json")
    parser.add_argument("--batch-size", default=10, type=int, help="Number of requirements per batch")
    parser.add_argument("--repo", default=None, type=Path, help="Target repo path")
    args = parser.parse_args()

    raw_reqs = json.loads(args.reqs.read_text(encoding="utf-8"))
    req_items = raw_reqs.get("requirements", []) if isinstance(raw_reqs, dict) else raw_reqs
    all_ids = [r["id"] for r in req_items if isinstance(r, dict) and "id" in r]

    batches = [all_ids[i:i + args.batch_size] for i in range(0, len(all_ids), args.batch_size)]
    manifest = build_audit_manifest(args.plan, batches, args.out, repo_path=args.repo)
    print(f"Generated manifest with {len(manifest)} batches -> {args.out}")


if __name__ == "__main__":
    main()
