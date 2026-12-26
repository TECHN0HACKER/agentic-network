"""
Pre-flight check: Python packages, API keys, and a live test of EVERY model in
every agent's chain (PRIMARY + BACKUPs), all at once.

Results are saved to model_health.json:
  ok       answered
  busy     no answer within the time limit / overloaded (kept, but tried after healthy models)
  missing  your account cannot use it (404 / not found) -> skipped automatically
  badkey   the provider refused the API key
Run it again whenever models start failing; nothing else needs editing.

  python check_setup.py                       # models + packages
  python check_setup.py --repo ../target-repo --specs ../specs
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import config as C


def check_packages() -> bool:
    print("1. Python and packages")
    ok = sys.version_info >= (3, 10)
    print(f"  [{'OK' if ok else '--'}] Python {sys.version.split()[0]} (3.10+ needed)")
    for mod, pip in (("openai", "openai"), ("httpx", "httpx"), ("langgraph", "langgraph"), ("docx", "python-docx"),
                     ("openpyxl", "openpyxl"), ("pypdf", "pypdf"), ("PIL", "pillow"), ("pptx", "python-pptx")):
        try:
            importlib.import_module(mod)
            print(f"  [OK] {pip}")
        except ImportError:
            ok = False
            print(f"  [--] {pip} missing -> pip install -r requirements.txt")
    return ok


def probe(prov: str, model: str) -> dict:
    import llm
    t0 = time.time()
    try:
        text, thought, _ = llm._stream_once("verifier", prov, model,
                                            [{"role": "user", "content": "Reply with just the word OK."}],
                                            64, 0.0)
        if not (text or thought).strip():
            return {"status": "busy", "detail": "empty answer", "seconds": round(time.time() - t0, 1)}
        return {"status": "ok", "detail": f"answered {text.strip()[:20]!r}", "seconds": round(time.time() - t0, 1)}
    except Exception as e:  # noqa: BLE001
        kind = llm._classify(e)
        status = {"missing": "missing", "badkey": "badkey", "rate": "busy", "busy": "busy"}.get(kind, "error")
        if kind == "rate" and ("quota" in str(e).lower() or "per day" in str(e).lower()):
            status = "busy"
        return {"status": status, "detail": f"{type(e).__name__}: {str(e)[:140]}", "seconds": round(time.time() - t0, 1)}


def check_models() -> dict:
    C.THOUGHTS = "off"
    print("\n2. API keys")
    for prov, info in C.PROVIDERS.items():
        print(f"  [{'OK' if C.provider_key(prov) else '--'}] {prov:<10} {info['key_env']}"
              f"{'' if C.provider_key(prov) else '  (not set: its models are skipped)'}")
    models = C.all_models()
    if not models:
        print("\n  No model can be used: configure a supported provider API key in .env")
        return {}
    print(f"\n3. Testing {len(models)} models at once (up to {C.FIRST_TOKEN_TIMEOUT:.0f}s each)...")
    with ThreadPoolExecutor(max_workers=min(16, len(models))) as ex:
        results = dict(zip([f"{p}:{m}" for p, m in models], ex.map(lambda pm: probe(*pm), models)))
    for k, r in sorted(results.items(), key=lambda kv: (kv[1]["status"] != "ok", kv[0])):
        mark = {"ok": "OK", "busy": "..", "missing": "--", "badkey": "!!", "error": "??"}[r["status"]]
        print(f"  [{mark}] {k:<58} {r['status']:<8} {r['seconds']:>5}s  {r['detail'] if r['status'] != 'ok' else ''}")
    C.HEALTH_FILE.write_text(json.dumps({k: dict(v, checked=time.strftime("%Y-%m-%d %H:%M"))
                                         for k, v in results.items()}, indent=2), encoding="utf-8")
    print(f"\n  saved to {C.HEALTH_FILE.name}: 'missing' models are skipped, 'busy' ones are tried after healthy ones")
    print("\n4. What each agent will use (first = primary)")
    for agent in C.AGENT_NAMES:
        chain = C.agent_chain(agent)
        line = " -> ".join(f"{m}({results.get(f'{p}:{m}', {}).get('status', '?')})" for p, m in chain[:4])
        healthy = sum(1 for p, m in chain if results.get(f"{p}:{m}", {}).get("status") == "ok")
        print(f"  [{'OK' if healthy else '--'}] {agent:<15} {line}{' ...' if len(chain) > 4 else ''}")
    return results


def check_paths(repo: str | None, specs: list[str] | None) -> None:
    if not repo and not specs:
        return
    print("\n5. Workspace")
    if repo:
        r = Path(repo)
        print(f"  [{'OK' if r.is_dir() else '--'}] repository: {r.resolve()}")
        if (r / ".git").exists():
            import subprocess
            st = subprocess.run(["git", "status", "--porcelain"], cwd=r, capture_output=True, text=True).stdout
            dirty = [l for l in st.splitlines() if C.WORK_DIR_NAME not in l]
            print(f"  [{'OK' if not dirty else '..'}] git working tree "
                  f"{'clean: one checkpoint commit per phase will be made' if not dirty else 'has changes: checkpoint commits are off (commit or stash first to enable them)'}")
    for s in specs or []:
        import docs
        files = docs.collect([s])
        print(f"  [{'OK' if files else '--'}] specifications: {Path(s).resolve()} ({len(files)} readable file(s))")
    vision = [m for m in C.VISION_MODELS if C.provider_key(m.split(":")[0].upper())]
    print(f"  [{'OK' if vision else '..'}] diagram images in specs: "
          f"{'read by ' + vision[0] + ' (+backups)' if vision else 'no vision model key: images are skipped'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo")
    ap.add_argument("--specs", nargs="*")
    a = ap.parse_args()
    ok = check_packages()
    if not ok:
        sys.exit(1)
    res = check_models()
    check_paths(a.repo, a.specs)
    usable = [a for a in C.AGENT_NAMES if any(res.get(f"{p}:{m}", {}).get("status") == "ok" for p, m in C.agent_chain(a))]
    print("\nReady." if len(usable) == len(C.AGENT_NAMES) else
          f"\nAgents without a working model right now: {', '.join(set(C.AGENT_NAMES) - set(usable))}. "
          "Busy models often recover in minutes; run this again later.")


if __name__ == "__main__":
    main()
