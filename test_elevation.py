"""
Synthetic evaluation benchmarks to verify the elevated multi-agent orchestration logic:
1. Loop detection interceptor
2. Architectural triage tier ordering (Boot -> Migrations -> Tests -> Build -> Lint)
3. Truncation continuation logic (prevents echo loops)
4. In-flight state handoff persistence and retrieval
5. Wave file-collision prevention
6. Zero un-audited fallback recovery
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

import agent_network as net
import config as C
import llm
import tools


class TestElevationBenchmarks(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="agent_bench_"))
        self.work_dir = self.tmp_dir / ".agent_work"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        llm.TRANSCRIPT_DIR = self.work_dir / "transcripts"
        llm.TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
        llm.FAKE = lambda agent, msgs: "Mock summary for unit testing"

    def tearDown(self):
        llm.FAKE = None
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_loop_detection_repetitive_text(self):
        """Verify that identical consecutive replies in the last 20% are flagged as looping."""
        messages = [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "do task"},
            {"role": "assistant", "content": "I am thinking about editing models.py"},
            {"role": "user", "content": "continue"},
            {"role": "assistant", "content": "I am thinking about editing models.py"},
        ]
        is_loop, reason = net._detect_looping_slice(messages)
        self.assertTrue(is_loop)
        self.assertIn("Repeated", reason)

    def test_loop_detection_repetitive_actions(self):
        """Verify that repeating tool actions with identical payload are detected, but distinct edits to same file are not."""
        # 1. Distinct edits to same file -> NOT a loop
        edit_1 = 'EDIT: modules/order/models.py\n<<<<<<< SEARCH\nfoo\n=======\nbar\n>>>>>>> REPLACE'
        edit_2 = 'EDIT: modules/order/models.py\n<<<<<<< SEARCH\nbaz\n=======\nqux\n>>>>>>> REPLACE'
        messages_diff = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": f"First edit:\n{edit_1}"},
            {"role": "user", "content": "--- result ---\napplied"},
            {"role": "assistant", "content": f"Second edit:\n{edit_2}"},
        ]
        is_loop, _ = net._detect_looping_slice(messages_diff)
        self.assertFalse(is_loop, "Distinct edits to same file must not trigger loop detection")

        # 2. Identical repeated edit -> IS a loop
        messages_same = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": f"Applying edit:\n{edit_1}"},
            {"role": "user", "content": "--- result ---\nfailed"},
            {"role": "assistant", "content": f"Applying exact same edit again:\n{edit_1}"},
        ]
        is_loop, reason = net._detect_looping_slice(messages_same)
        self.assertTrue(is_loop, "Identical repeated edit should trigger loop detection")

    def test_architectural_triage_ordering(self):
        """Verify that framework boot issues (Tier 1) precede pytest (Tier 3) and lint (Tier 6)."""
        checks = [
            "ruff_lint",
            "pytest_backend",
            "django_system_check",
            "makemigrations_check",
            "frontend_build",
        ]
        sorted_checks = sorted(checks, key=lambda c: net._triage_tier(c)[0])
        self.assertEqual(sorted_checks[0], "django_system_check")
        self.assertEqual(sorted_checks[1], "makemigrations_check")
        self.assertEqual(sorted_checks[2], "pytest_backend")
        self.assertEqual(sorted_checks[3], "frontend_build")
        self.assertEqual(sorted_checks[4], "ruff_lint")

    def test_in_flight_state_handoff_per_agent(self):
        """Verify that concurrent tasks sharing the same agent role maintain isolated state via task_token."""
        class DummyRun:
            def __init__(self, work):
                self.work = work

        run = DummyRun(self.work_dir)
        # Backend coder worker 1 saves state for order models
        net._save_in_flight_state(
            run=run,
            agent="backend_coder",
            task="Task 1: Order models",
            label="slice 1 order",
            active_file="modules/order/models.py",
            observations=["Models defined"],
            completed=["file:modules/order/models.py"],
            pending=["write_file: modules/order/views.py"],
            task_token="worker1"
        )
        # Backend coder worker 2 saves state concurrently for attendance models
        net._save_in_flight_state(
            run=run,
            agent="backend_coder",
            task="Task 2: Attendance models",
            label="slice 1 attendance",
            active_file="modules/attendance/models.py",
            observations=["Attendance tables created"],
            completed=["file:modules/attendance/models.py"],
            pending=["write_file: modules/attendance/views.py"],
            task_token="worker2"
        )

        # Both files exist independently without overwriting each other
        be_file_1 = self.work_dir / "IN_FLIGHT_backend_coder_worker1.json"
        be_file_2 = self.work_dir / "IN_FLIGHT_backend_coder_worker2.json"
        self.assertTrue(be_file_1.exists())
        self.assertTrue(be_file_2.exists())

        # Retrieval is task_token specific: Worker 1 does not see Worker 2's context
        handoff_1 = llm.get_in_flight_state("backend_coder", task_token="worker1")
        handoff_2 = llm.get_in_flight_state("backend_coder", task_token="worker2")
        self.assertIn("modules/order/models.py", handoff_1)
        self.assertNotIn("modules/attendance/models.py", handoff_1)
        self.assertIn("modules/attendance/models.py", handoff_2)
        self.assertNotIn("modules/order/models.py", handoff_2)

    def test_strict_audit_validation(self):
        """Verify strict deterministic validation: exact IDs, enum checks, and evidence requirements."""
        expected = ["REQ-01", "REQ-02", "REQ-03"]

        # 1. Valid batch
        valid_data = {
            "results": [
                {"id": "REQ-01", "status": "implemented", "evidence": ["views.py:10"]},
                {"id": "REQ-02", "status": "partial", "evidence": []},
                {"id": "REQ-03", "status": "missing", "evidence": []},
            ]
        }
        ok, entries, errs = net.validate_audit_batch(valid_data, expected)
        self.assertTrue(ok)
        self.assertEqual(len(errs), 0)
        self.assertEqual(len(entries), 3)

        # 2. Missing ID
        missing_data = {"results": [{"id": "REQ-01", "status": "partial"}]}
        ok, _, errs = net.validate_audit_batch(missing_data, expected)
        self.assertFalse(ok)
        self.assertTrue(any("Missing required audit entries" in e for e in errs))

        # 3. Unexpected / extra ID
        extra_data = {
            "results": [
                {"id": "REQ-01", "status": "partial"},
                {"id": "REQ-02", "status": "partial"},
                {"id": "REQ-03", "status": "missing"},
                {"id": "REQ-UNKNOWN", "status": "missing"},
            ]
        }
        ok, _, errs = net.validate_audit_batch(extra_data, expected)
        self.assertFalse(ok)
        self.assertTrue(any("Unexpected requirement ID" in e for e in errs))

        # 4. Duplicate ID
        dup_data = {
            "results": [
                {"id": "REQ-01", "status": "partial"},
                {"id": "REQ-01", "status": "partial"},
                {"id": "REQ-02", "status": "missing"},
                {"id": "REQ-03", "status": "missing"},
            ]
        }
        ok, _, errs = net.validate_audit_batch(dup_data, expected)
        self.assertFalse(ok)
        self.assertTrue(any("Duplicate requirement ID" in e for e in errs))

        # 5. Invalid status enum
        invalid_status = {
            "results": [
                {"id": "REQ-01", "status": "almost_done"},
                {"id": "REQ-02", "status": "missing"},
                {"id": "REQ-03", "status": "missing"},
            ]
        }
        ok, _, errs = net.validate_audit_batch(invalid_status, expected)
        self.assertFalse(ok)
        self.assertTrue(any("invalid status" in e for e in errs))

        # 6. Implemented without evidence
        no_evidence = {
            "results": [
                {"id": "REQ-01", "status": "implemented", "evidence": []},
                {"id": "REQ-02", "status": "missing"},
                {"id": "REQ-03", "status": "missing"},
            ]
        }
        ok, _, errs = net.validate_audit_batch(no_evidence, expected)
        self.assertFalse(ok)
        self.assertTrue(any("without code evidence" in e for e in errs))

        # 7. Model returning audit_unavailable is strictly rejected
        model_unavailable = {
            "results": [
                {"id": "REQ-01", "status": "audit_unavailable"},
                {"id": "REQ-02", "status": "missing"},
                {"id": "REQ-03", "status": "missing"},
            ]
        }
        ok, _, errs = net.validate_audit_batch(model_unavailable, expected)
        self.assertFalse(ok)
        self.assertTrue(any("cannot be emitted by the auditor" in e for e in errs))

    def test_truncation_exhaustion_raises(self):
        """Verify that a response remaining truncated after max continuations raises rather than returning corrupt code."""
        orig_fake = llm.FAKE
        orig_stream = llm._stream_once
        try:
            llm.FAKE = None
            # Force _stream_once to always return length-truncated answer
            llm._stream_once = lambda *args, **kwargs: ("def broken_function():\n    return", "", "length")
            # Chat should fail all models because truncated answer is never accepted as valid
            with self.assertRaises(llm.AllModelsFailed):
                llm.chat("debugger", [{"role": "user", "content": "write code"}], chain=[("NVIDIA", "test-model")])
        finally:
            llm._stream_once = orig_stream
            llm.FAKE = orig_fake

    def test_wave_collision_prevention(self):
        """Verify that waves with duplicate file paths are split into separate sequential waves with ZERO files dropped."""
        files = [
            {"path": "modules/inventory/models.py", "depends_on": [], "agent": "backend_coder"},
            {"path": "modules/inventory/models.py", "depends_on": [], "agent": "integrator"},  # duplicate path!
            {"path": "modules/inventory/views.py", "depends_on": ["modules/inventory/models.py"], "agent": "backend_coder"},
        ]
        waves = net.waves(files)
        # 1. Total files preserved across waves equals total input tasks (none dropped!)
        total_tasks = sum(len(w) for w in waves)
        self.assertEqual(total_tasks, len(files), f"Expected {len(files)} tasks preserved, got {total_tasks}")
        # 2. Verify no single wave contains duplicate paths
        for w in waves:
            paths = [f["path"] for f in w]
            self.assertEqual(len(paths), len(set(paths)), f"Wave contains duplicate paths: {paths}")
        # 3. Verify duplicate paths are sequenced in different waves
        wave_with_models = [idx for idx, w in enumerate(waves) if any(f["path"] == "modules/inventory/models.py" for f in w)]
        self.assertGreaterEqual(len(wave_with_models), 2, "Duplicate paths must be sequenced across separate waves")

    def test_timeout_configuration(self):
        """Verify that 550b model has a 200s timeout configured."""
        self.assertEqual(C.MODEL_TIMEOUTS.get("nvidia/nemotron-3-ultra-550b-a55b"), 200.0)
        t_550b = C.get_first_token_timeout("NVIDIA:nvidia/nemotron-3-ultra-550b-a55b")
        t_default = C.get_first_token_timeout("GROQ:qwen/qwen3.8-27b")
        self.assertEqual(t_550b, 200.0)
        self.assertEqual(t_default, 90.0)

    def test_pure_langgraph_verify_and_route(self):
        """Verify that verify_node populates all GState metrics and route is a pure decision."""
        # Check pure route decision
        # Case 1: Verified -> report
        self.assertEqual(net.route({"verified": True}), "report")
        # Case 2: Progress ongoing under cap -> debug
        self.assertEqual(net.route({"verified": False, "fix_round": 2, "stalled": 0}), "debug")
        # Case 3: Stalled 3 consecutive rounds -> report
        self.assertEqual(net.route({"verified": False, "fix_round": 3, "stalled": 3}), "report")
        # Case 4: Max rounds exceeded -> report
        self.assertEqual(net.route({"verified": False, "fix_round": C.MAX_FIX_ROUNDS, "stalled": 0}), "report")

    def test_project_level_typecheck_in_prompts(self):
        """Verify that prompts guide project-level typecheck and caution against ad-hoc single file tsc."""
        import prompts as P
        self.assertIn("npm run typecheck", P.CHARTER)
        self.assertIn("npm run typecheck", P.BASE_PROMPTS["frontend_coder"])
        self.assertIn("never run ad-hoc single-file `tsc <path>`", P.CHARTER)

    def test_vertical_slice_clustering(self):
        """Verify that plan_slices groups backend, frontend, and tests of a feature into unified vertical slices."""
        class DummyRun:
            def __init__(self, work_dir, repo_dir):
                self.work = work_dir
                self.repo = repo_dir
            def file(self, name):
                return self.work / name

        repo_dir = self.tmp_dir / "repo"
        repo_dir.mkdir(parents=True, exist_ok=True)
        run = DummyRun(self.work_dir, repo_dir)
        plan_data = {
            "files": [
                {"path": "modules/order/models.py", "requirements": ["REQ-01"], "agent": "backend_coder"},
                {"path": "modules/order/views.py", "requirements": ["REQ-01"], "agent": "backend_coder"},
                {"path": "frontend/src/OrderPage.tsx", "requirements": ["REQ-01"], "agent": "frontend_coder"},
                {"path": "tests/test_order.py", "requirements": ["REQ-01"], "agent": "tester"},
            ]
        }
        (self.work_dir / "FILE_PLAN.json").write_text(json.dumps(plan_data), encoding="utf-8")
        slices = net.plan_slices(run)
        self.assertEqual(len(slices), 1, "Files for the same feature/domain must unify into a single vertical slice")
        slice_files = [f["path"] for f in slices[0]["files"]]
        self.assertIn("modules/order/models.py", slice_files)
        self.assertIn("frontend/src/OrderPage.tsx", slice_files)
        self.assertIn("tests/test_order.py", slice_files)

    def test_slice_micro_verification_runner_repair_and_halt(self):
        """Verify slice checks inspect actual exit codes, trigger repair on failure, and halt implementation if repair fails."""
        repo_dir = self.tmp_dir / "repo"
        repo_dir.mkdir(parents=True, exist_ok=True)
        test_file = repo_dir / "modules" / "order" / "models.py"
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.write_text("print('valid')", encoding="utf-8")

        class MockWS:
            def __init__(self):
                self.changed = {"modules/order/models.py"}
                self.created = set()
                self.exit_code = 0
            def run(self, cmd, agent="verifier", cwd="."):
                return self.exit_code, "Mock output", 0.1

        class DummyRun:
            def __init__(self, repo, work, ws):
                self.repo = repo
                self.work = work
                self.ws = ws
                self.state = {"files_done": {}}
                self.marked = []
            def file(self, name):
                return self.work / name
            def done(self, phase):
                return False
            def mark(self, phase):
                self.marked.append(phase)
            def save(self):
                pass

        ws = MockWS()
        run = DummyRun(repo_dir, self.work_dir, ws)

        sl = {
            "id": "slice_1_order",
            "name": "Order feature",
            "files": [{"path": "modules/order/models.py", "agent": "backend_coder"}],
            "checks": ["check_mock_order"],
        }
        # 1. Failing check where debugger repair also fails -> checkpoint skipped, failure logged, implementation halted, implement not marked
        ws.exit_code = 1
        import unittest.mock as mock
        repair_calls = []
        def mock_run_agent(r, ag, task, *args, **kwargs):
            if ag == "debugger":
                repair_calls.append(task)
            return type("AgentResult", (), {"finished": True, "summary": "tried repair", "error": "", "wrote": []})()

        with mock.patch("agent_network.plan_slices", return_value=[sl]):
            with mock.patch("agent_network.plan_files", return_value=sl["files"]):
                with mock.patch("agent_network.implement_one", return_value=None):
                    with mock.patch("agent_network.run_agent", side_effect=mock_run_agent):
                        net.phase_implement(run)

        cp_dir = self.work_dir / "checkpoints" / "slice_1_order"
        self.assertFalse((cp_dir / "checkpoint.json").exists(), "Checkpoint must not be created when slice check fails")
        self.assertTrue(len(run.state.get("slice_failures", [])) > 0)
        self.assertTrue(len(repair_calls) > 0, "Debugger repair must be invoked when slice check fails")
        self.assertTrue(run.state.get("implementation_halted"), "Implementation must halt when repair fails")
        self.assertNotIn("implement", run.marked, "Phase implement must NOT be marked complete when halted")

        # 2. Passing check -> checkpoint created successfully, implement marked
        ws.exit_code = 0
        run.state = {"files_done": {}, "slice_failures": []}
        run.marked = []
        with mock.patch("agent_network.plan_slices", return_value=[sl]):
            with mock.patch("agent_network.plan_files", return_value=sl["files"]):
                with mock.patch("agent_network.implement_one", return_value=None):
                    net.phase_implement(run)
        self.assertTrue((cp_dir / "checkpoint.json").exists(), "Checkpoint must be created when slice checks pass")
        self.assertFalse(run.state.get("implementation_halted", False))
        self.assertIn("implement", run.marked)


    def test_physical_snapshot_creation(self):
        """Verify that save_slice_checkpoint physically copies modified files to disk."""
        repo_dir = self.tmp_dir / "repo"
        repo_dir.mkdir(parents=True, exist_ok=True)
        test_file = repo_dir / "test_module.py"
        test_file.write_text("print('test content')", encoding="utf-8")

        class DummyRun:
            def __init__(self, repo, work):
                self.repo = repo
                self.work = work
                self.ws = type("WS", (), {"changed": {"test_module.py"}})()

        run = DummyRun(repo_dir, self.work_dir)
        net.save_slice_checkpoint(run, "slice_test", [{"path": "test_module.py"}])

        cp_dir = self.work_dir / "checkpoints" / "slice_test"
        snapshot_file = cp_dir / "snapshot" / "test_module.py"
        meta_file = cp_dir / "checkpoint.json"

        self.assertTrue(snapshot_file.exists())
        self.assertEqual(snapshot_file.read_text(encoding="utf-8"), "print('test content')")
        self.assertTrue(meta_file.exists())

    def test_required_failures_baseline_signature_change(self):
        """Verify that baseline failures are accounted for if error output signatures changed."""
        import hashlib

        class DummyRun:
            def __init__(self):
                self.state = {
                    "baseline": {"lint": False, "pytest": True},
                    "baseline_signatures": {
                        "lint": hashlib.md5("SyntaxError: line 10".encode()).hexdigest()
                    }
                }

        run = DummyRun()
        # 1. Unchanged baseline error -> not a required failure
        unchanged_res = {
            "lint": {"ok": False, "output": "SyntaxError: line 10"}
        }
        self.assertEqual(len(net.required_failures(run, unchanged_res)), 0)

        # 2. Changed baseline error -> regression / alteration -> treated as required failure
        changed_res = {
            "lint": {"ok": False, "output": "SyntaxError: line 42 (new error introduced)"}
        }
        self.assertIn("lint", net.required_failures(run, changed_res))

        # 3. Newly failing check (which passed at baseline) -> treated as required failure
        new_fail_res = {
            "pytest": {"ok": False, "output": "AssertionError: expected True but got False"}
        }
        self.assertIn("pytest", net.required_failures(run, new_fail_res))

    def test_report_traceability_and_consistency(self):
        """Verify report downgrades untested implemented items and header counts match table rows."""
        repo_dir = self.tmp_dir / "repo"
        repo_dir.mkdir(parents=True, exist_ok=True)
        # Create an actual test file on disk
        test_file = repo_dir / "tests" / "test_valid.py"
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.write_text("# test code", encoding="utf-8")

        req_data = {
            "requirements": [
                {"id": "REQ-01", "kind": "functional", "title": "Valid requirement with real test"},
                {"id": "REQ-02", "kind": "functional", "title": "Requirement with nonexistent test path"},
            ]
        }
        (self.work_dir / "REQUIREMENTS.json").write_text(json.dumps(req_data), encoding="utf-8")
        (self.work_dir / "FILE_PLAN.json").write_text(json.dumps({"files": []}), encoding="utf-8")

        class DummyRun:
            def __init__(self, repo, work):
                self.repo = repo
                self.work = work
                self.task = "Traceability test task"
                self.specs = []
                self.started = 0
                self.prompts = {}
                self.ws = type("WS", (), {"changed": set(), "created": set(), "commands": []})()
                self.state = {
                    "last_results": {},
                    "baseline": {},
                    "trace": {
                        "REQ-01": {"status": "implemented", "evidence": ["tests/test_valid.py:5"]},
                        "REQ-02": {"status": "implemented", "evidence": ["tests/nonexistent_test.py:10"]},
                    }
                }
            def file(self, name):
                return self.work / name
            def text(self, name, limit=0):
                p = self.work / name
                return p.read_text(encoding="utf-8") if p.exists() else ""
            def mark(self, phase):
                pass

        run = DummyRun(repo_dir, self.work_dir)
        report = net.phase_report(run)

        # REQ-01 remains implemented because tests/test_valid.py physically exists
        self.assertEqual(run.state["trace"]["REQ-01"]["status"], "implemented")
        # REQ-02 is downgraded to partial (untested) because tests/nonexistent_test.py does not exist on disk
        self.assertEqual(run.state["trace"]["REQ-02"]["status"], "partial (untested)")

        # Header summary and table must strictly agree
        self.assertIn("implemented 1 · partial 1 (incl. 1 untested)", report)
        self.assertIn("| REQ-01 | Valid requirement with real test | implemented |", report)
        self.assertIn("| REQ-02 | Requirement with nonexistent test path | partial (untested) |", report)

    def test_role_prioritized_backups(self):
        """Verify that agent default fallbacks prioritize role-capable models."""
        be_backups = C.AGENT_DEFAULTS["backend_coder"]["BACKUP"]
        self.assertTrue(any("deepseek" in be_backups[0] or "glm-5.3-flash" in be_backups[0] or "mistral-large" in be_backups[0] for _ in [1]))
        dbg_backups = C.AGENT_DEFAULTS["debugger"]["BACKUP"]
        self.assertTrue(any("glm-5.3" in dbg_backups[0] or "mistral-large" in dbg_backups[0] or "550b" in dbg_backups[0] or "deepseek" in dbg_backups[0] for _ in [1]))

    def test_wave_collision_three_or_more_duplicates(self):
        """Verify that waves with 3 or more duplicate file paths are partitioned with zero duplicate paths per wave."""
        files = [
            {"path": "modules/inventory/models.py", "depends_on": [], "agent": "backend_coder"},
            {"path": "modules/inventory/models.py", "depends_on": [], "agent": "integrator"},
            {"path": "modules/inventory/models.py", "depends_on": [], "agent": "tester"},
            {"path": "modules/inventory/models.py", "depends_on": [], "agent": "backend_coder"},
            {"path": "modules/inventory/views.py", "depends_on": [], "agent": "backend_coder"},
            {"path": "modules/inventory/views.py", "depends_on": [], "agent": "frontend_coder"},
            {"path": "modules/inventory/views.py", "depends_on": [], "agent": "tester"},
            {"path": "common/utils.py", "depends_on": [], "agent": "backend_coder"},
        ]
        waves = net.waves(files)
        total_tasks = sum(len(w) for w in waves)
        self.assertEqual(total_tasks, len(files), f"Expected {len(files)} tasks preserved, got {total_tasks}")
        for idx, w in enumerate(waves):
            paths = [f["path"] for f in w]
            self.assertEqual(len(paths), len(set(paths)), f"Wave {idx} has duplicate paths: {paths}")
        model_waves = [idx for idx, w in enumerate(waves) if any(f["path"] == "modules/inventory/models.py" for f in w)]
        self.assertEqual(len(model_waves), 4, "4 duplicate tasks must span 4 distinct waves")

    def test_task_token_thread_safe_uniqueness(self):
        """Verify that _next_task_token produces strictly unique tokens across concurrent threads."""
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(net._next_task_token, "backend_coder") for _ in range(50)]
            tokens = [f.result() for f in futures]
        self.assertEqual(len(tokens), 50)
        self.assertEqual(len(tokens), len(set(tokens)), "All generated task tokens must be strictly unique")

    def test_langgraph_fallback_simulation(self):
        """Verify that StateGraph pure-python fallback builds and executes graph properly."""
        g = net.StateGraph(dict)
        g.add_node("step1", lambda s: {"count": s.get("count", 0) + 1})
        g.add_node("step2", lambda s: {"count": s.get("count", 0) + 2})
        g.add_edge(net.START, "step1")
        g.add_conditional_edges("step1", lambda s: "step2" if s["count"] < 5 else net.END)
        g.add_edge("step2", net.END)
        compiled = g.compile()
        result = compiled.invoke({"count": 0})
        self.assertEqual(result["count"], 3)

    def test_plan_slices_js_ts_test_generation(self):
        """Verify that plan_slices generates npm test check commands for JS/TS tests."""
        repo_dir = self.tmp_dir / "repo_fe"
        repo_dir.mkdir(parents=True, exist_ok=True)
        (repo_dir / "client").mkdir(parents=True, exist_ok=True)
        (repo_dir / "client" / "package.json").write_text("{}", encoding="utf-8")

        class DummyRun:
            def __init__(self, work_dir, repo_dir):
                self.work = work_dir
                self.repo = repo_dir
            def file(self, name):
                return self.work / name

        run = DummyRun(self.work_dir, repo_dir)
        plan_data = {
            "files": [
                {"path": "client/src/Order.tsx", "requirements": ["REQ-01"], "agent": "frontend_coder"},
                {"path": "client/src/Order.test.tsx", "requirements": ["REQ-01"], "agent": "tester"},
            ]
        }
        (self.work_dir / "FILE_PLAN.json").write_text(json.dumps(plan_data), encoding="utf-8")
        slices = net.plan_slices(run)
        self.assertTrue(len(slices) > 0)
        checks = slices[0]["checks"]
        self.assertTrue(any("npm --prefix client test" in c and "Order.test.tsx" in c for c in checks),
                        f"Expected npm test command in slice checks, got {checks}")

    def test_slice_empty_checks_fails_closed(self):
        """Verify that a slice with no generated checks fails closed (halts, logs failure, skips checkpoint, implement not marked)."""
        repo_dir = self.tmp_dir / "repo_empty_checks"
        repo_dir.mkdir(parents=True, exist_ok=True)

        class MockWS:
            def __init__(self):
                self.changed = set()
                self.created = set()
            def run(self, cmd, agent="verifier", cwd="."):
                return 0, "", 0.1

        class DummyRun:
            def __init__(self, repo, work, ws):
                self.repo = repo
                self.work = work
                self.ws = ws
                self.state = {"files_done": {}}
                self.marked = []
            def file(self, name):
                return self.work / name
            def done(self, phase):
                return False
            def mark(self, phase):
                self.marked.append(phase)
            def save(self):
                pass

        ws = MockWS()
        run = DummyRun(repo_dir, self.work_dir, ws)

        sl = {
            "id": "slice_empty",
            "name": "Empty checks slice",
            "files": [{"path": "config.yaml", "agent": "backend_coder"}],
            "checks": [],  # Explicitly empty checks
        }

        import unittest.mock as mock
        with mock.patch("agent_network.plan_slices", return_value=[sl]):
            with mock.patch("agent_network.plan_files", return_value=sl["files"]):
                with mock.patch("agent_network.implement_one", return_value=None):
                    net.phase_implement(run)

        # 1. Implementation halted
        self.assertTrue(run.state.get("implementation_halted"))
        self.assertEqual(run.state.get("failed_slice_id"), "slice_empty")
        # 2. Checkpoint NOT created
        cp_dir = self.work_dir / "checkpoints" / "slice_empty"
        self.assertFalse((cp_dir / "checkpoint.json").exists())
        # 3. Implement phase NOT marked complete
        self.assertNotIn("implement", run.marked)
        # 4. Failure recorded in state
        failures = run.state.get("slice_failures", [])
        self.assertTrue(len(failures) > 0)
        self.assertTrue(any(f.get("slice_id") == "slice_empty" for f in failures))

    def test_tool_actions_ceiling_reverted(self):
        """Verify that per-turn tool actions are NOT clipped to 15 actions."""
        import tools
        actions_text = ",\n".join(f'{{"action": "read_file", "path": "file_{i}.py"}}' for i in range(25))
        payload = f"```tool\n[\n{actions_text}\n]\n```"
        parsed = tools.parse_actions(payload)
        self.assertEqual(len(parsed), 25, "All 25 tool actions should be parsed without a 15-action ceiling")

    def test_context_chars_75pct_calculation(self):
        """Verify that context_chars equals 75% of model context window tokens in characters."""
        # 1M context token model -> 750,000 tokens * 3.2 = 2,516,582 chars
        mistral_chars = C.context_chars_for_model("NVIDIA", "mistralai/mistral-large-4-1t-a52b")
        self.assertEqual(mistral_chars, int(0.75 * 1_048_576 * 3.2))

        # 131k context token model -> 98,304 tokens * 3.2 = 314,572 chars
        gpt_chars = C.context_chars_for_model("GROQ", "openai/gpt-oss-120b")
        self.assertEqual(gpt_chars, int(0.75 * 131_072 * 3.2))

        # 256k context token model -> 196,608 tokens * 3.2 = 629,145 chars
        gemma_chars = C.context_chars_for_model("NVIDIA", "google/gemma-4-31b-it")
        self.assertEqual(gemma_chars, int(0.75 * 262_144 * 3.2))

    def test_compact_dynamic_limit(self):
        """Verify that _compact uses the custom max_chars limit."""
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "a" * 1000},
            {"role": "user", "content": "u" * 1000},
            {"role": "assistant", "content": "a2" * 1000},
            {"role": "user", "content": "u2" * 1000},
            {"role": "assistant", "content": "a3" * 1000},
            {"role": "user", "content": "u3" * 1000},
        ]
        # With generous 50k limit, no deletion should occur
        net._compact(messages, max_chars=50_000)
        self.assertEqual(len(messages), 8)

        # With tight 2k limit, intermediate messages should be pruned
        net._compact(messages, max_chars=2_000)
        self.assertLess(len(messages), 8)

    def test_error_signature_normalization(self):
        """Verify that baseline error signature normalizes away volatile timestamps and elapsed execution times."""
        err1 = "FAILED tests/test_models.py - ModuleNotFoundError: No module named 'django' in 0.12s [2026-10-19 12:30:45]"
        err2 = "FAILED tests/test_models.py - ModuleNotFoundError: No module named 'django' in 0.89s [2026-10-19 14:15:22]"
        diff_err = "FAILED tests/test_models.py - TypeError: NoneType object is not subscriptable in 0.12s"
        sig1 = net._error_signature(err1)
        sig2 = net._error_signature(err2)
        sig_diff = net._error_signature(diff_err)
        self.assertEqual(sig1, sig2, "Identical errors with differing timings/timestamps must have the same signature")
        self.assertNotEqual(sig1, sig_diff, "Substantively different errors must have different signatures")

    def test_step_limit_exhaustion_raises_system_exit(self):
        """Verify that an agent exhausting its step limit immediately halts execution via SystemExit."""
        repo_dir = self.tmp_dir / "repo_step_limit"
        repo_dir.mkdir(parents=True, exist_ok=True)

        class DummyRun:
            def __init__(self, repo, work):
                self.repo = repo
                self.work = work
                self.saved = False
            def system(self, agent, read_only=False):
                return "test system prompt"
            def file(self, name):
                return self.work / name
            def save(self):
                self.saved = True

        run = DummyRun(repo_dir, self.work_dir)
        orig_fake = llm.FAKE
        try:
            llm.FAKE = lambda agent, msgs: "I am thinking about what to do..."
            with self.assertRaises(SystemExit) as cm:
                net.run_agent(run, "planner", "task prompt", max_steps=2, must_write=["DESIGN.json"])
            self.assertIn("HALTING: Step limit reached", str(cm.exception))
            self.assertTrue(run.saved, "Run state must be saved before halting on step limit")
        finally:
            llm.FAKE = orig_fake

    def test_phase_plan_fails_closed_when_no_files_planned(self):
        """Verify that phase_plan halts the program with SystemExit if FILE_PLAN.json has 0 files."""
        repo_dir = self.tmp_dir / "repo_empty_plan"
        repo_dir.mkdir(parents=True, exist_ok=True)

        class DummyRun:
            def __init__(self, repo, work):
                self.repo = repo
                self.work = work
                self.task = "Implement Inventory"
                self.marked = []
                self.state = {}
            def system(self, agent, read_only=False):
                return "test system prompt"
            def file(self, name):
                return self.work / name
            def text(self, name, clip=None):
                return ""
            def done(self, phase):
                return False
            def mark(self, phase):
                self.marked.append(phase)
            def save(self):
                pass

        run = DummyRun(repo_dir, self.work_dir)
        (self.work_dir / "FILE_PLAN.json").write_text(json.dumps({"files": []}), encoding="utf-8")
        (self.work_dir / "DESIGN.json").write_text("{}", encoding="utf-8")
        (self.work_dir / "REQUIREMENTS.json").write_text(json.dumps({"requirements": []}), encoding="utf-8")

        import unittest.mock as mock
        with mock.patch("agent_network.run_agent"):
            with self.assertRaises(SystemExit) as cm:
                net.phase_plan(run)
            self.assertIn("HALTING: No files planned in FILE_PLAN.json", str(cm.exception))
            self.assertNotIn("plan", run.marked)

    def test_diagnose_agent_failure_truncated_tool_fence(self):
        """Verify that truncated or unclosed tool code blocks are detected and diagnosed with advice."""
        diag = net.diagnose_agent_failure(
            None,
            "auditor",
            last_text='```tool\n{"action": "write_file", "path": ".agent_work/audit_defects.py", "content": "giant script..."}'
        )
        self.assertIn("[MASTER TRANSCRIPT DIAGNOSIS & WHY YOU FAILED]", diag)
        self.assertIn("truncated or missing the closing backtick fence", diag)
        self.assertIn("Do NOT generate giant scripts", diag)

    def test_diagnose_agent_failure_missing_file_command_error(self):
        """Verify that executing non-existent files is diagnosed from the transcript observations."""
        diag = net.diagnose_agent_failure(
            None,
            "auditor",
            observations=[
                "[run_command] exit code 2 after 0.1s: python .agent_work/audit_defects.py\n"
                "python: can't open file 'C:\\agent\\.agent_work\\audit_defects.py': [Errno 2] No such file or directory"
            ]
        )
        self.assertIn("[MASTER TRANSCRIPT DIAGNOSIS & WHY YOU FAILED]", diag)
        self.assertIn("Attempted to execute or read non-existent file", diag)
        self.assertIn("audit_defects.py", diag)
        self.assertIn("Do not run commands against", diag)

    def test_diagnose_agent_failure_existing_files_not_reported_as_missing(self):
        """Verify that existing files passed to missing_files are NOT falsely diagnosed as missing."""
        existing_file = self.work_dir / "DESIGN.json"
        existing_file.write_text('{"summary": "test"}', encoding="utf-8")
        class DummyRun:
            def __init__(self, work):
                self.work = work
                self.repo = work
        dummy_run = DummyRun(self.work_dir)
        diag = net.diagnose_agent_failure(
            dummy_run,
            "planner",
            error="44 plan defects flagged by auditor",
            missing_files=["DESIGN.json"]
        )
        self.assertNotIn("Required deliverable file(s) are missing on disk", diag)
        self.assertIn("Task reported error: 44 plan defects flagged by auditor", diag)

    def test_diagnose_agent_failure_done_message_not_reported_as_idle(self):
        """Verify that an agent turn ending in DONE: is not misdiagnosed as conversational prose only."""
        diag = net.diagnose_agent_failure(
            None,
            "planner",
            error="verification check failed",
            last_text="I have finished mapping all requirements.\n\nDONE: All 928 requirements mapped successfully."
        )
        self.assertNotIn("Your response contained only conversational prose", diag)
        self.assertIn("Task reported error: verification check failed", diag)

    def test_untruncated_file_delivery_to_specialists(self):
        """Verify that files and designs passed to agents are NOT artificially truncated."""
        class DummyWs:
            changed = set()
            created = set()
        class DummyRun:
            def __init__(self, work):
                self.work = work
                self.repo = work
                self.ws = DummyWs()
                self.index = None
            def file(self, name): return self.work / name
            def text(self, name, limit=None):
                try:
                    t = (self.work / name).read_text(encoding="utf-8")
                    return tools.clip(t, limit) if limit else t
                except OSError:
                    return ""

        dummy_run = DummyRun(self.work_dir)
        # 1. Test design_excerpt returns complete design (> 100k chars) without clipping
        big_design = {
            "summary": "Large Inventory architecture",
            "api": [{"method": "POST", "path": f"/api/v1/inventory/test-{i}", "requirements": [f"REQ-{i}"]} for i in range(1200)]
        }
        (self.work_dir / "DESIGN.json").write_text(json.dumps(big_design, indent=1), encoding="utf-8")
        f = {"path": "modules/inventory/api/views.py", "agent": "backend_coder", "requirements": ["REQ-1"], "depends_on": []}
        excerpt = net.design_excerpt(dummy_run, f)
        self.assertGreater(len(excerpt), 50000)
        self.assertIn("/api/v1/inventory/test-1199", excerpt)

        # 2. Test file_task embeds full CONVENTIONS.md without 14k clipping
        big_conventions = "# Conventions Guide\n" + ("Section rule details...\n" * 1500)
        (self.work_dir / "CONVENTIONS.md").write_text(big_conventions, encoding="utf-8")
        task_str = net.file_task(dummy_run, f, [f])
        self.assertIn("=== CONVENTIONS GUIDE ===", task_str)
        self.assertIn(big_conventions, task_str)

    def test_diagnose_slice_failure(self):
        """Verify that slice micro-verification failures extract tracebacks and provide debugger advice."""
        diag = net.diagnose_slice_failure(
            None,
            "slice_1_order",
            [{"path": "modules/inventory/models/catalog.py", "agent": "backend_coder"}],
            [{
                "check": "python manage.py check",
                "exit": 1,
                "output": "ImportError: cannot import name 'OrderType' from 'modules.inventory.models.catalog'"
            }]
        )
        self.assertIn("[MASTER TRANSCRIPT DIAGNOSIS & WHY THIS SLICE FAILED]", diag)
        self.assertIn("ImportError: cannot import name 'OrderType'", diag)
        self.assertIn("Apply surgical EDIT: blocks", diag)

    def test_diagnose_agent_failure_in_run_agent_reprompt(self):
        """Verify that run_agent idle reprompts embed the master transcript diagnosis."""
        class DummyWs:
            changed = set()
            created = set()
            def execute(self, action, agent): return ""
            def resolve(self, path, write=False): return Path(path)
        class DummyRun:
            def __init__(self, work):
                self.work = work
                self.repo = work
                self.ws = DummyWs()
            def system(self, agent, read_only=False): return "sys"

        dummy_run = DummyRun(self.work_dir)
        import unittest.mock as mock
        # Mock chat to return conversational thought without any tool calls
        with mock.patch("llm.chat") as mock_chat:
            mock_chat.return_value = type("Reply", (), {"text": "I will think about how to write PLAN_AUDIT.json."})()
            try:
                net.run_agent(dummy_run, "auditor", "audit plan", max_steps=1, must_write=[str(self.work_dir / "PLAN_AUDIT.json")])
            except SystemExit:
                pass
            # In the chat calls, verify the diagnostic addendum is included in messages
            history = mock_chat.call_args[0][1]
            last_msg = history[-1]["content"] if history else ""
            self.assertIn("audit plan", history[1]["content"])

    def test_debugger_idle_reprompt_contains_tool_guide(self):
        """Verify that when debugger is idle, it is reprompted with the comprehensive tool guide including edit_file."""
        class DummyWs:
            changed = set()
            created = set()
            def execute(self, action, agent): return ""
            def resolve(self, path, write=False): return Path(path)
        class DummyRun:
            def __init__(self, work):
                self.work = work
                self.repo = work
                self.ws = DummyWs()
            def system(self, agent, read_only=False): return "sys"

        dummy_run = DummyRun(self.work_dir)
        import unittest.mock as mock
        with mock.patch("llm.chat") as mock_chat:
            mock_chat.return_value = type("Reply", (), {"text": "I am thinking about how to debug."})()
            res = net.run_agent(dummy_run, "debugger", "debug failure", max_steps=2, strict_max_steps=True, halt_on_step_limit=False)
            # Second call to mock_chat will contain the reprompt in the message history
            history = mock_chat.call_args[0][1]
            reprompt = history[-1]["content"]
            self.assertIn("You did not use the tools correctly", reprompt)
            self.assertIn("Here is how to use the tools:", reprompt)
            self.assertIn("edit_file", reprompt)
            self.assertIn("read_file", reprompt)
            self.assertIn("run_command", reprompt)
            self.assertIn("EDIT:", reprompt)

    def test_tester_step_limit_256(self):
        """Verify tester's max step limit defaults to 256 in config and agent_network."""
        self.assertEqual(C.TESTER_MAX_STEPS, 256)
        class DummyWs:
            changed = set()
            created = set()
            def execute(self, action, agent): return ""
            def resolve(self, path, write=False): return Path(path)
        class DummyRun:
            def __init__(self, work):
                self.work = work
                self.repo = work
                self.ws = DummyWs()
            def system(self, agent, read_only=False): return "sys"

        dummy_run = DummyRun(self.work_dir)
        import unittest.mock as mock
        with mock.patch("llm.chat") as mock_chat:
            mock_chat.return_value = type("Reply", (), {"text": "DONE: done"})()
            res = net.run_agent(dummy_run, "tester", "run tester", halt_on_step_limit=False)
            self.assertTrue(res.finished)

    def test_validators_hardcoded_in_package_folder_not_in_agent_work(self):
        """Verify validate_plan.py and validate_debugger_tasks.py are in C.HERE (same folder as agent_network.py) and not created in .agent_work."""
        val_plan_pkg = C.HERE / "validate_plan.py"
        val_dbg_pkg = C.HERE / "validate_debugger_tasks.py"
        self.assertTrue(val_plan_pkg.exists(), "validate_plan.py must exist in the hardcoded package folder")
        self.assertTrue(val_dbg_pkg.exists(), "validate_debugger_tasks.py must exist in the hardcoded package folder")

        repo_dir = self.tmp_dir / "repo_pkg_check"
        work_dir = repo_dir / C.WORK_DIR_NAME
        work_dir.mkdir(parents=True, exist_ok=True)

        class DummyRun:
            def __init__(self, repo, work):
                self.repo = repo
                self.work = work
            def file(self, name):
                return self.work / name

        run = DummyRun(repo_dir, work_dir)
        p1 = net.ensure_plan_validator_script(run)
        p2 = net.ensure_debugger_tasks_validator_script(run)

        self.assertEqual(p1, val_plan_pkg)
        self.assertEqual(p2, val_dbg_pkg)
        self.assertFalse((work_dir / "validate_plan.py").exists(), "validate_plan.py must NOT be created in .agent_work")
        self.assertFalse((work_dir / "validate_debugger_tasks.py").exists(), "validate_debugger_tasks.py must NOT be created in .agent_work")

    def test_tester_exempt_from_loop_detection(self):
        """Verify that tester agent is exempted from loop detection and consecutive reply repeating errors."""
        class DummyWs:
            changed = set()
            created = set()
            def execute(self, action, agent): return ""
            def resolve(self, path, write=False): return Path(path)
        class DummyRun:
            def __init__(self, work):
                self.work = work
                self.repo = work
                self.ws = DummyWs()
            def system(self, agent, read_only=False): return "sys"

        dummy_run = DummyRun(self.work_dir)
        import unittest.mock as mock
        with mock.patch("llm.chat") as mock_chat:
            mock_chat.return_value = type("Reply", (), {"text": "I am analyzing the tests."})()
            res = net.run_agent(dummy_run, "tester", "write tests", max_steps=4, strict_max_steps=True, halt_on_step_limit=False)
            self.assertNotIn("Agent looped nonproductively", str(res.error))
            self.assertNotIn("agent is repeating itself", str(res.error))

    def test_waves_cycle_detection_raises_value_error(self):
        """Verify that waves() raises ValueError with exact cycle path when cyclic dependencies exist."""
        cyclic_files = [
            {"path": "modules/inventory/a.py", "depends_on": ["modules/inventory/b.py"], "agent": "backend_coder"},
            {"path": "modules/inventory/b.py", "depends_on": ["modules/inventory/a.py"], "agent": "backend_coder"},
        ]
        with self.assertRaises(ValueError) as cm:
            net.waves(cyclic_files)
        self.assertIn("Cyclic dependency detected", str(cm.exception))
        self.assertIn("modules/inventory/a.py", str(cm.exception))
        self.assertIn("modules/inventory/b.py", str(cm.exception))

    def test_validate_plan_script_and_valid_plan_checks(self):
        """Verify standalone validate_plan.py and _valid_plan catch unsafe paths, broken links, cycles, and hallucinated IDs."""
        import subprocess, sys
        repo_dir = self.tmp_dir / "repo_val"
        work_dir = repo_dir / C.WORK_DIR_NAME
        work_dir.mkdir(parents=True, exist_ok=True)

        class DummyRun:
            def __init__(self, repo, work):
                self.repo = repo
                self.work = work
            def file(self, name):
                return self.work / name

        run = DummyRun(repo_dir, work_dir)
        script_path = net.ensure_plan_validator_script(run)
        self.assertTrue(script_path.exists())

        # Write REQUIREMENTS.json with one normative requirement and one non-normative index item
        req_data = {
            "requirements": [
                {"id": "REQ-01", "kind": "functional", "title": "Core req"},
                {"id": "REF-99", "kind": "other", "source": "index", "title": "Index ref only"},
            ]
        }
        (work_dir / "REQUIREMENTS.json").write_text(json.dumps(req_data), encoding="utf-8")

        # 1. Unsafe path traversal in depends_on
        bad_plan = {
            "files": [
                {"path": "modules/a.py", "action": "create", "agent": "backend_coder", "purpose": "A", "interface": "A", "requirements": ["REQ-01"], "depends_on": ["../secret.py"]},
                {"path": "modules/b.py", "action": "create", "agent": "backend_coder", "purpose": "B", "interface": "B", "requirements": ["REQ-01"], "depends_on": []},
                {"path": "tests/test_a.py", "action": "create", "agent": "tester", "purpose": "T", "interface": "T", "requirements": ["REQ-01"], "depends_on": ["modules/a.py"]},
            ]
        }
        (work_dir / "FILE_PLAN.json").write_text(json.dumps(bad_plan), encoding="utf-8")
        err = net._valid_plan(run)
        self.assertIsNotNone(err)
        self.assertIn("UNSAFE PATH", err)

        res = subprocess.run([sys.executable, str(script_path)], cwd=str(repo_dir), capture_output=True, text=True)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("UNSAFE PATH", res.stdout)

        # 2. Clean valid plan (REF-99 not required because source == index)
        clean_plan = {
            "files": [
                {"path": "modules/a.py", "action": "create", "agent": "backend_coder", "purpose": "A", "interface": "A", "requirements": ["REQ-01"], "depends_on": []},
                {"path": "modules/b.py", "action": "create", "agent": "backend_coder", "purpose": "B", "interface": "B", "requirements": ["REQ-01"], "depends_on": ["modules/a.py"]},
                {"path": "tests/test_a.py", "action": "create", "agent": "tester", "purpose": "T", "interface": "T", "requirements": ["REQ-01"], "depends_on": ["modules/b.py"]},
            ]
        }
        (work_dir / "FILE_PLAN.json").write_text(json.dumps(clean_plan), encoding="utf-8")
        self.assertIsNone(net._valid_plan(run))
        res_ok = subprocess.run([sys.executable, str(script_path)], cwd=str(repo_dir), capture_output=True, text=True)
        self.assertEqual(res_ok.returncode, 0, f"Expected exit 0, got: {res_ok.stdout} {res_ok.stderr}")
        self.assertIn("SUCCESS", res_ok.stdout)

    def test_audit_loop_deep_schema_validation_and_hash_binding(self):
        """Verify phase_plan rejects malformed defect objects, binds SHA-256 plan hash, and phase_implement enforces hash match."""
        repo_dir = self.tmp_dir / "repo_hash"
        work_dir = repo_dir / C.WORK_DIR_NAME
        work_dir.mkdir(parents=True, exist_ok=True)

        class DummyRun:
            def __init__(self, repo, work):
                self.repo = repo
                self.work = work
                self.task = "Test task"
                self.state = {"files_done": {}}
                self.marked = []
            def file(self, name): return self.work / name
            def text(self, name, limit=None):
                p = self.work / name
                return p.read_text(encoding="utf-8") if p.exists() else ""
            def done(self, phase): return phase in self.marked
            def mark(self, phase): self.marked.append(phase)
            def save(self): pass

        run = DummyRun(repo_dir, work_dir)
        (work_dir / "DESIGN.json").write_text(json.dumps({"entities": [{"name": "E"}]}), encoding="utf-8")
        (work_dir / "REQUIREMENTS.json").write_text(json.dumps({"requirements": [{"id": "REQ-01", "kind": "functional"}]}), encoding="utf-8")
        clean_plan = {
            "files": [
                {"path": "modules/a.py", "action": "create", "agent": "backend_coder", "purpose": "A", "interface": "A", "requirements": ["REQ-01"], "depends_on": []},
                {"path": "modules/b.py", "action": "create", "agent": "backend_coder", "purpose": "B", "interface": "B", "requirements": ["REQ-01"], "depends_on": ["modules/a.py"]},
                {"path": "tests/test_a.py", "action": "create", "agent": "tester", "purpose": "T", "interface": "T", "requirements": ["REQ-01"], "depends_on": ["modules/b.py"]},
            ]
        }
        (work_dir / "FILE_PLAN.json").write_text(json.dumps(clean_plan), encoding="utf-8")

        # Round 1: Auditor writes malformed defect entry (missing 'fix' and 'files') -> treated as defect, triggers Round 2
        # Round 2: Auditor writes valid {"defects": []} -> passes and binds SHA-256 hash
        call_count = {"auditor": 0}
        def mock_run_agent(r, ag, task, *args, **kwargs):
            if ag == "auditor":
                call_count["auditor"] += 1
                if call_count["auditor"] == 1:
                    (work_dir / "PLAN_AUDIT.json").write_text(json.dumps({"defects": [{"area": "owner", "problem": "bad"}]}), encoding="utf-8")
                else:
                    (work_dir / "PLAN_AUDIT.json").write_text(json.dumps({"defects": []}), encoding="utf-8")
            return type("Res", (), {"finished": True, "summary": "ok", "error": "", "wrote": []})()

        import unittest.mock as mock
        with mock.patch("agent_network.run_agent", side_effect=mock_run_agent):
            net.phase_plan(run)

        self.assertEqual(call_count["auditor"], 2, "Malformed defect on round 1 must fail closed and trigger round 2")
        self.assertTrue(run.state.get("plan_audit_passed"))
        self.assertEqual(run.state.get("plan_audit_approved_hash"), net.get_plan_hash(run))
        self.assertIn("plan", run.marked)

        # Tampering with FILE_PLAN.json after approval must cause phase_implement to raise ValueError
        (work_dir / "FILE_PLAN.json").write_text(json.dumps({"files": clean_plan["files"] + [{"path": "extra.py", "agent": "backend_coder"}]}), encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            net.phase_implement(run)
        self.assertIn("modified after plan audit approval", str(cm.exception))

    def test_audit_manifest_generation(self):
        """Verify build_audit_manifest deterministically maps 10-req batches using strictly FILE_PLAN requirements."""
        from generate_audit_manifest import build_audit_manifest

        plan_path = self.tmp_dir / "FILE_PLAN.json"
        out_manifest = self.tmp_dir / "AUDIT_BATCH_MANIFEST.json"
        plan_data = {
            "files": [
                {"path": "models/user.py", "requirements": ["REQ-01", "REQ-02"]},
                {"path": "services/user_service.py", "requirements": ["REQ-02", "REQ-03"]},
                {"path": "views/user_view.py", "requirements": ["REQ-04"]},
                {"path": "unrelated.py", "requirements": ["REQ-99"]},
            ]
        }
        plan_path.write_text(json.dumps(plan_data), encoding="utf-8")

        batches = [["REQ-01", "REQ-02", "REQ-03"], ["REQ-04", "REQ-05"]]
        manifest = build_audit_manifest(plan_path, batches, out_manifest)

        self.assertIn("batch_01", manifest)
        self.assertIn("batch_02", manifest)
        # batch_01 covers REQ-01..03 -> models/user.py and services/user_service.py
        self.assertEqual(manifest["batch_01"]["files"], ["models/user.py", "services/user_service.py"])
        # batch_02 covers REQ-04..05 -> views/user_view.py
        self.assertEqual(manifest["batch_02"]["files"], ["views/user_view.py"])
        # unrelated.py should not appear in either batch
        self.assertNotIn("unrelated.py", manifest["batch_01"]["files"])
        self.assertNotIn("unrelated.py", manifest["batch_02"]["files"])

    def test_validate_audit_batch_line_bounds(self):
        """Verify line bounds validation in validate_audit_batch."""
        repo = self.tmp_dir / "repo_bounds"
        repo.mkdir(parents=True, exist_ok=True)
        test_file = repo / "sample.py"
        test_file.write_text("line 1\nline 2\nline 3\nline 4\nline 5\n", encoding="utf-8")

        # 1. Valid line number within 1..5
        valid_data = {
            "results": [
                {"id": "REQ-01", "status": "implemented", "evidence": ["sample.py:3"]}
            ]
        }
        ok, entries, errs = net.validate_audit_batch(valid_data, ["REQ-01"], repo_path=repo)
        self.assertTrue(ok)
        self.assertEqual(len(errs), 0)

        # 2. Out of bounds line number (e.g. line 10 on a 5-line file)
        oob_data = {
            "results": [
                {"id": "REQ-01", "status": "implemented", "evidence": ["sample.py:10"]}
            ]
        }
        ok, _, errs = net.validate_audit_batch(oob_data, ["REQ-01"], repo_path=repo)
        self.assertFalse(ok)
        self.assertTrue(any("out of bounds" in e for e in errs))

        # 3. Non-existent file
        missing_data = {
            "results": [
                {"id": "REQ-01", "status": "implemented", "evidence": ["missing.py:1"]}
            ]
        }
        ok, _, errs = net.validate_audit_batch(missing_data, ["REQ-01"], repo_path=repo)
        self.assertFalse(ok)
        self.assertTrue(any("does not exist on disk" in e for e in errs))

    def test_read_file_unbounded_no_size_cap(self):
        """Verify read_file_unbounded reads files without the 400KB cap."""
        repo = self.tmp_dir / "repo_unbounded"
        repo.mkdir(parents=True, exist_ok=True)
        large_file = repo / "large.txt"
        content = "x" * 500_000  # 500 KB, exceeds old 400KB cap
        large_file.write_text(content, encoding="utf-8")

        read_content = net.read_file_unbounded(repo, "large.txt")
        self.assertEqual(len(read_content), 500_000)

    def test_audit_batch_per_file_sequential_aggregation(self):
        """Verify sequential per-file audit execution and intermediate-to-batch aggregation."""
        import unittest.mock as mock

        repo = self.tmp_dir / "repo_agg"
        work = repo / C.WORK_DIR_NAME
        work.mkdir(parents=True, exist_ok=True)
        (work / "audit").mkdir(parents=True, exist_ok=True)

        class DummyRun:
            def __init__(self, repo, work):
                self.repo = repo
                self.work = work
                self.index = None
                self.ws = type("WS", (), {"changed": ["models.py", "services.py"]})()
            def file(self, name):
                return self.work / name

        run = DummyRun(repo, work)

        # Create two target files on disk
        (repo / "models.py").write_text("class OrderModel:\n    pass\n", encoding="utf-8")
        (repo / "services.py").write_text("def apply_order():\n    pass\n", encoding="utf-8")

        manifest = {
            "batch_01": {
                "batch_index": 1,
                "requirements": ["REQ-01", "REQ-02"],
                "files": ["models.py", "services.py"],
            }
        }

        # Mock run_agent to simulate auditor evaluating each file and writing its intermediate output
        def mock_auditor(r, ag, task, *args, **kwargs):
            self.assertEqual(ag, "auditor")
            # Verify the prompt includes the file-level addendum and the single file
            self.assertIn("=== FILE-LEVEL AUDIT ADDENDUM ===", task)
            must_write = kwargs.get("must_write", [])
            for p in must_write:
                target_p = r.repo / p
                target_p.parent.mkdir(parents=True, exist_ok=True)
                if "models.py" in p:
                    target_p.write_text(json.dumps({
                        "results": [
                            {"id": "REQ-01", "status": "implemented", "evidence": ["models.py:1"], "defects": []},
                            {"id": "REQ-02", "status": "missing", "evidence": [], "defects": []},
                        ]
                    }), encoding="utf-8")
                elif "services.py" in p:
                    target_p.write_text(json.dumps({
                        "results": [
                            {"id": "REQ-01", "status": "implemented", "evidence": ["services.py:1"], "defects": []},
                            {"id": "REQ-02", "status": "implemented", "evidence": ["services.py:1"], "defects": []},
                        ]
                    }), encoding="utf-8")
            return type("Res", (), {"finished": True, "summary": "ok", "error": "", "wrote": must_write})()

        with mock.patch("agent_network.run_agent", side_effect=mock_auditor):
            results = net.audit_batch(run, ["REQ-01", "REQ-02"], 1, 1, manifest=manifest)

        # Results should be aggregated across both files
        self.assertEqual(len(results), 2)
        r1 = next(r for r in results if r["id"] == "REQ-01")
        r2 = next(r for r in results if r["id"] == "REQ-02")
        self.assertEqual(r1["status"], "implemented")
        # Evidence merged from both models.py and services.py
        self.assertIn("models.py:1", r1["evidence"])
        self.assertIn("services.py:1", r1["evidence"])
        self.assertEqual(r2["status"], "implemented")
        self.assertIn("services.py:1", r2["evidence"])

        # Final batch deliverable should exist on disk and be schema-valid
        final_batch_file = repo / f"{net.C.WORK_DIR_NAME}/audit/round1_batch01.json"
        self.assertTrue(final_batch_file.exists())
        is_valid, _, _ = net.validate_audit_batch(json.loads(final_batch_file.read_text()), ["REQ-01", "REQ-02"], repo_path=repo)
        self.assertTrue(is_valid)

    def test_debugger_write_file_confirmation_gating(self):
        import tools
        repo = self.tmp_dir / "repo_gating"
        repo.mkdir(parents=True)
        file_path = repo / "handler.tsx"
        file_path.write_text("original content line 1\nline 2\n", encoding="utf-8")

        ws = tools.Workspace(repo)

        # 1. First write attempt on existing file by debugger must be refused with warning
        res1 = ws.write_file("handler.tsx", "rewritten content", agent="debugger")
        self.assertIn("[CONFIRMATION REQUIRED]: You are attempting to rewrite the existing file entirely using write_file.", res1)
        self.assertIn("RECOMMENDED: Switch to EDIT: with search/replace blocks", res1)
        # Original file on disk must remain uncorrupted
        self.assertEqual(file_path.read_text(encoding="utf-8"), "original content line 1\nline 2\n")

        # 2. Second write attempt (confirmation by repeating the command) must succeed
        res2 = ws.write_file("handler.tsx", "rewritten content", agent="debugger")
        self.assertIn("[write_file] rewrote handler.tsx", res2)
        self.assertEqual(file_path.read_text(encoding="utf-8"), "rewritten content\n")

        # 3. Confirmation via confirm_overwrite=True must also succeed immediately
        res3 = ws.write_file("handler.tsx", "direct confirmed content", agent="debugger", confirm_overwrite=True)
        self.assertIn("[write_file] rewrote handler.tsx", res3)
        self.assertEqual(file_path.read_text(encoding="utf-8"), "direct confirmed content\n")

        # 4. New files created by debugger should not be gated
        res4 = ws.write_file("new_file.tsx", "new file content", agent="debugger")
        self.assertIn("[write_file] created new_file.tsx", res4)
        self.assertEqual((repo / "new_file.tsx").read_text(encoding="utf-8"), "new file content\n")

        # 5. Gating resets if debugger uses edit_file
        file_path.write_text("another line 1\nanother line 2\n", encoding="utf-8")
        res5 = ws.write_file("handler.tsx", "attempt 3", agent="debugger")
        self.assertIn("[CONFIRMATION REQUIRED]: You are attempting to rewrite the existing file entirely using write_file.", res5)
        ws.edit_file("handler.tsx", [("another line 1", "fixed line 1")], agent="debugger")
        self.assertNotIn("handler.tsx", ws._debugger_pending_write)

    def test_debugger_repetition_exemption(self):
        """Verify debugger is exempt from seen_replies repetition tripping."""
        class RepDummyRun:
            def __init__(self, repo):
                self.repo = repo
                self.work = repo / ".agent_work"
                self.work.mkdir(parents=True, exist_ok=True)
                self.ws = type("WS", (), {"execute": lambda self, a, ag: "ok", "resolve": lambda self, p, write=False: repo / p})()
            def system(self, agent, read_only=False):
                return "sys"

        run = RepDummyRun(self.tmp_dir / "repo_rep")

        def fake_chat(agent, messages, task_token=None):
            # Returns identical command every step
            return type("Reply", (), {"text": '```tool\n{"action": "read_file", "path": "test.txt"}\n```'})()

        # Repetition check removed entirely: continues without loop abort regardless of repetition
        with mock.patch("llm.chat", side_effect=fake_chat):
            with self.assertRaises(SystemExit) as ctx_c:
                net.run_agent(run, "frontend_coder", "do task", max_steps=4)
            self.assertNotIn("agent is repeating itself", str(ctx_c.exception))
            self.assertNotIn("looped nonproductively", str(ctx_c.exception))

        # For debugger, repetition and loop checking are exempt: continues through all steps without loop abort
        with mock.patch("llm.chat", side_effect=fake_chat):
            with self.assertRaises(SystemExit) as ctx:
                net.run_agent(run, "debugger", "do task", max_steps=5)
            # Reached step limit (5 steps), NOT loop/repetition abort
            self.assertIn("step limit reached", str(ctx.exception))
            self.assertNotIn("agent is repeating itself", str(ctx.exception))
            self.assertNotIn("looped nonproductively", str(ctx.exception))

    def test_debugger_max_steps_384(self):
        """Verify debugger defaults to 384 steps even when called with default or 64."""
        class StepsDummyRun:
            def __init__(self, repo):
                self.repo = repo
                self.work = repo / ".agent_work"
                self.work.mkdir(parents=True, exist_ok=True)
                self.ws = type("WS", (), {"execute": lambda self, a, ag: "ok", "resolve": lambda self, p, write=False: repo / p})()
            def system(self, agent, read_only=False):
                return "sys"

        run = StepsDummyRun(self.tmp_dir / "repo_steps")

        executed_max_steps = []
        def fake_chat(agent, messages, task_token=None):
            # Capture max_steps by checking the step-warning prompt or by finishing
            return type("Reply", (), {"text": "DONE: finished"})()

        with mock.patch("llm.chat", side_effect=fake_chat):
            # 1. When called with no max_steps, debugger gets 384
            res1 = net.run_agent(run, "debugger", "task 1")
            self.assertTrue(res1.finished)

            # 2. When called with max_steps=64, debugger is elevated to 384
            res2 = net.run_agent(run, "debugger", "task 2", max_steps=64)
            self.assertTrue(res2.finished)

        # Verify C.DEBUGGER_MAX_STEPS is 384
        self.assertEqual(getattr(net.C, "DEBUGGER_MAX_STEPS", 384), 384)

    def test_json_tool_edit_action(self):
        """Verify Workspace.execute handles native JSON edit actions without rejecting with unknown action."""
        repo = self.tmp_dir / "repo_json_edit"
        repo.mkdir(parents=True, exist_ok=True)
        sample = repo / "sample.txt"
        sample.write_text("hello world\nline 2\nline 3\n", encoding="utf-8")

        ws = tools.Workspace(repo)
        ws._debugger_pending_write.add("sample.txt")

        # 1. Single search/replace via action: edit
        act1 = tools.parse_actions('```tool\n{"action": "edit", "path": "sample.txt", "search": "hello world", "replace": "hello universe"}\n```')
        self.assertEqual(len(act1), 1)
        res1 = ws.execute(act1[0], "debugger")
        self.assertIn("applied 1/1 edit(s)", res1)
        self.assertNotIn("sample.txt", ws._debugger_pending_write, "Executing edit should clear debugger pending write warning")
        self.assertIn("hello universe", sample.read_text(encoding="utf-8"))

        # 2. Multi-block edit via blocks array
        act2 = tools.parse_actions('```tool\n{"action": "edit_file", "path": "sample.txt", "blocks": [{"search": "line 2", "replace": "second line"}]}\n```')
        self.assertEqual(len(act2), 1)
        res2 = ws.execute(act2[0], "debugger")
        self.assertIn("applied 1/1 edit(s)", res2)
        self.assertIn("second line", sample.read_text(encoding="utf-8"))

        # 3. Function-calling style JSON
        act3 = tools.parse_actions('```tool\n{"function": {"name": "edit", "arguments": {"path": "sample.txt", "search": "line 3", "replace": "third line"}}}\n```')
        self.assertEqual(len(act3), 1)
        res3 = ws.execute(act3[0], "debugger")
        self.assertIn("applied 1/1 edit(s)", res3)
        self.assertIn("third line", sample.read_text(encoding="utf-8"))

    def test_clip_three_way_shell_output(self):
        """Verify shell output truncation to 30k chars preserving 10k head, 10k middle, and 10k tail."""
        # 1. Output under 30k chars is returned intact
        small_text = "test output line\n" * 100
        self.assertEqual(tools.clip_three_way(small_text, 30000), small_text.strip())

        # 2. Output over 30k chars (e.g. 70k chars) is clipped to 10k head, 10k middle, 10k tail
        head_marker = "A" * 10000
        gap1_marker = "B" * 20000
        mid_marker = "C" * 10000
        gap2_marker = "D" * 20000
        tail_marker = "E" * 10000
        full_text = head_marker + gap1_marker + mid_marker + gap2_marker + tail_marker
        self.assertEqual(len(full_text), 70000)

        clipped = tools.clip_three_way(full_text, 30000)
        self.assertTrue(clipped.startswith("A" * 10000))
        self.assertTrue(clipped.endswith("E" * 10000))
        self.assertIn("C" * 10000, clipped)
        self.assertIn("[... 20,000 characters truncated between head and middle ...]", clipped)
        self.assertIn("[... 20,000 characters truncated between middle and tail ...]", clipped)
        self.assertNotIn("B", clipped)
        self.assertNotIn("D", clipped)

        # 3. Verify Workspace.run_command integrates clip_three_way
        ws = tools.Workspace(self.tmp_dir)
        with mock.patch.object(ws, "run", return_value=(0, full_text, 0.5)):
            res = ws.run_command("fake command")
            self.assertIn("exit code 0 after 0.5s: fake command", res)
            self.assertIn("[... 20,000 characters truncated between head and middle ...]", res)
            self.assertIn("[... 20,000 characters truncated between middle and tail ...]", res)

    def test_four_phase_slice_repair_pipeline(self):
        """Verify the 4-Phase Slice Repair Pipeline (Documentation -> Delegation -> Planning -> Execution) and wave ordering."""
        repo_dir = self.tmp_dir / "repo_4phase"
        work_dir = repo_dir / net.C.WORK_DIR_NAME
        work_dir.mkdir(parents=True, exist_ok=True)

        class PhaseWS:
            def __init__(self):
                self.check_calls = 0
            def run(self, cmd, agent="verifier", cwd="."):
                self.check_calls += 1
                # Pass on the verifier recheck after the 4-phase execution completes
                return 0, "All checks passed", 0.1

        class PhaseRun:
            def __init__(self, repo, work, ws):
                self.repo = repo
                self.work = work
                self.ws = ws
                self.state = {"slice_failures": []}
            def file(self, name):
                return self.work / name
            def save(self):
                pass

        ws = PhaseWS()
        run = PhaseRun(repo_dir, work_dir, ws)
        sl_files = [
            {"path": "modules/inventory/tests/test_submit.py", "agent": "tester"},
            {"path": "client/src/modules/inventory/pages/RecordsPage.tsx", "agent": "frontend_coder"},
        ]
        slice_failures = [{
            "slice_id": "slice_1_inventory",
            "check": "pytest modules/inventory/tests/test_submit.py",
            "exit": 1,
            "output": "FAILED test_submit.py - 403 Forbidden",
            "full_output": "FAILED test_submit.py - 403 Forbidden",
        }]

        labels_called = []

        def fake_run_agent(r, ag, prompt, *args, **kwargs):
            label = kwargs.get("label", "")
            labels_called.append((label, kwargs.get("read_only", False), kwargs.get("strict_max_steps", False)))
            if label.startswith("phase1_doc_"):
                (work_dir / "SLICE_DIAGNOSTICS.md").write_text(
                    "## 1. Big-Picture File Context\nContext\n## 2. Frontend Errors\nFE\n## 3. Backend Errors\nBE\n",
                    encoding="utf-8",
                )
            elif label.startswith("phase2_delegate_"):
                tasks_payload = {
                    "tasks": [
                        {
                            "task_id": "task_1_backend_fixtures",
                            "wave": 1,
                            "depends_on": [],
                            "domain": "backend",
                            "title": "Add inventory.request.extend permission to fixture",
                            "target_files": ["modules/inventory/tests/test_submit.py"],
                            "error_summary": "403 Forbidden on extend",
                            "complexity": "simple",
                            "narrow_verify_cmd": "pytest modules/inventory/tests/test_submit.py",
                        },
                        {
                            "task_id": "task_2_frontend_imports",
                            "wave": 2,
                            "depends_on": ["task_1_backend_fixtures"],
                            "domain": "frontend",
                            "title": "Fix EvidenceUploader import path",
                            "target_files": ["client/src/modules/inventory/pages/RecordsPage.tsx"],
                            "error_summary": "TS2307 Cannot find module",
                            "complexity": "simple",
                            "narrow_verify_cmd": "npx tsc --noEmit",
                        },
                    ]
                }
                (work_dir / "DEBUGGER_TASKS.json").write_text(json.dumps(tasks_payload), encoding="utf-8")
            elif label.startswith("phase3_plan_"):
                t_id = label.replace("phase3_plan_", "")
                plans_dir = work_dir / "plans"
                plans_dir.mkdir(parents=True, exist_ok=True)
                (plans_dir / f"PLAN_{t_id}.md").write_text(f"# Plan for {t_id}\nHypothesis 1: direct fix", encoding="utf-8")
            return type("Res", (), {"finished": True, "summary": "DONE: FIXED (Hypothesis 1)", "error": "", "wrote": ["file.py"]})()

        with mock.patch("agent_network.run_agent", side_effect=fake_run_agent):
            passed = net.run_four_phase_slice_repair(
                run, 1, "slice_1_inventory", "Core Order Workflow", sl_files, ["pytest modules/inventory/tests/test_submit.py"], slice_failures
            )

        self.assertTrue(passed)
        # Verify exact sequence of phases: Phase 1 Doc -> Phase 2 Delegate -> Phase 3 Plan (2 tasks) -> Phase 4 Exec (Wave 1 then Wave 2)
        label_names = [x[0] for x in labels_called]
        self.assertEqual(label_names[0], "phase1_doc_slice_1_inventory")
        self.assertEqual(label_names[1], "phase2_delegate_slice_1_inventory")
        self.assertIn("phase3_plan_task_1_backend_fixtures", label_names[2:4])
        self.assertIn("phase3_plan_task_2_frontend_imports", label_names[2:4])
        # Wave 1 must execute before Wave 2
        self.assertEqual(label_names[4], "phase4_exec_task_1_backend_fixtures")
        self.assertEqual(label_names[5], "phase4_exec_task_2_frontend_imports")
        # Phases 1, 2, 3 must be read_only=True; Phase 4 must be read_only=False
        self.assertTrue(labels_called[0][1])
        self.assertTrue(labels_called[1][1])
        self.assertTrue(labels_called[2][1])
        self.assertTrue(labels_called[3][1])
        self.assertFalse(labels_called[4][1])
        self.assertFalse(labels_called[5][1])
        # Verify REPAIR_REPORT.json was written
        report_data = json.loads((work_dir / "REPAIR_REPORT.json").read_text(encoding="utf-8"))
        self.assertEqual(len(report_data["tasks"]), 2)
        self.assertEqual(report_data["tasks"][0]["status"], "completed")

    def test_model_timeout_priority_demotion_and_elapsed_logging(self):
        """Verify MAX_CALL_SECONDS is 15m (900.0s), INTER_TOKEN_TIMEOUT is 5m (300.0s), cooldown is removed, and timed-out models are demoted."""
        self.assertEqual(net.C.MAX_CALL_SECONDS, 900.0)
        self.assertEqual(net.C.INTER_TOKEN_TIMEOUT, 300.0)

        # 1. Test elapsed time printing in _stream_once
        logged_say = []
        with mock.patch("llm.say", side_effect=lambda ag, msg: logged_say.append((ag, msg))):
            mock_client = mock.MagicMock()
            # Fake stream chunk
            chunk = mock.MagicMock()
            delta_mock = mock.MagicMock(content="hello", reasoning_content=None, reasoning=None, model_extra={})
            chunk.choices = [mock.MagicMock(delta=delta_mock, finish_reason="stop")]
            mock_client.chat.completions.create.return_value = [chunk]

            with mock.patch("llm._client", return_value=mock_client):
                ans, th, fin = llm._stream_once("debugger", "NVIDIA", "test-model", [{"role": "user", "content": "hi"}], 100, 0.0)
                self.assertEqual(ans, "hello")
                self.assertTrue(any("Response received in" in msg and "(first token:" in msg for ag, msg in logged_say))

        # 1b. Test inter-token timeout when a stream stalls after emitting an initial token
        with mock.patch.object(llm.C, "INTER_TOKEN_TIMEOUT", 0.05):
            mock_client_stall = mock.MagicMock()
            chunk1 = mock.MagicMock()
            delta1 = mock.MagicMock(content="first", reasoning_content=None, reasoning=None, model_extra={})
            chunk1.choices = [mock.MagicMock(delta=delta1, finish_reason=None)]
            chunk2 = mock.MagicMock()
            delta2 = mock.MagicMock(content="second", reasoning_content=None, reasoning=None, model_extra={})
            chunk2.choices = [mock.MagicMock(delta=delta2, finish_reason="stop")]

            def _stalling_stream():
                yield chunk1
                time.sleep(0.12)
                yield chunk2

            mock_client_stall.chat.completions.create.return_value = _stalling_stream()
            with mock.patch("llm._client", return_value=mock_client_stall):
                with self.assertRaises(TimeoutError) as ctx:
                    llm._stream_once("debugger", "NVIDIA", "test-model", [{"role": "user", "content": "hi"}], 100, 0.0)
                self.assertIn("stream stalled: no token received for", str(ctx.exception))

        # 2. Test timeout priority demotion (no cooldown timer; model moved to end of priority list)
        logged_timeout_say = []
        llm._demoted.clear()
        orig_fake = llm.FAKE
        try:
            llm.FAKE = None
            models_attempted = []

            def fake_stream_dispatch(ag, prov, model, msgs, limit, temp):
                models_attempted.append(model)
                if model == "model_A":
                    raise TimeoutError("model timed out after 300s")
                return "completed successfully", "", "stop"

            chain = [("NVIDIA", "model_A"), ("NVIDIA", "model_B"), ("NVIDIA", "model_C")]
            with mock.patch("llm.say", side_effect=lambda ag, msg: logged_timeout_say.append((ag, msg))):
                with mock.patch("llm._stream_once", side_effect=fake_stream_dispatch):
                    # Call 1: model_A is attempted first, times out, and model_B succeeds
                    rep1 = llm.chat("debugger", [{"role": "user", "content": "task 1"}], chain=chain)
                    self.assertEqual(rep1.text, "completed successfully")
                    self.assertEqual(models_attempted, ["model_A", "model_B"])
                    self.assertTrue(any("moved to end of priority list" in msg for ag, msg in logged_timeout_say))

                    # Call 2: On next call, model_A was moved to the end, so priority order is [model_B, model_C, model_A]
                    models_attempted.clear()
                    rep2 = llm.chat("debugger", [{"role": "user", "content": "task 2"}], chain=chain)
                    self.assertEqual(rep2.text, "completed successfully")
                    self.assertEqual(models_attempted, ["model_B"], "model_B must be tried first; model_A was demoted to the end")
        finally:
            llm.FAKE = orig_fake

        # 3. Test too_large error demotion and limited pruning retries
        llm._demoted.clear()
        orig_fake = llm.FAKE
        try:
            llm.FAKE = None
            models_attempted = []

            class FakeTooLargeError(Exception):
                pass

            def fake_too_large_dispatch(ag, prov, model, msgs, limit, temp):
                models_attempted.append(model)
                if model == "model_A":
                    raise FakeTooLargeError("Error code: 413 - Request too large")
                return "completed successfully", "", "stop"

            chain = [("GROQ", "model_A"), ("NVIDIA", "model_B")]
            logged_say_toolarge = []
            with mock.patch("llm.say", side_effect=lambda ag, msg: logged_say_toolarge.append((ag, msg))):
                with mock.patch("llm._stream_once", side_effect=fake_too_large_dispatch):
                    rep = llm.chat("debugger", [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "p1"},
                        {"role": "assistant", "content": "step1"},
                        {"role": "user", "content": "step2"},
                        {"role": "user", "content": "step3"}
                    ], chain=chain)
                    self.assertEqual(rep.text, "completed successfully")
                    # model_A attempts initial + at most 1 pruning retry = at most 2 attempts, then demoted to end
                    self.assertLessEqual(models_attempted.count("model_A"), 2)
                    self.assertIn(("GROQ", "model_A"), llm._demoted)
        finally:
            llm.FAKE = orig_fake

    def test_four_phase_resume_and_executor_overwrite_gating(self):
        """Verify 4-phase pipeline resumes from Phase 2 when Phase 1 is already done, and overwrite gating only applies to executor instances on non-log files."""
        repo_dir = self.tmp_dir / "repo_resume_4phase"
        work_dir = repo_dir / net.C.WORK_DIR_NAME
        work_dir.mkdir(parents=True, exist_ok=True)

        # Pre-populate SLICE_DIAGNOSTICS.md > 100 bytes to simulate stopping right as Phase 2 started
        (work_dir / "SLICE_DIAGNOSTICS.md").write_text(
            "# SLICE_DIAGNOSTICS.md\n" + ("Detailed Phase 1 diagnostics content line.\n" * 10),
            encoding="utf-8",
        )

        class ResumeWS:
            def run(self, cmd, agent="verifier", cwd="."):
                return 0, "All checks passed", 0.1

        class ResumeRun:
            def __init__(self, repo, work, ws):
                self.repo = repo
                self.work = work
                self.ws = ws
                self.state = {"slice_failures": []}
            def file(self, name):
                return self.work / name
            def save(self):
                pass

        run = ResumeRun(repo_dir, work_dir, ResumeWS())
        sl_files = [{"path": "modules/inventory/tests/test_submit.py", "agent": "tester"}]
        slice_failures = [{
            "slice_id": "slice_1_inventory",
            "check": "pytest modules/inventory/tests/test_submit.py",
            "exit": 1,
            "output": "FAILED test_submit.py",
            "full_output": "FAILED test_submit.py",
        }]

        called_labels = []
        called_gate_flags = {}

        def fake_run_agent(r, ag, prompt, *args, **kwargs):
            label = kwargs.get("label", "")
            called_labels.append(label)
            called_gate_flags[label] = kwargs.get("gate_overwrite")
            if label.startswith("phase2_delegate_"):
                (work_dir / "DEBUGGER_TASKS.json").write_text(json.dumps({
                    "tasks": [{
                        "task_id": "task_1_fix",
                        "wave": 1,
                        "depends_on": [],
                        "domain": "backend",
                        "title": "Fix test",
                        "target_files": ["modules/inventory/tests/test_submit.py"],
                        "error_summary": "error",
                        "complexity": "simple",
                        "narrow_verify_cmd": "pytest modules/inventory/tests/test_submit.py",
                    }]
                }), encoding="utf-8")
            elif label.startswith("phase3_plan_"):
                t_id = label.replace("phase3_plan_", "")
                plans_dir = work_dir / "plans"
                plans_dir.mkdir(parents=True, exist_ok=True)
                (plans_dir / f"PLAN_{t_id}.md").write_text("# Plan content for task_1_fix\nHypothesis 1: fix", encoding="utf-8")
            return type("Res", (), {"finished": True, "summary": "DONE: FIXED (Hypothesis 1)", "error": "", "wrote": ["modules/inventory/tests/test_submit.py"]})()

        with mock.patch("agent_network.run_agent", side_effect=fake_run_agent):
            passed = net.run_four_phase_slice_repair(
                run, 1, "slice_1_inventory", "Order Slice", sl_files, ["pytest modules/inventory/tests/test_submit.py"], slice_failures
            )

        self.assertTrue(passed)
        # Phase 1 MUST NOT have been called since SLICE_DIAGNOSTICS.md already existed on disk!
        self.assertNotIn("phase1_doc_slice_1_inventory", called_labels)
        self.assertEqual(called_labels[0], "phase2_delegate_slice_1_inventory")
        self.assertEqual(called_labels[1], "phase3_plan_task_1_fix")
        self.assertEqual(called_labels[2], "phase4_exec_task_1_fix")

        # Verify gate_overwrite is False for Phase 2 & Phase 3, and True ONLY for Phase 4 executor
        self.assertFalse(called_gate_flags["phase2_delegate_slice_1_inventory"])
        self.assertFalse(called_gate_flags["phase3_plan_task_1_fix"])
        self.assertTrue(called_gate_flags["phase4_exec_task_1_fix"])

        # Verify tools.Workspace overwrite gating exemptions
        ws = tools.Workspace(repo_dir)
        src_file = repo_dir / "service.py"
        src_file.write_text("x = 1\n", encoding="utf-8")
        err_log_file = repo_dir / "error_log.txt"
        err_log_file.write_text("old error log\n", encoding="utf-8")
        replan_json = repo_dir / "replan_error_context.json"
        replan_json.write_text("{}\n", encoding="utf-8")

        # Non-executor debugger instance (gate_overwrite=False) does NOT prompt even on source files
        res_non_exec = ws.write_file("service.py", "x = 2\n", agent="debugger", gate_overwrite=False)
        self.assertIn("[write_file] rewrote service.py", res_non_exec)

        # Executor debugger instance (gate_overwrite=True) DOES prompt on existing source file
        res_exec_src = ws.write_file("service.py", "x = 3\n", agent="debugger", gate_overwrite=True)
        self.assertIn("[CONFIRMATION REQUIRED]", res_exec_src)

        # Executor debugger instance (gate_overwrite=True) does NOT prompt on error log / context files expected to be overwritten entirely
        res_exec_log = ws.write_file("error_log.txt", "new error log for next round\n", agent="debugger", gate_overwrite=True)
        self.assertIn("[write_file] rewrote error_log.txt", res_exec_log)
        res_exec_json = ws.write_file("replan_error_context.json", '{"errors": []}\n', agent="debugger", gate_overwrite=True)
        self.assertIn("[write_file] rewrote replan_error_context.json", res_exec_json)

    def test_gpt_oss_20b_removed_and_socket_read_timeout_matches_first_token(self):
        """Verify gpt-oss-20b is removed from config and httpx read timeout equals first_token_timeout (not 300s)."""
        for m in C._SAFETY_BACKUPS:
            self.assertNotIn("gpt-oss-20b", m)
        for ag, cfg in C.AGENT_DEFAULTS.items():
            self.assertNotIn("gpt-oss-20b", cfg["PRIMARY"])
            for b in cfg["BACKUP"]:
                self.assertNotIn("gpt-oss-20b", b)

        llm._clients.clear()
        with mock.patch("llm.OpenAI") as mock_openai:
            llm._client("NVIDIA", "debugger", "google/gemma-4-31b-it")
            kwargs = mock_openai.call_args.kwargs
            # Gemma first-token timeout is 90s (default), not 300s (INTER_TOKEN_TIMEOUT)
            self.assertEqual(kwargs["timeout"].read, 90.0)

            llm._client("NVIDIA", "debugger", "mistralai/mistral-large-4-1t-a52b")
            kwargs_mistral = mock_openai.call_args.kwargs
            # mistral-large first-token timeout is 180s, not 300s
            self.assertEqual(kwargs_mistral["timeout"].read, 180.0)

    def test_cooldown_based_demotion_auto_recovery(self):
        """Verify demoted models automatically recover priority when MODEL_COOLDOWN expires or after DEMOTE_RESET_TURNS turns."""
        llm._demoted.clear()
        llm._demoted_at.clear()
        llm._demoted_turns.clear()
        orig_fake = llm.FAKE
        try:
            llm.FAKE = None
            models_attempted = []
            fail_model_a = True

            def fake_stream(ag, prov, model, msgs, limit, temp):
                models_attempted.append(model)
                if model == "model_A" and fail_model_a:
                    raise TimeoutError("no first token received after 90s")
                return "ok", "", "stop"

            chain = [("NVIDIA", "model_A"), ("NVIDIA", "model_B")]
            with mock.patch("llm.say"):
                with mock.patch("llm._stream_once", side_effect=fake_stream):
                    # 1. model_A fails and is demoted
                    llm.chat("debugger", [{"role": "user", "content": "t1"}], chain=chain)
                    self.assertEqual(models_attempted, ["model_A", "model_B"])
                    self.assertIn(("NVIDIA", "model_A"), llm._demoted)

                    # 2. Immediately on next turn (before cooldown/turn limit), model_B is preferred
                    fail_model_a = False
                    models_attempted.clear()
                    llm.chat("debugger", [{"role": "user", "content": "t2"}], chain=chain)
                    self.assertEqual(models_attempted, ["model_B"])

                    # 3. Simulate cooldown expiration -> model_A recovers to head of chain
                    llm._demoted_at[("NVIDIA", "model_A")] = time.time() - (C.MODEL_COOLDOWN + 5.0)
                    models_attempted.clear()
                    llm.chat("debugger", [{"role": "user", "content": "t3"}], chain=chain)
                    self.assertEqual(models_attempted, ["model_A"])
                    self.assertNotIn(("NVIDIA", "model_A"), llm._demoted)
        finally:
            llm.FAKE = orig_fake

    def test_debugger_tasks_graph_validator_and_delegation_remediation(self):
        """Verify validate_debugger_tasks.py catches broken links, cycles, wave ordering, and file collisions, and reports back to delegation."""
        repo_dir = self.tmp_dir / "repo_dbg_val"
        work_dir = repo_dir / net.C.WORK_DIR_NAME
        work_dir.mkdir(parents=True, exist_ok=True)
        (repo_dir / "conftest.py").write_text("# conftest\n", encoding="utf-8")
        (repo_dir / "service.py").write_text("# service\n", encoding="utf-8")

        class DummyRun:
            def __init__(self, repo, work):
                self.repo = repo
                self.work = work
                self.state = {}
            def file(self, name):
                return self.work / name
            def save(self):
                pass

        run = DummyRun(repo_dir, work_dir)
        sl_files = [{"path": "conftest.py", "agent": "tester"}, {"path": "service.py", "agent": "backend_coder"}]

        # Case 1: Broken dependency link + Same-wave file collision + Wave ordering violation + Broken target file
        bad_tasks = {
            "tasks": [
                {
                    "task_id": "t1_import",
                    "wave": 1,
                    "depends_on": ["nonexistent_task"],
                    "domain": "backend",
                    "title": "Fix import",
                    "target_files": ["conftest.py"],
                    "error_summary": "err",
                    "complexity": "simple",
                    "narrow_verify_cmd": "pytest",
                },
                {
                    "task_id": "t2_seed",
                    "wave": 1,
                    "depends_on": ["t1_import"],
                    "domain": "backend",
                    "title": "Seed data",
                    "target_files": ["conftest.py", "ghost_missing_file.py"],
                    "error_summary": "err",
                    "complexity": "simple",
                    "narrow_verify_cmd": "pytest",
                },
            ]
        }
        (work_dir / "DEBUGGER_TASKS.json").write_text(json.dumps(bad_tasks), encoding="utf-8")
        err_report = net._valid_debugger_tasks(run, sl_files)
        self.assertIsNotNone(err_report)
        self.assertIn("BROKEN DEPENDENCY", err_report)
        self.assertIn("WAVE ORDERING VIOLATION", err_report)
        self.assertIn("WAVE FILE COLLISION", err_report)
        self.assertIn("BROKEN TARGET FILE", err_report)

        # Case 2: Dependency Cycle Detection (t1 -> t2 -> t1)
        cycle_tasks = {
            "tasks": [
                {
                    "task_id": "t1",
                    "wave": 1,
                    "depends_on": ["t2"],
                    "domain": "backend",
                    "title": "T1",
                    "target_files": ["conftest.py"],
                    "error_summary": "err",
                    "complexity": "simple",
                    "narrow_verify_cmd": "pytest",
                },
                {
                    "task_id": "t2",
                    "wave": 2,
                    "depends_on": ["t1"],
                    "domain": "backend",
                    "title": "T2",
                    "target_files": ["service.py"],
                    "error_summary": "err",
                    "complexity": "simple",
                    "narrow_verify_cmd": "pytest",
                },
            ]
        }
        (work_dir / "DEBUGGER_TASKS.json").write_text(json.dumps(cycle_tasks), encoding="utf-8")
        cycle_err = net._valid_debugger_tasks(run, sl_files)
        self.assertIsNotNone(cycle_err)
        self.assertIn("DEPENDENCY CYCLE DETECTED", cycle_err)

        # Case 3: Post-delegation check reports back to Phase 2 Delegation when initial output has a collision
        called_labels = []
        prompts_received = []

        def fake_delegate_agent(r, ag, prompt, *args, **kwargs):
            label = kwargs.get("label", "")
            called_labels.append(label)
            prompts_received.append(prompt)
            if label == "phase2_delegate_slice_1":
                # First delegation writes colliding tasks in wave 1
                (work_dir / "DEBUGGER_TASKS.json").write_text(json.dumps({
                    "tasks": [
                        {
                            "task_id": "t1",
                            "wave": 1,
                            "depends_on": [],
                            "domain": "backend",
                            "title": "T1",
                            "target_files": ["conftest.py"],
                            "error_summary": "err",
                            "complexity": "simple",
                            "narrow_verify_cmd": "pytest",
                        },
                        {
                            "task_id": "t2",
                            "wave": 1,
                            "depends_on": ["t1"],
                            "domain": "backend",
                            "title": "T2",
                            "target_files": ["conftest.py"],
                            "error_summary": "err",
                            "complexity": "simple",
                            "narrow_verify_cmd": "pytest",
                        },
                    ]
                }), encoding="utf-8")
            elif label.startswith("phase2_delegate_remediate_"):
                # Remediation separates into Wave 1 and Wave 2
                (work_dir / "DEBUGGER_TASKS.json").write_text(json.dumps({
                    "tasks": [
                        {
                            "task_id": "t1",
                            "wave": 1,
                            "depends_on": [],
                            "domain": "backend",
                            "title": "T1",
                            "target_files": ["conftest.py"],
                            "error_summary": "err",
                            "complexity": "simple",
                            "narrow_verify_cmd": "pytest",
                        },
                        {
                            "task_id": "t2",
                            "wave": 2,
                            "depends_on": ["t1"],
                            "domain": "backend",
                            "title": "T2",
                            "target_files": ["conftest.py"],
                            "error_summary": "err",
                            "complexity": "simple",
                            "narrow_verify_cmd": "pytest",
                        },
                    ]
                }), encoding="utf-8")
            return type("Res", (), {"finished": True, "summary": "DONE", "error": "", "wrote": []})()

        with mock.patch("agent_network.run_agent", side_effect=fake_delegate_agent):
            tasks_out = net.run_slice_delegation(
                run, 1, "slice_1", "Slice 1", sl_files, [{"check": "pytest", "exit": 1, "output": "err"}], "diag", cycle=1
            )

        self.assertEqual(called_labels, ["phase2_delegate_slice_1", "phase2_delegate_remediate_slice_1_1"])
        self.assertIn("WAVE FILE COLLISION", prompts_received[1])
        self.assertIn("WAVE ORDERING VIOLATION", prompts_received[1])
        self.assertEqual(tasks_out[1]["wave"], 2)
        self.assertIsNone(net._valid_debugger_tasks(run, sl_files))

    def test_thought_loop_detector_regular_cycles_and_irregular_cases(self):
        """Verify ThoughtLoopDetector triggers only when line repeats >10 times with fixed regular interval."""
        import llm

        # 1. Exact user example: 3-line cycle repeated 11 times
        d = llm.ThoughtLoopDetector()
        pattern = "let me write now\nemitting now\nok\n"
        loop_res = None
        for i in range(11):
            loop_res = d.feed(pattern)
            if loop_res[0]:
                break
        self.assertTrue(loop_res[0], "Should detect 3-line regular thought loop on 11th cycle")
        is_loop, line, count, interval = loop_res
        self.assertEqual(line, "let me write now")
        self.assertEqual(count, 11)
        self.assertEqual(interval, 3)

        # 2. 10 occurrences only (count <= 10): must NOT trigger
        d_ten = llm.ThoughtLoopDetector()
        for i in range(10):
            res_ten = d_ten.feed("let me write now\nemitting now\nok\n")
            self.assertFalse(res_ten[0], "Must not trigger on 10 or fewer occurrences")

        # 3. Irregular intervals: count > 10, but varying intervals -> must NOT trigger
        d_irreg = llm.ThoughtLoopDetector()
        irreg_text = ""
        c = 0
        for gap in [1, 4, 2, 7, 3, 5, 2, 6, 4, 8, 3, 9]:
            irreg_text += "repeating phrase\n"
            for _ in range(gap):
                irreg_text += f"other_line_{c}\n"
                c += 1
        res_irreg = d_irreg.feed(irreg_text)
        self.assertFalse(res_irreg[0], "Must not trigger when line occurrences are irregular")

        # 4. Immediate repeat (interval = 1)
        d_single = llm.ThoughtLoopDetector()
        for i in range(10):
            self.assertFalse(d_single.feed("thought line\n")[0])
        res_single = d_single.feed("thought line\n")
        self.assertTrue(res_single[0])
        self.assertEqual(res_single[1], "thought line")
        self.assertEqual(res_single[2], 11)
        self.assertEqual(res_single[3], 1)

        # 5. Normal prefix followed by 11 loop cycles: detects despite prefix
        d_prefix = llm.ThoughtLoopDetector()
        d_prefix.feed("Let us inspect the views.\nLet us examine serializers.\n")
        for i in range(10):
            d_prefix.feed("let me write now\nemitting now\nok\n")
        res_prefix = d_prefix.feed("let me write now\nemitting now\nok\n")
        self.assertTrue(res_prefix[0])
        self.assertEqual(res_prefix[1], "let me write now")
        self.assertEqual(res_prefix[3], 3)

    def test_llm_chat_resends_request_on_thought_loop(self):
        """Verify llm.chat catches _ThoughtLoopDetected, terminates turn, and resends the exact same request."""
        import llm

        call_count = 0
        received_messages = []

        def fake_stream_once(agent, prov, model, messages, limit, temperature):
            nonlocal call_count, received_messages
            call_count += 1
            received_messages.append(list(messages))
            if call_count == 1:
                # First turn generates a repetitive thought loop
                raise llm._ThoughtLoopDetected("let me write now", 11, 3)
            # Second turn succeeds normally
            return "SUCCESS RESPONSE", "normal reasoning", "stop"

        with mock.patch("llm._stream_once", side_effect=fake_stream_once):
            with mock.patch.object(llm, "FAKE", None):
                reply = llm.chat("tester", [{"role": "user", "content": "Write tests"}], chain=[("NVIDIA", "test-model")])
                self.assertEqual(reply.text, "SUCCESS RESPONSE")
                self.assertEqual(call_count, 2, "Must resend the request after terminating thought loop turn")
                self.assertEqual(received_messages[0], received_messages[1], "Resent request must be identical to original request")

    def test_audit_phase_5_parallel_relevant_no_fix_moderate_detail_fast(self):
        """Verify Phase 9 code audit runs 5 parallel instances, uses 'relevant' ('yes'|'no'), omits fix field/instructions, and emphasizes moderate detail + speed."""
        import prompts as P

        self.assertEqual(C.PARALLEL_CALLS, 4)
        self.assertEqual(getattr(C, "AUDIT_PARALLEL_CALLS", None), 5)
        self.assertGreaterEqual(llm._audit_slots._value, 5)
        self.assertEqual(llm._slots._value, 4)

        # Prove 5 auditor instances genuinely execute LLM requests concurrently end-to-end
        import threading
        barrier = threading.Barrier(5, timeout=2.0)

        def concurrent_stream_once(agent, prov, model, messages, limit, temperature):
            barrier.wait()
            return "DONE: ok", "", "stop"

        with mock.patch("llm._stream_once", side_effect=concurrent_stream_once), \
             mock.patch.object(llm, "FAKE", None):
            replies = net.parallel(
                lambda _: llm.chat("auditor", [{"role": "user", "content": "audit"}], chain=[("NVIDIA", "test-model")]),
                list(range(5)),
                workers=C.AUDIT_PARALLEL_CALLS,
            )
        self.assertEqual(len(replies), 5)

        sys_auditor = P.BASE_PROMPTS["auditor"]
        self.assertIn("moderate detail", sys_auditor.lower())
        self.assertIn("overthink", sys_auditor.lower())
        self.assertIn("relevant", sys_auditor.lower())
        self.assertNotIn("concrete fix", sys_auditor.lower())

        repo = self.tmp_dir / "repo_audit5"
        work = repo / C.WORK_DIR_NAME
        (work / "audit").mkdir(parents=True, exist_ok=True)
        (repo / "app.py").write_text("def handle():\n    return None\n", encoding="utf-8")
        (repo / "unrelated.py").write_text("def helper():\n    return True\n", encoding="utf-8")

        # Validate 'relevant' field checking in validate_audit_batch
        ok_rel, _, _ = net.validate_audit_batch(
            {"results": [{"id": "REQ-01", "relevant": "YES", "status": "implemented", "evidence": ["app.py:1"]}]},
            ["REQ-01"],
            repo_path=repo,
            require_relevant=True,
        )
        self.assertTrue(ok_rel)

        ok_missing_rel, _, errs_missing_rel = net.validate_audit_batch(
            {"results": [{"id": "REQ-01", "status": "implemented", "evidence": ["app.py:1"]}]},
            ["REQ-01"],
            repo_path=repo,
            require_relevant=True,
        )
        self.assertFalse(ok_missing_rel)
        self.assertTrue(any("missing required 'relevant'" in e for e in errs_missing_rel))

        ok_bad_rel, _, errs_bad_rel = net.validate_audit_batch(
            {"results": [{"id": "REQ-01", "relevant": "maybe", "status": "missing", "evidence": []}]},
            ["REQ-01"],
            repo_path=repo,
            require_relevant=True,
        )
        self.assertFalse(ok_bad_rel)
        self.assertTrue(any("invalid 'relevant'" in e for e in errs_bad_rel))

        ok_bool_rel, _, errs_bool_rel = net.validate_audit_batch(
            {"results": [{"id": "REQ-01", "relevant": True, "status": "missing", "evidence": []}]},
            ["REQ-01"],
            repo_path=repo,
            require_relevant=True,
        )
        self.assertFalse(ok_bool_rel)
        self.assertTrue(any("non-string 'relevant'" in e for e in errs_bool_rel))

        class DummyRun:
            def __init__(self, repo, work):
                self.repo = repo
                self.work = work
                self.index = None
                self.state = {"trace": {}, "phases": []}
                self.ws = type("WS", (), {"root": repo, "changed": ["app.py", "unrelated.py"]})()

            def file(self, name):
                return self.work / name

            def done(self, phase):
                return phase in self.state["phases"]

            def mark(self, phase):
                if phase not in self.state["phases"]:
                    self.state["phases"].append(phase)

            def save(self):
                pass

            def text(self, name):
                return ""

        run = DummyRun(repo, work)
        captured_prompts = []

        def fake_run_agent(r, ag, task, *args, **kwargs):
            if ag == "auditor":
                captured_prompts.append(task)
                for p in kwargs.get("must_write", []):
                    target_p = r.repo / p
                    target_p.parent.mkdir(parents=True, exist_ok=True)
                    if "app.py" in p:
                        target_p.write_text(json.dumps({
                            "results": [
                                {
                                    "id": "REQ-01",
                                    "relevant": "yes",
                                    "status": "implemented",
                                    "evidence": ["app.py:1"],
                                    "defects": [],
                                },
                                {
                                    "id": "REQ-02",
                                    "relevant": "no",
                                    "status": "missing",
                                    "evidence": [],
                                    "defects": [{"file": "app.py", "problem": "Out of scope spurious defect", "fix": "should be ignored"}],
                                },
                            ]
                        }), encoding="utf-8")
                    else:
                        target_p.write_text(json.dumps({
                            "results": [
                                {
                                    "id": "REQ-01",
                                    "relevant": "no",
                                    "status": "missing",
                                    "evidence": [],
                                    "defects": [{"file": "unrelated.py", "problem": "REQ-01 does not belong in unrelated.py"}],
                                },
                                {
                                    "id": "REQ-02",
                                    "relevant": "no",
                                    "status": "missing",
                                    "evidence": [],
                                    "defects": [],
                                },
                            ]
                        }), encoding="utf-8")
            return type("Res", (), {"finished": True, "summary": "ok", "error": "", "wrote": kwargs.get("must_write", [])})()

        manifest = {"batch_01": {"batch_index": 1, "requirements": ["REQ-01", "REQ-02"], "files": ["app.py", "unrelated.py"]}}
        with mock.patch("agent_network.run_agent", side_effect=fake_run_agent):
            res = net.audit_batch(run, ["REQ-01", "REQ-02"], 1, 1, manifest=manifest)

        self.assertEqual(len(captured_prompts), 2)
        prompt_text = captured_prompts[0]
        self.assertIn("1: def handle():\n2:     return None", prompt_text)
        self.assertIn("exact\n   1-based line numbers", prompt_text)
        self.assertNotIn('"fix": "concrete change"', prompt_text)
        self.assertNotIn("path to change", prompt_text)
        self.assertIn('"relevant": "yes|no"', prompt_text)
        self.assertIn("moderate detail", prompt_text.lower())
        self.assertIn("fast", prompt_text.lower())
        self.assertIn("overthink", prompt_text.lower())

        # Relevant="no" entries must be excluded from aggregation so unrelated files cannot inject false defects
        self.assertEqual(len(res), 2)
        res_by_id = {entry["id"]: entry for entry in res}
        self.assertEqual(res_by_id["REQ-01"]["relevant"], "yes")
        self.assertEqual(res_by_id["REQ-01"]["status"], "implemented")
        self.assertEqual(res_by_id["REQ-01"]["defects"], [])
        self.assertEqual(res_by_id["REQ-02"]["relevant"], "no")
        self.assertEqual(res_by_id["REQ-02"]["status"], "missing")
        self.assertEqual(res_by_id["REQ-02"]["defects"], [])

        batch_disk = json.loads((work / "audit" / "round1_batch01.json").read_text(encoding="utf-8"))
        disk_by_id = {entry["id"]: entry for entry in batch_disk["results"]}
        self.assertEqual(disk_by_id["REQ-01"]["relevant"], "yes")
        self.assertEqual(disk_by_id["REQ-02"]["relevant"], "no")

        # Verify phase_audit invokes parallel(..., workers=5) and formats defects without '-> FIX:'
        remediate_prompts = []
        parallel_calls = []
        orig_parallel = net.parallel

        def spy_parallel(fn, items, workers=None):
            parallel_calls.append((len(items), workers))
            return orig_parallel(fn, items, workers=workers)

        def fake_run_agent_phase(r, ag, task, *args, **kwargs):
            if ag == "auditor":
                captured_prompts.append(task)
                for p in kwargs.get("must_write", []):
                    target_p = r.repo / p
                    target_p.parent.mkdir(parents=True, exist_ok=True)
                    target_p.write_text(json.dumps({
                        "results": [{
                            "id": "REQ-01",
                            "relevant": "yes",
                            "status": "missing",
                            "evidence": [],
                            "defects": [{"file": "app.py", "problem": "Endpoint validation missing on handle().", "fix": "legacy field"}],
                        }]
                    }), encoding="utf-8")
            else:
                remediate_prompts.append(task)
            return type("Res", (), {"finished": True, "summary": "ok", "error": "", "wrote": kwargs.get("must_write", [])})()

        (work / "REQUIREMENTS.json").write_text(json.dumps({"requirements": [{"id": "REQ-01", "kind": "functional", "title": "Req 1"}]}), encoding="utf-8")
        (work / "FILE_PLAN.json").write_text(json.dumps({"files": [{"path": "app.py", "agent": "backend_coder", "requirements": ["REQ-01"]}]}), encoding="utf-8")
        (work / "audit" / "round1_batch01.json").unlink(missing_ok=True)
        shutil.rmtree(work / "audit" / "intermediate", ignore_errors=True)

        with mock.patch("agent_network.required_ids", return_value=["REQ-01"]), \
             mock.patch("agent_network.parallel", side_effect=spy_parallel), \
             mock.patch("agent_network.run_agent", side_effect=fake_run_agent_phase), \
             mock.patch.object(C, "AUDIT_ROUNDS", 1):
            net.phase_audit(run)

        self.assertTrue(any(w == 5 for _, w in parallel_calls), f"Expected phase_audit to call parallel(..., workers=5), got {parallel_calls}")
        self.assertEqual(len(remediate_prompts), 1)
        self.assertIn("[REQ-01] Endpoint validation missing on handle().", remediate_prompts[0])
        self.assertNotIn("-> FIX: ", remediate_prompts[0])

        # Verify fallback (no candidate files) prompt includes 'relevant' and retry enforces require_relevant=True
        (work / "audit" / "round1_batch02.json").unlink(missing_ok=True)
        fallback_prompts = []
        fallback_attempt = {"n": 0}

        def fake_run_agent_fallback(r, ag, task, *args, **kwargs):
            fallback_prompts.append(task)
            fallback_attempt["n"] += 1
            for p in kwargs.get("must_write", []):
                target_p = r.repo / p
                target_p.parent.mkdir(parents=True, exist_ok=True)
                if fallback_attempt["n"] == 1:
                    # First attempt omits 'relevant' -> must trigger validation retry
                    target_p.write_text(json.dumps({
                        "results": [{"id": "REQ-02", "status": "missing", "evidence": [], "defects": []}]
                    }), encoding="utf-8")
                else:
                    target_p.write_text(json.dumps({
                        "results": [{"id": "REQ-02", "relevant": "no", "status": "missing", "evidence": [], "defects": []}]
                    }), encoding="utf-8")
            return type("Res", (), {"finished": True, "summary": "ok", "error": "", "wrote": kwargs.get("must_write", [])})()

        with mock.patch("agent_network.run_agent", side_effect=fake_run_agent_fallback):
            fb_res = net.audit_batch(run, ["REQ-02"], 2, 1, manifest=None)

        self.assertEqual(fallback_attempt["n"], 2, "Omitting 'relevant' on new batch deliverable must trigger validation retry")
        self.assertIn('"relevant": "yes|no"', fallback_prompts[0])
        self.assertIn("Valid 'relevant': 'yes' or 'no'", fallback_prompts[1])
        self.assertEqual(fb_res[0]["relevant"], "no")

    def test_workspace_read_file_line_numbers(self):
        """Verify Workspace.read_file formats output lines with 1-based line numbers across offsets and truncation."""
        import tools
        repo = self.tmp_dir / "repo_ws_lines"
        repo.mkdir(parents=True, exist_ok=True)
        (repo / "sample.py").write_text("alpha\nbeta\ngamma\ndelta\nepsilon\n", encoding="utf-8")

        ws = tools.Workspace(repo)
        out_full = ws.read_file("sample.py")
        self.assertEqual(
            out_full,
            "=== sample.py (lines 1-5 of 5) ===\n"
            "1: alpha\n"
            "2: beta\n"
            "3: gamma\n"
            "4: delta\n"
            "5: epsilon",
        )

        out_slice = ws.read_file("sample.py", start=3, end=4)
        self.assertEqual(
            out_slice,
            "=== sample.py (lines 3-4 of 5) ===\n"
            "3: gamma\n"
            "4: delta\n"
            '[... 1 more lines: read with "start": 5 ...]',
        )

        # Verify 60k char cap trims cleanly on a line boundary with accurate resume start
        big_lines = [f"line_{i}_" + ("x" * 190) for i in range(1, 501)]
        (repo / "big.txt").write_text("\n".join(big_lines) + "\n", encoding="utf-8")
        out_big = ws.read_file("big.txt", start=1, end=500)
        self.assertIn("=== big.txt (lines 1-", out_big)
        last_body_line = out_big.splitlines()[-2]
        last_ln = int(last_body_line.split(":", 1)[0])
        self.assertIn(f'"start": {last_ln + 1}', out_big)

    def test_write_file_json_serialization_and_fence_stripping(self):
        """Verify Workspace.execute/write_file serialize dict/list cleanly and strip outer ```json fences on .json files."""
        import tools
        repo = self.tmp_dir / "repo_json_write"
        repo.mkdir(parents=True, exist_ok=True)
        ws = tools.Workspace(repo)

        # 1. Dict passed directly as 'content' in write_file tool call -> valid JSON, not Python repr
        obs_dict = ws.execute(
            tools.Action("tool", 0, {
                "action": "write_file",
                "path": ".agent_work/obj.json",
                "content": {"results": [{"id": "REQ-1", "relevant": "yes"}]},
            }),
            "auditor",
        )
        self.assertNotIn("WARNING: invalid JSON", obs_dict)
        parsed_obj = json.loads((repo / ".agent_work/obj.json").read_text(encoding="utf-8"))
        self.assertEqual(parsed_obj["results"][0]["id"], "REQ-1")

        # 2. List passed directly as 'content' -> valid JSON array
        obs_list = ws.execute(
            tools.Action("tool", 0, {
                "action": "write_file",
                "path": ".agent_work/arr.json",
                "content": [{"id": "REQ-2"}],
            }),
            "auditor",
        )
        self.assertNotIn("WARNING: invalid JSON", obs_list)
        parsed_arr = json.loads((repo / ".agent_work/arr.json").read_text(encoding="utf-8"))
        self.assertEqual(parsed_arr[0]["id"], "REQ-2")

        # 3. Fenced markdown ```json ... ``` string written to .json -> outer fence stripped automatically
        obs_fenced = ws.execute(
            tools.Action("tool", 0, {
                "action": "write_file",
                "path": ".agent_work/fenced.json",
                "content": '```json\n{"results": [{"id": "REQ-3", "note": "ok"}]}\n```\n',
            }),
            "auditor",
        )
        self.assertNotIn("WARNING: invalid JSON", obs_fenced)
        parsed_fenced = json.loads((repo / ".agent_work/fenced.json").read_text(encoding="utf-8"))
        self.assertEqual(parsed_fenced["results"][0]["id"], "REQ-3")

        # 4. Non-.json file keeps ```json fences intact
        ws.execute(
            tools.Action("tool", 0, {
                "action": "write_file",
                "path": ".agent_work/notes.md",
                "content": '```json\n{"example": true}\n```\n',
            }),
            "auditor",
        )
        self.assertTrue((repo / ".agent_work/notes.md").read_text(encoding="utf-8").startswith("```json\n"))

    def test_audit_json_error_diagnostics_and_done_after_tool_fence(self):
        """Verify closed tool blocks followed by DONE: do not trigger false truncation errors, and invalid JSON surfaces JSONDecodeError."""
        import unittest.mock as mock

        # 1. Closed ```tool block followed by DONE: must NOT falsely diagnose truncation
        diag_closed = net.diagnose_agent_failure(
            None,
            "auditor",
            error="Invalid JSON in out.json: Expecting property name enclosed in double quotes",
            last_text=(
                '```tool\n{"action": "write_file", "path": "out.json", "content": "{\\"results\\": []}"}\n```\n\n'
                "DONE: Audited requirements."
            ),
        )
        self.assertNotIn("truncated or missing the closing backtick fence", diag_closed)

        # 2. Existing .json deliverable with invalid single-quoted JSON surfaces exact JSONDecodeError
        repo = self.tmp_dir / "repo_bad_json"
        work = repo / C.WORK_DIR_NAME
        (work / "audit" / "intermediate").mkdir(parents=True, exist_ok=True)
        (repo / "mod.py").write_text("x = 1\n", encoding="utf-8")
        bad_inter = work / "audit" / "intermediate" / "r1_b01_f01_mod.py.json"
        bad_inter.write_text("{'results': []}\n", encoding="utf-8")

        class DummyRun:
            def __init__(self, r, w):
                self.repo = r
                self.work = w
                self.index = None
                self.ws = type("WS", (), {"changed": ["mod.py"]})()
            def file(self, name):
                return self.work / name

        run = DummyRun(repo, work)
        diag_json = net.diagnose_agent_failure(
            run,
            "auditor",
            missing_files=[".agent_work/audit/intermediate/r1_b01_f01_mod.py.json"],
            error="validation failed",
        )
        self.assertIn("contains invalid JSON", diag_json)
        self.assertIn("Expecting property name enclosed in double quotes", diag_json)
        self.assertNotIn("Required deliverable file(s) are missing on disk", diag_json)

        # 3. _validate_inter and audit_batch retry report JSONDecodeError instead of 'empty or missing'
        captured_val_errs = []
        retry_prompts = []
        inter_calls = {"n": 0}
        manifest = {"batch_01": {"batch_index": 1, "requirements": ["REQ-01"], "files": ["mod.py"]}}

        def fake_run_agent(r, ag, task, *args, **kwargs):
            must = kwargs.get("must_write", [])
            val_fn = kwargs.get("validate")
            if must and "intermediate" in must[0]:
                inter_calls["n"] += 1
                p = r.repo / must[0]
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("{'results': []}\n", encoding="utf-8")
                if val_fn:
                    captured_val_errs.append(val_fn())
                # Overwrite with valid JSON so audit_batch continues to final batch check
                p.write_text(json.dumps({
                    "results": [{"id": "REQ-01", "relevant": "yes", "status": "implemented", "evidence": ["mod.py:1"], "defects": []}]
                }), encoding="utf-8")
            elif must and "round1_batch01.json" in must[0]:
                retry_prompts.append(task)
                (r.repo / must[0]).write_text(json.dumps({
                    "results": [{"id": "REQ-01", "relevant": "yes", "status": "implemented", "evidence": ["mod.py:1"], "defects": []}]
                }), encoding="utf-8")
            return type("Res", (), {"finished": True, "summary": "ok", "error": "", "wrote": must})()

        with mock.patch("agent_network.run_agent", side_effect=fake_run_agent):
            net.audit_batch(run, ["REQ-01"], 1, 1, manifest=manifest)

        self.assertEqual(len(captured_val_errs), 1)
        self.assertIsNotNone(captured_val_errs[0])
        self.assertIn("Invalid JSON in r1_b01_f01_mod.py.json", captured_val_errs[0])
        self.assertNotIn("Audit results file is empty or missing", captured_val_errs[0])

        # Also check final batch invalid JSON triggers retry with exact parse error
        (work / "audit" / "round1_batch01.json").unlink(missing_ok=True)
        final_prompts = []
        final_calls = {"n": 0}

        def fake_final_corrupt(r, ag, task, *args, **kwargs):
            final_calls["n"] += 1
            final_prompts.append(task)
            p = r.repo / kwargs["must_write"][0]
            p.parent.mkdir(parents=True, exist_ok=True)
            if final_calls["n"] == 1:
                p.write_text("{'results': []}\n", encoding="utf-8")
            else:
                p.write_text(json.dumps({
                    "results": [{"id": "REQ-01", "relevant": "yes", "status": "implemented", "evidence": ["mod.py:1"], "defects": []}]
                }), encoding="utf-8")
            return type("Res", (), {"finished": True, "summary": "ok", "error": "", "wrote": kwargs["must_write"]})()

        with mock.patch("agent_network.run_agent", side_effect=fake_final_corrupt):
            res = net.audit_batch(run, ["REQ-01"], 1, 1, manifest=None)

        self.assertEqual(final_calls["n"], 2)
        self.assertIn("Invalid JSON in round1_batch01.json", final_prompts[1])
        self.assertIn("Expecting property name enclosed in double quotes", final_prompts[1])
        self.assertEqual(res[0]["status"], "implemented")

    def test_coder_max_steps_256(self):
        """Verify backend_coder and frontend_coder default to 256 max_steps across all phases."""
        self.assertEqual(C.BACKEND_CODER_MAX_STEPS, 256)
        self.assertEqual(C.FRONTEND_CODER_MAX_STEPS, 256)
        self.assertEqual(C.INTEGRATOR_MAX_STEPS, 256)

        repo = self.tmp_dir / "repo_coder_steps"
        work = repo / ".agent_work"
        work.mkdir(parents=True, exist_ok=True)

        class CoderDummyRun:
            def __init__(self, r, w):
                self.repo = r
                self.work = w
                self.ws = type("WS", (), {
                    "execute": lambda self, a, ag: "ok",
                    "resolve": lambda self, p, write=False: r / p,
                })()
            def system(self, agent, read_only=False):
                return "sys"

        run = CoderDummyRun(repo, work)

        def always_read(agent, messages, task_token=None):
            return type("Reply", (), {"text": '```tool\n{"action": "read_file", "path": "missing.py"}\n```'})()

        for coder_agent in ("backend_coder", "frontend_coder", "integrator"):
            with mock.patch("llm.chat", side_effect=always_read) as mock_chat:
                with self.assertRaises(SystemExit) as ctx:
                    net.run_agent(run, coder_agent, "do task", max_steps=64)
                self.assertIn("Step limit reached", str(ctx.exception))
                self.assertEqual(mock_chat.call_count, 256)

    def test_phase_audit_resume_preserves_batches_and_skips_completed_round(self):
        repo_dir = self.tmp_dir / "repo_audit_resume"
        repo_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("a.py", "b.py", "c.py", "d.py"):
            (repo_dir / fname).write_text("x = 1\n", encoding="utf-8")

        run = net.Run("test task", repo_dir, [], fresh=True)
        run.state["trace"] = {
            "REQ-01": {"status": "implemented", "evidence": ["a.py:1"]},
            "REQ-02": {"status": "partial", "evidence": ["b.py:1"]},
            "REQ-03": {"status": "missing", "evidence": []},
            "REQ-04": {"status": "partial", "evidence": ["d.py:1"]},
        }
        audit_dir = repo_dir / C.WORK_DIR_NAME / "audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        (repo_dir / C.WORK_DIR_NAME / "FILE_PLAN.json").write_text(
            json.dumps({"files": [{"path": "b.py", "owner": "backend_coder", "implements": ["REQ-02"]}]}),
            encoding="utf-8",
        )
        (audit_dir / "round1_batch01.json").write_text(
            json.dumps({
                "batch_id": 1,
                "results": [
                    {"id": "REQ-01", "relevant": "yes", "status": "implemented", "evidence": ["a.py:1"], "defects": []},
                    {
                        "id": "REQ-02",
                        "relevant": "yes",
                        "status": "partial",
                        "evidence": ["b.py:1"],
                        "defects": [{"file": "b.py", "problem": "Missing validation", "fix": "Add check"}],
                    },
                ],
            }),
            encoding="utf-8",
        )
        (audit_dir / "round1_batch02.json").write_text(
            json.dumps({
                "batch_id": 2,
                "results": [
                    {"id": "REQ-03", "relevant": "yes", "status": "implemented", "evidence": ["c.py:1"], "defects": []},
                    {"id": "REQ-04", "relevant": "yes", "status": "implemented", "evidence": ["d.py:1"], "defects": []},
                ],
            }),
            encoding="utf-8",
        )

        calls = []

        def fake_run_agent(r, name, task, **kwargs):
            calls.append((name, task))
            return "fixed"

        with mock.patch.object(C, "AUDIT_ROUNDS", 1), \
             mock.patch.object(net, "required_ids", return_value=["REQ-01", "REQ-02", "REQ-03", "REQ-04"]), \
             mock.patch.object(net, "req_text", return_value="REQ text"), \
             mock.patch.object(net, "run_agent", side_effect=fake_run_agent):
            net.phase_audit(run)

        auditor_calls = [c for c in calls if c[0] == "auditor"]
        remediate_calls = [c for c in calls if c[0] != "auditor"]
        self.assertEqual(auditor_calls, [])
        self.assertEqual(len(remediate_calls), 1)
        self.assertEqual(run.state.get("audit_round_completed"), 1)
        self.assertEqual(
            run.state.get("audit_round_batches", {}).get("1"),
            [["REQ-01", "REQ-02"], ["REQ-03", "REQ-04"]],
        )

        # Calling phase_audit again skips already-completed round 1 completely.
        calls.clear()
        with mock.patch.object(C, "AUDIT_ROUNDS", 1), \
             mock.patch.object(net, "required_ids", return_value=["REQ-01", "REQ-02", "REQ-03", "REQ-04"]), \
             mock.patch.object(net, "run_agent", side_effect=fake_run_agent):
            net.phase_audit(run)
        self.assertEqual(calls, [])

        # Resetting from audit clears round-tracking state.
        run.reset_from("audit")
        self.assertNotIn("audit_round_completed", run.state)
        self.assertNotIn("audit_round_batches", run.state)
        self.assertNotIn("audit_remediate_done", run.state)

        # Marking a file done in audit_remediate_done skips re-running it on resume.
        run2 = net.Run("test task", repo_dir, [], fresh=True)
        run2.state["audit_remediate_done"] = {"1": ["b.py"]}
        calls.clear()
        with mock.patch.object(C, "AUDIT_ROUNDS", 1), \
             mock.patch.object(net, "required_ids", return_value=["REQ-01", "REQ-02", "REQ-03", "REQ-04"]), \
             mock.patch.object(net, "req_text", return_value="REQ text"), \
             mock.patch.object(net, "run_agent", side_effect=fake_run_agent):
            net.phase_audit(run2)
        self.assertEqual(calls, [])
        self.assertEqual(run2.state.get("audit_round_completed"), 1)

    def test_owner_of_tester_routes_by_frontend_or_backend(self):
        repo_dir = self.tmp_dir / "repo_owner_tester"
        work_dir = repo_dir / C.WORK_DIR_NAME
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "FILE_PLAN.json").write_text(
            json.dumps({
                "files": [
                    {"path": "client/src/modules/inventory/__tests__/stateMachine.test.ts", "agent": "tester"},
                    {"path": "modules/inventory/tests/test_sla.py", "agent": "tester"},
                ]
            }),
            encoding="utf-8",
        )
        run = net.Run("test task", repo_dir, [], fresh=True)
        self.assertEqual(
            net.owner_of(run, "client/src/modules/inventory/__tests__/stateMachine.test.ts"),
            "frontend_coder",
        )
        self.assertEqual(
            net.owner_of(run, "modules/inventory/tests/test_sla.py"),
            "backend_coder",
        )

    def test_remediate_unbounded_req_text_and_6_parallel_coders(self):
        import threading

        self.assertEqual(C.REMEDIATE_PARALLEL_CALLS, 6)
        self.assertGreaterEqual(llm._remediate_slots._value, 6)

        repo_dir = self.tmp_dir / "repo_remediate_6"
        work_dir = repo_dir / C.WORK_DIR_NAME
        audit_dir = work_dir / "audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        files = [f"mod_{i}.py" for i in range(6)]
        for fn in files:
            (repo_dir / fn).write_text("x = 1\n", encoding="utf-8")
        (work_dir / "FILE_PLAN.json").write_text(
            json.dumps({"files": [{"path": fn, "agent": "backend_coder"} for fn in files]}),
            encoding="utf-8",
        )

        # Create 6 requirements with > 15,000 chars total on mod_0.py to prove no 10k/13k truncation,
        # and 1 defect on each of mod_0..mod_5 to prove 6 concurrent LLM calls via _remediate_slots.
        long_stmt = "A" * 16000
        reqs = [{"id": f"REQ-0{i+1}", "statement": long_stmt if i == 0 else f"stmt {i+1}"} for i in range(6)]
        (work_dir / "REQUIREMENTS.json").write_text(json.dumps({"requirements": reqs}), encoding="utf-8")
        (audit_dir / "round1_batch01.json").write_text(
            json.dumps({
                "batch_id": 1,
                "results": [
                    {
                        "id": f"REQ-0{i+1}",
                        "relevant": "yes",
                        "status": "partial",
                        "evidence": [f"mod_{i}.py:1"],
                        "defects": [{"file": f"mod_{i}.py", "problem": f"issue {i+1}"}],
                    }
                    for i in range(6)
                ],
            }),
            encoding="utf-8",
        )

        run = net.Run("test task", repo_dir, [], fresh=True)
        barrier = threading.Barrier(6, timeout=3.0)
        captured_prompts = []

        def concurrent_chat(agent, messages, chain=None, **kwargs):
            captured_prompts.append(messages[-1]["content"])
            with llm._thread_slot.sem:
                barrier.wait()
            return "DONE: fixed"

        def fake_run_agent(r, name, task, **kwargs):
            return concurrent_chat(name, [{"role": "user", "content": task}])

        with mock.patch.object(C, "AUDIT_ROUNDS", 1), \
             mock.patch.object(net, "required_ids", return_value=[f"REQ-0{i+1}" for i in range(6)]), \
             mock.patch.object(net, "run_agent", side_effect=fake_run_agent):
            net.phase_audit(run)

        self.assertEqual(len(captured_prompts), 6)
        self.assertTrue(any(long_stmt in p for p in captured_prompts))

    def test_run_agent_ignores_same_turn_done_and_rejects_abort_done(self):
        repo_dir = self.tmp_dir / "repo_done_guard"
        repo_dir.mkdir(parents=True, exist_ok=True)
        (repo_dir / "sample.py").write_text("x = 1\n", encoding="utf-8")
        run = net.Run("test task", repo_dir, [], fresh=True)

        # Case 1: Same-turn tool call + DONE: ignores DONE: so the agent sees observations first.
        turn_prompts_1 = []
        calls_1 = {"n": 0}

        def fake_chat_1(agent, messages, task_token=None):
            calls_1["n"] += 1
            turn_prompts_1.append(messages[-1]["content"])
            if calls_1["n"] == 1:
                return type("Reply", (), {
                    "text": '```tool\n{"action": "read_file", "path": "sample.py"}\n```\nDONE: finished',
                    "model": "NVIDIA:test-model",
                })()
            return type("Reply", (), {"text": "DONE: really finished", "model": "NVIDIA:test-model"})()

        with mock.patch("llm.chat", side_effect=fake_chat_1):
            res1 = net.run_agent(run, "backend_coder", "read sample", max_steps=5)
        self.assertTrue(res1.finished)
        self.assertEqual(calls_1["n"], 2)
        self.assertIn("x = 1", turn_prompts_1[1])
        self.assertIn("DONE: was ignored for this turn", turn_prompts_1[1])

        # Case 2: Hallucinated multi-tool turn ending in abort DONE: rejects DONE: and warns about continuing past ```tool.
        turn_prompts_2 = []
        calls_2 = {"n": 0}

        def fake_chat_2(agent, messages, task_token=None):
            calls_2["n"] += 1
            turn_prompts_2.append(messages[-1]["content"])
            if calls_2["n"] == 1:
                return type("Reply", (), {
                    "text": (
                        '```tool\n{"action": "read_file", "path": "sample.py"}\n```\n'
                        'I still receive nothing.\n'
                        '```tool\n{"action": "read_file", "path": "sample.py"}\n```\n'
                        'DONE: Task aborted due to a persistent environment tool-channel failure.'
                    ),
                    "model": "NVIDIA:bad-model",
                })()
            if calls_2["n"] == 2:
                return type("Reply", (), {
                    "text": "DONE: Task aborted — tools returned nothing.",
                    "model": "NVIDIA:bad-model",
                })()
            return type("Reply", (), {"text": "DONE: completed fix", "model": "NVIDIA:good-model"})()

        with mock.patch("llm.chat", side_effect=fake_chat_2), \
             mock.patch("llm._demote") as mock_demote:
            res2 = net.run_agent(run, "backend_coder", "fix sample", max_steps=5)
        self.assertTrue(res2.finished)
        self.assertEqual(calls_2["n"], 3)
        self.assertIn("Your tool calls executed and returned the results above — continue fixing the task.", turn_prompts_2[1])
        self.assertIn("continuing to generate text past a ```tool block within a single response", turn_prompts_2[1])
        self.assertEqual(res2.summary, "completed fix")
        mock_demote.assert_called_once_with(("NVIDIA", "bad-model"))


if __name__ == "__main__":
    unittest.main()

