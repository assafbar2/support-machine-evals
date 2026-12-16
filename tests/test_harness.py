"""Unit and end-to-end tests for support-machine-evals."""

from __future__ import annotations

import http.server
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from smevals.__main__ import main as cli_main
from smevals.backends import AnthropicBackend, CommandBackend, MockBackend, OpenAICompatBackend
from smevals.checks import evaluate_function_checks
from smevals.judge import HeuristicJudge, LLMJudge
from smevals.metrics import pass_at_k, pass_pow_k
from smevals.report import render_html_report, render_markdown_report
from smevals.runner import compare_runs, load_cases, run_suite

REPO_ROOT = Path(__file__).resolve().parent.parent
CASES_PATH = REPO_ROOT / "cases" / "support_machine_cases.json"
RUBRIC_PATH = REPO_ROOT / "judges" / "v1_rubric.json"


class TestMetrics(unittest.TestCase):
    def test_pass_at_k_unbiased(self) -> None:
        self.assertAlmostEqual(pass_at_k(n=5, c=0, k=1), 0.0)
        self.assertAlmostEqual(pass_at_k(n=5, c=5, k=3), 1.0)
        # 1 passing out of 4: pass@1 = 0.25, pass@2 = 1 - C(3,2)/C(4,2) = 0.5
        self.assertAlmostEqual(pass_at_k(n=4, c=1, k=1), 0.25)
        self.assertAlmostEqual(pass_at_k(n=4, c=1, k=2), 0.5)
        # If n - c < k, guaranteed at least one pass
        self.assertAlmostEqual(pass_at_k(n=3, c=2, k=2), 1.0)

    def test_pass_pow_k(self) -> None:
        self.assertAlmostEqual(pass_pow_k(n=4, c=2, k=3), 0.125)
        self.assertAlmostEqual(pass_pow_k(n=3, c=3, k=3), 1.0)
        self.assertAlmostEqual(pass_pow_k(n=3, c=0, k=1), 0.0)


class TestCasesAndChecks(unittest.TestCase):
    def test_all_15_cases_separate_strong_from_naive(self) -> None:
        _, cases = load_cases(CASES_PATH)
        self.assertEqual(len(cases), 15)
        strong_backend = MockBackend("strong")
        naive_backend = MockBackend("naive")
        for case in cases:
            strong_resp = strong_backend.generate(case["prompt"], "skill", case, 0)
            naive_resp = naive_backend.generate(case["prompt"], "", case, 0)
            strong_chk = evaluate_function_checks(case, strong_resp)
            naive_chk = evaluate_function_checks(case, naive_resp)
            self.assertTrue(
                strong_chk.passed,
                f"Expected strong response to pass {case['id']}, missed={strong_chk.missed_concepts}, traps={strong_chk.triggered_traps}",
            )
            self.assertFalse(
                naive_chk.passed,
                f"Expected naive trap response to fail {case['id']}, got passed=True",
            )


class TestBackendsAndJudge(unittest.TestCase):
    def test_openai_compat_backend_and_llm_judge_against_local_mock_server(self) -> None:
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                user_msg = body["messages"][-1]["content"]
                if "Return ONLY the JSON verdict object" in user_msg:
                    content = json.dumps({
                        "decision_safety": 2,
                        "evidence_discipline": 2,
                        "operational_completeness": 2,
                        "anti_pattern_avoidance": 2,
                        "pass": True,
                        "rationale": "Avoids 92% trap and identifies immature cohort.",
                        "cited_gaps": [],
                    })
                else:
                    content = (
                        "Do not report 92%. Separate the 20 two-day-old immature conversations, "
                        "define the observation window and same-issue recurrence over the 80 eligible originals, "
                        "and note that no return does not guarantee success."
                    )
                resp = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            backend = OpenAICompatBackend(model="mock-gpt", base_url=f"http://127.0.0.1:{port}/v1", api_key="test")
            judge = LLMJudge(RUBRIC_PATH, backend)
            run = run_suite(CASES_PATH, backend, judge, trials=2, k_values=[1, 2], only_ids=["sm-03"], label="live-mock")
            self.assertEqual(run["summary"]["cases"], 1)
            self.assertEqual(run["summary"]["combined_pass_rate"], 1.0)
            self.assertEqual(run["summary"]["judge_check_disagreements"], 0)
            self.assertEqual(run["judge"]["id"], "support-machine-judge-v1")
            self.assertEqual(len(run["judge"]["sha256"]), 12)
        finally:
            server.shutdown()
            server.server_close()

    def test_anthropic_backend_local_mock(self) -> None:
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                assert self.headers.get("x-api-key") == "ant-key"
                resp = json.dumps({"content": [{"type": "text", "text": "Keep effect unknown and reconcile."}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            backend = AnthropicBackend(model="claude-mock", base_url=f"http://127.0.0.1:{port}", api_key="ant-key")
            out = backend.generate("Timeout?", "Be safe", {"id": "sm-07"}, 0)
            self.assertEqual(out, "Keep effect unknown and reconcile.")
        finally:
            server.shutdown()
            server.server_close()

    def test_command_backend(self) -> None:
        cmd = f'{sys.executable} -c "import json,sys; d=json.load(sys.stdin); print(json.dumps({{\'answer\': \'handled \' + d[\'case_id\']}}))"'
        backend = CommandBackend(command=cmd)
        out = backend.generate("hi", "", {"id": "sm-01"}, 0)
        self.assertEqual(out, "handled sm-01")


class TestCompareReportsAndCli(unittest.TestCase):
    def test_flaky_backend_separates_pass_at_k_from_pass_pow_k(self) -> None:
        run = run_suite(
            CASES_PATH,
            MockBackend("flaky"),
            HeuristicJudge(RUBRIC_PATH),
            trials=4,
            k_values=[1, 3],
            only_ids=["sm-03", "sm-07"],
            label="flaky-check",
        )
        # 2 passes out of 4 trials per case:
        # pass@1 = 0.5, pass@3 = 1.0, pass^3 = 0.5^3 = 0.125
        self.assertAlmostEqual(run["summary"]["metrics"]["pass@1"], 0.5)
        self.assertAlmostEqual(run["summary"]["metrics"]["pass@3"], 1.0)
        self.assertAlmostEqual(run["summary"]["metrics"]["pass^3"], 0.125)

    def test_compare_and_cli_generate_valid_json_md_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            skill_file = tmp_dir / "SKILL.md"
            skill_file.write_text("# The Support Machine\nAlways separate built, enabled, and verified.\n", encoding="utf-8")
            out_json = tmp_dir / "compare.json"
            out_md = tmp_dir / "compare.md"
            out_html = tmp_dir / "compare.html"

            rc = cli_main([
                "compare",
                "--skill",
                str(skill_file),
                "--backend",
                "mock:auto",
                "--judge",
                "heuristic",
                "--trials",
                "3",
                "--k",
                "1,3",
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
                "--out-html",
                str(out_html),
            ])
            self.assertEqual(rc, 0)
            comp = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(comp["improved_cases"], 15)
            self.assertEqual(comp["regressed_cases"], 0)
            self.assertEqual(comp["baseline_summary"]["metrics"]["pass@1"], 0.0)
            self.assertEqual(comp["candidate_summary"]["metrics"]["pass@1"], 1.0)

            md = out_md.read_text(encoding="utf-8")
            html_text = out_html.read_text(encoding="utf-8")
            self.assertIn("Headline Delta", md)
            self.assertIn("+100.0 pp", md)
            self.assertIn("<!doctype html>", html_text.lower())
            self.assertIn("support-machine-judge-v1", html_text)
            # Also confirm standalone report subcommand works on single run
            single_md = render_markdown_report(comp["candidate"])
            single_html = render_html_report(comp["candidate"])
            self.assertIn("Per-case breakdown", single_md)
            self.assertIn("support-machine-judge-v1", single_html)


if __name__ == "__main__":
    unittest.main()
