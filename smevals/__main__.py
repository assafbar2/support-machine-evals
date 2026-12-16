"""CLI entry point for support-machine-evals."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .backends import AnthropicBackend, CommandBackend, EvalBackend, MockBackend, OpenAICompatBackend
from .judge import HeuristicJudge, Judge, LLMJudge
from .report import render_html_report, render_markdown_report
from .runner import compare_runs, run_suite

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CASES = REPO_ROOT / "cases" / "support_machine_cases.json"
DEFAULT_RUBRIC = REPO_ROOT / "judges" / "v1_rubric.json"


def _make_backend(kind: str, model: str | None, base_url: str | None, cmd: str | None) -> EvalBackend:
    k = kind.lower()
    if k.startswith("mock"):
        mode = k.split(":", 1)[1] if ":" in k else "auto"
        return MockBackend(mode=mode)
    if k in ("openai", "openai-compat"):
        return OpenAICompatBackend(model=model or "gpt-4o-mini", base_url=base_url or "")
    if k == "anthropic":
        return AnthropicBackend(model=model or "claude-3-5-haiku-latest", base_url=base_url or "")
    if k in ("cmd", "command"):
        if not cmd:
            raise ValueError("--backend cmd requires --cmd")
        return CommandBackend(command=cmd)
    raise ValueError(f"Unknown backend '{kind}'. Expected mock[:auto|strong|naive|flaky], openai, anthropic, or cmd.")


def _make_judge(kind: str, rubric_path: Path, model: str | None, base_url: str | None, cmd: str | None) -> Judge:
    if kind.lower() == "heuristic":
        return HeuristicJudge(rubric_path)
    backend = _make_backend(kind, model=model, base_url=base_url, cmd=cmd)
    return LLMJudge(rubric_path, backend)


def _add_common_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--cases", type=Path, default=DEFAULT_CASES, help="Path to cases JSON file")
    p.add_argument("--rubric", type=Path, default=DEFAULT_RUBRIC, help="Path to versioned judge rubric JSON")
    p.add_argument("--backend", default="mock:auto", help="mock[:auto|strong|naive|flaky] | openai | anthropic | cmd")
    p.add_argument("--model", default=None, help="Model name for openai/anthropic backends")
    p.add_argument("--base-url", default=None, help="Base URL for OpenAI-compatible endpoints (OpenRouter, Ollama, vLLM)")
    p.add_argument("--cmd", default=None, help="Shell command for --backend cmd")
    p.add_argument("--judge", default="heuristic", help="heuristic | openai | anthropic | cmd")
    p.add_argument("--judge-model", default=None, help="Model name for LLM judge")
    p.add_argument("--judge-base-url", default=None, help="Base URL for LLM judge")
    p.add_argument("--trials", type=int, default=3, help="Number of trials per case (default: 3)")
    p.add_argument("--k", default="1,3", help="Comma-separated k values for pass@k and pass^k (default: 1,3)")
    p.add_argument("--only", default=None, help="Comma-separated case IDs (e.g. sm-03,sm-07)")
    p.add_argument("--out-json", type=Path, default=None, help="Write full run record JSON")
    p.add_argument("--out-md", type=Path, default=None, help="Write Markdown scorecard")
    p.add_argument("--out-html", type=Path, default=None, help="Write self-contained HTML scorecard")


def _write_outputs(record: dict, out_json: Path | None, out_md: Path | None, out_html: Path | None) -> None:
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    md = render_markdown_report(record)
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    if out_html:
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(render_html_report(record), encoding="utf-8")
    print(md)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="support-machine-evals",
        description="Minimal, visible eval harness for The Support Machine agent skills.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run the eval suite with or without a SKILL.md")
    _add_common_flags(run_p)
    run_p.add_argument("--skill", type=Path, default=None, help="Path to SKILL.md to load as system prompt")
    run_p.add_argument("--label", default="support-machine-run", help="Label for this run")

    cmp_p = sub.add_parser("compare", help="Compare baseline (no skill) vs skill-augmented run")
    _add_common_flags(cmp_p)
    cmp_p.add_argument("--skill", type=Path, required=True, help="Path to SKILL.md for candidate run")
    cmp_p.add_argument("--baseline-label", default="baseline", help="Label for baseline run")
    cmp_p.add_argument("--candidate-label", default="with-skill", help="Label for skill-augmented run")

    rep_p = sub.add_parser("report", help="Render Markdown and/or HTML from a saved JSON run record")
    rep_p.add_argument("input_json", type=Path, help="Saved run or comparison JSON file")
    rep_p.add_argument("--out-md", type=Path, default=None, help="Output Markdown path")
    rep_p.add_argument("--out-html", type=Path, default=None, help="Output HTML path")

    args = parser.parse_args(argv)

    if args.command == "report":
        record = json.loads(args.input_json.read_text(encoding="utf-8"))
        _write_outputs(record, None, args.out_md, args.out_html)
        return 0

    ks = [int(x.strip()) for x in args.k.split(",") if x.strip()]
    only = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else None
    backend = _make_backend(args.backend, args.model, args.base_url, args.cmd)
    judge = _make_judge(args.judge, args.rubric, args.judge_model or args.model, args.judge_base_url or args.base_url, args.cmd)

    if args.command == "run":
        record = run_suite(
            args.cases,
            backend,
            judge,
            skill_path=args.skill,
            trials=args.trials,
            k_values=ks,
            only_ids=only,
            label=args.label,
        )
        _write_outputs(record, args.out_json, args.out_md, args.out_html)
        return 0

    if args.command == "compare":
        baseline = run_suite(
            args.cases,
            backend,
            judge,
            skill_path=None,
            trials=args.trials,
            k_values=ks,
            only_ids=only,
            label=args.baseline_label,
        )
        candidate = run_suite(
            args.cases,
            backend,
            judge,
            skill_path=args.skill,
            trials=args.trials,
            k_values=ks,
            only_ids=only,
            label=args.candidate_label,
        )
        comp = compare_runs(baseline, candidate)
        _write_outputs(comp, args.out_json, args.out_md, args.out_html)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
