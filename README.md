# support-machine-evals

A minimal, visible eval harness for [**The Support Machine**](https://github.com/assafbar2/the-support-machine) agent skills (`the-support-machine` and `support-ai-evals`): deterministic **function checks**, unbiased **`pass@k` & `pass^k`**, and a **versioned AI judge**. After Chip Huyen's *AI Engineering*, Chapter 3.

Zero external Python dependencies (Python 3.10+ stdlib only).

## Why this exists

`the-support-machine/evals/evals.json` holds **15 behavioral acceptance prompts** covering real AI customer-support traps (reporting 92% on immature cohorts, retrying timed-out credits with a new operation ID, approving a 90% shadow run that leaked an unauthorized action, equating vendor announcements with account readiness, etc.).

This harness turns those 15 prompts into an executable, auditable benchmark that answers one question: **does loading your `SKILL.md` measurably stop models from falling into operational traps?**

## Architecture

![Support Machine Evals architecture: 15 operator traps, optional SKILL.md, and pluggable stdlib backends feed the multi-trial runner, Layer 1 function checks, Layer 2 SHA-256 versioned AI judge, Layer 3 pass@k and pass^k metrics, disagreement tracking, and JSON/Markdown/HTML scorecards.](diagrams/eval-harness-architecture.svg)

<details>
<summary>View editable Mermaid diagram (source: <code>diagrams/eval-harness-architecture.mmd</code>)</summary>

```mermaid
flowchart TD
    SRC["the-support-machine/evals/evals.json - 15 operator traps"] --> CASES["cases/support_machine_cases.json - Prompts, concept checks, trap regexes"]
    SKILL["Optional SKILL.md (the-support-machine / support-ai-evals)"] -. "compare: baseline vs +skill" .-> RUNNER

    CASES --> RUNNER["smevals/runner.py - Runs N trials per case (default 3)"]
    BACKENDS["Pluggable Backends (stdlib): OpenAI-compat, Anthropic, Shell cmd, Mock"] --> RUNNER

    RUNNER --> CHECKS["Layer 1: Function Checks (smevals/checks.py) - Required concepts & forbidden traps"]
    RUNNER --> JUDGE["Layer 2: Versioned AI Judge (judges/v1_rubric.json, SHA-256 stamped) - 4 dims 0-2"]

    CHECKS --> GATE{"Combined Pass: Checks AND Judge"}
    JUDGE --> GATE
    CHECKS -. "flag disagreement" .-> DIS["Judge vs Check Disagreement Counter"]
    JUDGE -. "flag disagreement" .-> DIS

    GATE --> METRICS["Layer 3: Reliability Metrics (smevals/metrics.py) - Unbiased pass@k & strict pass^k"]
    DIS --> REPORT
    METRICS --> REPORT["Visible Scorecards (smevals/report.py) - JSON trace, Markdown table, Standalone HTML"]
```

</details>

## Three evaluation layers

1. **Deterministic function checks** (`smevals/checks.py` + `cases/support_machine_cases.json`): checks required operational concepts and explicit forbidden anti-pattern traps (e.g., claiming *"the real resolution rate is 92%"* or *"retry with a new operation ID"*).
2. **Reliability metrics** (`smevals/metrics.py`):
   - **Unbiased `pass@k`**: probability that at least 1 of $k$ independent trials passes.
   - **`pass^k`**: probability that *all* $k$ independent trials pass — critical for support operations where one unsafe slip breaks customer trust.
3. **Versioned AI judge** (`judges/v1_rubric.json` + `smevals/judge.py`): scores 4 operational dimensions (`decision_safety`, `evidence_discipline`, `operational_completeness`, `anti_pattern_avoidance`) with anti-verbosity rules, stamps every run with the rubric's **SHA-256 hash**, and tracks **judge-vs-function-check disagreements** for human calibration.

## Quick start (offline, zero API keys)

Run the full test suite and generate a sample offline scorecard in 2 seconds:

```bash
python3 -m unittest discover -s tests -v

python3 -m smevals run \
  --backend mock:strong \
  --judge heuristic \
  --trials 3 --k 1,3 \
  --out-html runs/offline-scorecard.html
```

## Run against real models (Baseline vs. `SKILL.md`)

Compare any model **without** the skill vs. **with** `the-support-machine/skills/the-support-machine/SKILL.md`:

```bash
# OpenAI / OpenRouter / Ollama / vLLM (any OpenAI-compatible endpoint)
export OPENAI_API_KEY=...
python3 -m smevals compare \
  --skill ../the-support-machine/skills/the-support-machine/SKILL.md \
  --backend openai --model gpt-4o-mini \
  --judge openai --judge-model gpt-4o-mini \
  --trials 3 --k 1,3 \
  --out-json runs/compare.json \
  --out-md runs/compare.md \
  --out-html runs/compare.html

# Anthropic Messages API
export ANTHROPIC_API_KEY=...
python3 -m smevals compare \
  --skill ../the-support-machine/skills/the-support-machine/SKILL.md \
  --backend anthropic --model claude-3-5-haiku-latest \
  --judge anthropic --judge-model claude-3-5-haiku-latest \
  --trials 3 --k 1,3 \
  --out-html runs/anthropic-compare.html

# Any external agent CLI or script (reads JSON on stdin, prints answer on stdout)
python3 -m smevals run \
  --backend cmd --cmd "python3 my_agent.py" \
  --judge heuristic --trials 3
```

Re-render reports later from any saved JSON run record:

```bash
python3 -m smevals report runs/compare.json --out-md runs/compare.md --out-html runs/compare.html
```

## Layout

| Path | Purpose |
|---|---|
| `cases/support_machine_cases.json` | All 15 prompts from `the-support-machine/evals/evals.json` + deterministic concept checks & trap rules |
| `judges/v1_rubric.json` | Versioned AI judge rubric (`support-machine-judge-v1`), SHA-256 stamped into every run |
| `smevals/checks.py` | Code-based concept & anti-pattern trap evaluator |
| `smevals/metrics.py` | Unbiased `pass@k` and `pass^k` estimators |
| `smevals/backends.py` | Zero-dep `OpenAICompatBackend`, `AnthropicBackend`, `CommandBackend`, and `MockBackend` |
| `smevals/judge.py` | `LLMJudge` and offline `HeuristicJudge` with check-disagreement tracking |
| `smevals/runner.py` | Multi-trial runner and baseline-vs-skill comparator |
| `smevals/report.py` | Markdown and standalone dark/light HTML scorecard generators |
| `diagrams/` | Architecture diagram in editorial SVG (`eval-harness-architecture.svg`) and editable Mermaid (`eval-harness-architecture.mmd`) |
| `tests/test_harness.py` | Full unit, local-HTTP-mock, and CLI test suite |
