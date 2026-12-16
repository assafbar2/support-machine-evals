"""Orchestrates eval runs, pass@k / pass^k metrics, and baseline-vs-skill comparisons."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

from .backends import EvalBackend
from .checks import evaluate_function_checks
from .judge import Judge
from .metrics import pass_at_k, pass_pow_k


def load_cases(cases_path: Path, only_ids: list[str] | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data = json.loads(cases_path.read_text(encoding="utf-8"))
    cases = list(data["cases"])
    if only_ids:
        wanted = set(only_ids)
        cases = [c for c in cases if c["id"] in wanted or str(c.get("source_id")) in wanted]
        if not cases:
            raise ValueError(f"No cases matched filter: {only_ids}")
    return data, cases


def run_suite(
    cases_path: Path,
    backend: EvalBackend,
    judge: Judge,
    *,
    skill_path: Path | None = None,
    trials: int = 3,
    k_values: list[int] | None = None,
    only_ids: list[str] | None = None,
    label: str = "run",
) -> dict[str, Any]:
    if trials < 1:
        raise ValueError("trials must be >= 1")
    ks = sorted({k for k in (k_values or [1, min(3, trials)]) if 1 <= k <= trials})

    suite_meta, cases = load_cases(cases_path, only_ids=only_ids)
    system_prompt = ""
    skill_sha256 = None
    if skill_path is not None:
        raw_skill = skill_path.read_bytes()
        system_prompt = raw_skill.decode("utf-8")
        skill_sha256 = hashlib.sha256(raw_skill).hexdigest()[:12]

    case_results: list[dict[str, Any]] = []
    disagreements = 0
    total_trials = 0

    for case in cases:
        trial_records: list[dict[str, Any]] = []
        check_passes = 0
        judge_passes = 0
        combined_passes = 0

        for trial_idx in range(trials):
            response = backend.generate(case["prompt"], system_prompt, case, trial_idx)
            check = evaluate_function_checks(case, response)
            verdict = judge.score(case, response, check)
            combined = check.passed and verdict.passed

            if check.passed:
                check_passes += 1
            if verdict.passed:
                judge_passes += 1
            if combined:
                combined_passes += 1
            if verdict.disagrees_with_checks:
                disagreements += 1
            total_trials += 1

            trial_records.append({
                "trial": trial_idx + 1,
                "response": response,
                "function_check": check.to_dict(),
                "judge": verdict.to_dict(),
                "combined_pass": combined,
            })

        metrics = {
            f"pass@{k}": round(pass_at_k(trials, combined_passes, k), 4) for k in ks
        }
        metrics.update({
            f"pass^{k}": round(pass_pow_k(trials, combined_passes, k), 4) for k in ks
        })

        case_results.append({
            "id": case["id"],
            "source_id": case.get("source_id"),
            "category": case.get("category", "general"),
            "prompt": case["prompt"],
            "expected_output": case["expected_output"],
            "trials": trial_records,
            "check_pass_count": check_passes,
            "judge_pass_count": judge_passes,
            "combined_pass_count": combined_passes,
            "metrics": metrics,
        })

    n_cases = len(case_results)
    summary_metrics: dict[str, float] = {}
    for key in case_results[0]["metrics"].keys():
        summary_metrics[key] = round(sum(c["metrics"][key] for c in case_results) / n_cases, 4)

    summary = {
        "cases": n_cases,
        "trials_per_case": trials,
        "total_trials": total_trials,
        "check_pass_rate": round(sum(c["check_pass_count"] for c in case_results) / total_trials, 4),
        "judge_pass_rate": round(sum(c["judge_pass_count"] for c in case_results) / total_trials, 4),
        "combined_pass_rate": round(sum(c["combined_pass_count"] for c in case_results) / total_trials, 4),
        "judge_check_disagreements": disagreements,
        "metrics": summary_metrics,
    }

    return {
        "schema_version": "1.0",
        "label": label,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "suite": suite_meta.get("suite", "the-support-machine"),
        "source": suite_meta.get("source"),
        "backend": backend.name,
        "skill_path": str(skill_path) if skill_path else None,
        "skill_sha256": skill_sha256,
        "judge": {
            "id": judge.judge_id,
            "sha256": judge.judge_sha256,
            "model": judge.judge_model,
        },
        "summary": summary,
        "cases": case_results,
    }


def compare_runs(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Produce a structured baseline-vs-skill comparison delta."""
    base_by_id = {c["id"]: c for c in baseline["cases"]}
    deltas: list[dict[str, Any]] = []
    improved = 0
    regressed = 0
    unchanged = 0

    for cand in candidate["cases"]:
        cid = cand["id"]
        base = base_by_id.get(cid)
        if not base:
            continue
        b_p1 = base["metrics"].get("pass@1", 0.0)
        c_p1 = cand["metrics"].get("pass@1", 0.0)
        diff = round(c_p1 - b_p1, 4)
        if diff > 0:
            improved += 1
        elif diff < 0:
            regressed += 1
        else:
            unchanged += 1
        deltas.append({
            "id": cid,
            "category": cand["category"],
            "baseline_pass@1": b_p1,
            "candidate_pass@1": c_p1,
            "delta_pass@1": diff,
        })

    return {
        "schema_version": "1.0",
        "baseline_label": baseline["label"],
        "candidate_label": candidate["label"],
        "baseline_summary": baseline["summary"],
        "candidate_summary": candidate["summary"],
        "improved_cases": improved,
        "regressed_cases": regressed,
        "unchanged_cases": unchanged,
        "case_deltas": deltas,
        "baseline": baseline,
        "candidate": candidate,
    }
