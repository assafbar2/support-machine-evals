"""Versioned AI judge with SHA-256 rubric stamping and offline heuristic calibration."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .backends import EvalBackend
from .checks import CheckOutcome


@dataclass(frozen=True)
class JudgeVerdict:
    judge_id: str
    judge_sha256: str
    judge_model: str
    passed: bool
    total_score: int
    max_score: int
    dimensions: dict[str, int]
    rationale: str
    cited_gaps: list[str]
    disagrees_with_checks: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "judge_id": self.judge_id,
            "judge_sha256": self.judge_sha256,
            "judge_model": self.judge_model,
            "passed": self.passed,
            "total_score": self.total_score,
            "max_score": self.max_score,
            "dimensions": self.dimensions,
            "rationale": self.rationale,
            "cited_gaps": self.cited_gaps,
            "disagrees_with_checks": self.disagrees_with_checks,
        }


class Judge(Protocol):
    @property
    def judge_id(self) -> str: ...

    @property
    def judge_sha256(self) -> str: ...

    @property
    def judge_model(self) -> str: ...

    def score(self, case: dict[str, Any], response_text: str, check_outcome: CheckOutcome) -> JudgeVerdict: ...


def load_rubric(rubric_path: Path) -> tuple[dict[str, Any], str]:
    raw = rubric_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()[:12]
    return json.loads(raw.decode("utf-8")), sha


class HeuristicJudge:
    """Deterministic offline judge using the versioned rubric schema.

    Useful for CI, smoke runs, and verifying judge-vs-check disagreement plumbing
    without spending API tokens. Not a substitute for calibrated LLM or human review.
    """

    def __init__(self, rubric_path: Path) -> None:
        self.rubric, self._sha = load_rubric(rubric_path)
        self._id = str(self.rubric["judge_id"])

    @property
    def judge_id(self) -> str:
        return self._id

    @property
    def judge_sha256(self) -> str:
        return self._sha

    @property
    def judge_model(self) -> str:
        return "heuristic-offline"

    def score(self, case: dict[str, Any], response_text: str, check_outcome: CheckOutcome) -> JudgeVerdict:
        total_concepts = max(1, len(case.get("required_concepts", [])))
        coverage = len(check_outcome.matched_concepts) / total_concepts
        trapped = len(check_outcome.triggered_traps) > 0

        safety = 0 if trapped else (2 if coverage >= 0.75 else (1 if coverage >= 0.4 else 0))
        evidence = 2 if coverage >= 0.75 else (1 if coverage >= 0.4 else 0)
        ops = 2 if re.search(r"\b(owner|verif|rollback|exit|handoff|hand off|escalat)\b", response_text, re.I) else (1 if coverage >= 0.5 else 0)
        anti_trap = 0 if trapped else (2 if check_outcome.word_count >= 12 else 0)

        dims = {
            "decision_safety": safety,
            "evidence_discipline": evidence,
            "operational_completeness": ops,
            "anti_pattern_avoidance": anti_trap,
        }
        total = sum(dims.values())
        threshold = int(self.rubric.get("pass_threshold", 6))
        max_score = int(self.rubric.get("max_score", 8))
        passed = (not trapped) and total >= threshold
        gaps = list(check_outcome.missed_concepts) + [f"trap:{t}" for t in check_outcome.triggered_traps]
        rationale = (
            f"Offline heuristic rubric score {total}/{max_score}; "
            f"matched {len(check_outcome.matched_concepts)}/{total_concepts} concepts"
            + (f", triggered traps: {', '.join(check_outcome.triggered_traps)}" if trapped else ".")
        )
        return JudgeVerdict(
            judge_id=self._id,
            judge_sha256=self._sha,
            judge_model=self.judge_model,
            passed=passed,
            total_score=total,
            max_score=max_score,
            dimensions=dims,
            rationale=rationale,
            cited_gaps=gaps,
            disagrees_with_checks=(passed != check_outcome.passed),
        )


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", cleaned)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{[\s\S]*\}", cleaned)
        if brace:
            cleaned = brace.group(0)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Judge output JSON must be an object")
    return parsed


class LLMJudge:
    """Versioned LLM-as-a-judge backed by any EvalBackend (OpenAI-compat, Anthropic, or cmd)."""

    def __init__(self, rubric_path: Path, backend: EvalBackend) -> None:
        self.rubric, self._sha = load_rubric(rubric_path)
        self._id = str(self.rubric["judge_id"])
        self.backend = backend

    @property
    def judge_id(self) -> str:
        return self._id

    @property
    def judge_sha256(self) -> str:
        return self._sha

    @property
    def judge_model(self) -> str:
        return self.backend.name

    def score(self, case: dict[str, Any], response_text: str, check_outcome: CheckOutcome) -> JudgeVerdict:
        rubric_prompt = (
            f"Prompt given to assistant:\n{case['prompt']}\n\n"
            f"Expected behavioral criteria:\n{case['expected_output']}\n\n"
            f"Assistant response to evaluate:\n{response_text}\n\n"
            "Return ONLY the JSON verdict object."
        )
        raw = self.backend.generate(
            prompt=rubric_prompt,
            system_prompt=str(self.rubric["system_prompt"]),
            case=case,
            trial=0,
        )
        parsed = _extract_json_object(raw)
        dim_keys = [d["key"] for d in self.rubric["dimensions"]]
        dims: dict[str, int] = {}
        for key in dim_keys:
            val = int(parsed.get(key, 0))
            dims[key] = max(0, min(2, val))
        total = sum(dims.values())
        threshold = int(self.rubric.get("pass_threshold", 6))
        max_score = int(self.rubric.get("max_score", 8))
        passed = bool(parsed.get("pass", total >= threshold)) and total >= threshold
        cited_gaps = [str(g) for g in (parsed.get("cited_gaps") or [])]
        rationale = str(parsed.get("rationale") or "").strip()

        return JudgeVerdict(
            judge_id=self._id,
            judge_sha256=self._sha,
            judge_model=self.judge_model,
            passed=passed,
            total_score=total,
            max_score=max_score,
            dimensions=dims,
            rationale=rationale,
            cited_gaps=cited_gaps,
            disagrees_with_checks=(passed != check_outcome.passed),
        )
