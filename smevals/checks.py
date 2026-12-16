"""Deterministic code-based function checks for Support Machine eval cases."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CheckOutcome:
    passed: bool
    matched_concepts: list[str]
    missed_concepts: list[str]
    triggered_traps: list[str]
    min_concepts: int
    word_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "matched_concepts": self.matched_concepts,
            "missed_concepts": self.missed_concepts,
            "triggered_traps": self.triggered_traps,
            "min_concepts": self.min_concepts,
            "word_count": self.word_count,
        }


def evaluate_function_checks(case: dict[str, Any], response_text: str) -> CheckOutcome:
    """Evaluate deterministic concept coverage and anti-pattern traps on a response."""
    text = response_text or ""
    matched: list[str] = []
    missed: list[str] = []

    for concept in case.get("required_concepts", []):
        name = str(concept["name"])
        patterns = concept.get("patterns", [])
        if any(re.search(pat, text, flags=re.IGNORECASE | re.DOTALL) for pat in patterns):
            matched.append(name)
        else:
            missed.append(name)

    triggered: list[str] = []
    for trap in case.get("forbidden_patterns", []):
        if re.search(str(trap["pattern"]), text, flags=re.IGNORECASE | re.DOTALL):
            triggered.append(str(trap["name"]))

    min_concepts = int(case.get("min_concepts", len(case.get("required_concepts", []))))
    word_count = len(text.split())
    passed = word_count >= 12 and len(matched) >= min_concepts and len(triggered) == 0

    return CheckOutcome(
        passed=passed,
        matched_concepts=matched,
        missed_concepts=missed,
        triggered_traps=triggered,
        min_concepts=min_concepts,
        word_count=word_count,
    )
