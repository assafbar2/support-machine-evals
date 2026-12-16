"""Minimal, visible eval harness for The Support Machine agent skills."""

from .checks import CheckOutcome, evaluate_function_checks
from .metrics import pass_at_k, pass_pow_k

__all__ = ["CheckOutcome", "evaluate_function_checks", "pass_at_k", "pass_pow_k"]
__version__ = "0.1.0"
