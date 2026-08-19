"""pareto-eval: multi-axis evaluation for LLM agents.

Quality, cost, and latency are reported together as a Pareto frontier rather
than collapsed into a single score. See pareto.py for the rationale.
"""

from .kappa import KappaResult, cohens_kappa
from .pareto import dominated_by, dominates, frontier
from .types import (
    COST_USD,
    DEFAULT_AXES,
    LATENCY_P95_MS,
    QUALITY,
    Axis,
    Direction,
    OperatingPoint,
    RunResult,
)

__version__ = "0.1.0"

__all__ = [
    "Axis", "Direction", "OperatingPoint", "RunResult",
    "QUALITY", "COST_USD", "LATENCY_P95_MS", "DEFAULT_AXES",
    "frontier", "dominates", "dominated_by",
    "cohens_kappa", "KappaResult",
]
