"""pareto-eval: multi-axis evaluation for LLM agents.

Quality, cost, and latency are reported together as a Pareto frontier rather
than collapsed into a single score. See pareto.py for the rationale.
"""

from .aggregate import aggregate, aggregate_all
from .calibration import (
    CalibrationResult,
    HumanBaseline,
    Verdict,
    calibrate,
    human_baseline,
)
from .kappa import KappaResult, cohens_kappa
from .pareto import dominated_by, dominates, frontier
from .pricing import Price, PriceTable, default_price_table, load_price_table
from .runner import Run, RunAborted, read_results, run_suite
from .suite import Suite, Task, Variant, load_suite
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
from .version import __version__

__all__ = [
    "__version__",
    "Axis", "Direction", "OperatingPoint", "RunResult",
    "QUALITY", "COST_USD", "LATENCY_P95_MS", "DEFAULT_AXES",
    "frontier", "dominates", "dominated_by",
    "cohens_kappa", "KappaResult",
    "calibrate", "human_baseline", "CalibrationResult", "HumanBaseline", "Verdict",
    "Price", "PriceTable", "default_price_table", "load_price_table",
    "Suite", "Task", "Variant", "load_suite",
    "aggregate", "aggregate_all",
    "Run", "RunAborted", "run_suite", "read_results",
]
