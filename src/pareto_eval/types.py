"""Core value types.

An evaluation produces one `RunResult` per (variant, task). Aggregating those
per variant gives an `OperatingPoint` -- a single (quality, cost, latency)
coordinate that can be compared against every other variant's point.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Direction(Enum):
    """Which way is better on an axis."""

    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


@dataclass(frozen=True)
class Axis:
    """One dimension of the operating point."""

    name: str
    direction: Direction

    def better(self, a: float, b: float) -> bool:
        """True when `a` is strictly better than `b` on this axis."""
        return a > b if self.direction is Direction.MAXIMIZE else a < b

    def at_least_as_good(self, a: float, b: float) -> bool:
        return a >= b if self.direction is Direction.MAXIMIZE else a <= b


# The three axes every agent trades off against. Quality up, cost and latency
# down. Adding a fourth axis (e.g. tokens, tool calls) requires no algorithm
# change -- dominance is defined over an arbitrary axis list.
QUALITY = Axis("quality", Direction.MAXIMIZE)
COST_USD = Axis("cost_usd", Direction.MINIMIZE)
LATENCY_P95_MS = Axis("latency_p95_ms", Direction.MINIMIZE)

DEFAULT_AXES: tuple[Axis, ...] = (QUALITY, COST_USD, LATENCY_P95_MS)


@dataclass(frozen=True)
class ToolSpec:
    """A tool the model may call. Translated per provider at the seam."""

    name: str
    description: str
    input_schema: Mapping[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """A call the model actually made."""

    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Output:
    """What a scorer sees.

    Deliberately not the provider's `Completion`: scorers must not depend on
    the provider layer, and this is the serialisable subset that can be rebuilt
    from a persisted row, so re-scoring without re-running stays possible.
    """

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass
class RunResult:
    """One variant's attempt at one task."""

    variant_id: str
    task_id: str
    output: str
    # None means not scored yet: a deferred scorer (llm_judge) owns this row and
    # `pareto-eval judge` fills it in. Aggregation refuses until it does.
    score: float | None    # 0.0 - 1.0, from a scorer
    cost_usd: float
    latency_ms: float
    tokens_in: int = 0
    tokens_out: int = 0
    error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OperatingPoint:
    """A variant's aggregate position in evaluation space.

    This is the unit the Pareto frontier is computed over. One variant, one
    point, however many tasks went into it.
    """

    variant_id: str
    values: dict[str, float]
    n_tasks: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def get(self, axis: Axis) -> float:
        try:
            return self.values[axis.name]
        except KeyError as exc:
            raise KeyError(
                f"operating point {self.variant_id!r} is missing axis {axis.name!r}; "
                f"has {sorted(self.values)}"
            ) from exc
