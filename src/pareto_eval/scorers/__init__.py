"""Scorer registry.

The registry is separate from the implementations so `suite.py` can check a
suite's `scorer:` names, their required fields, and their options BEFORE the
runner spends anything. Discovering at task 30 that task 31 names a scorer that
does not exist is a bill for nothing.

`implemented` is what keeps that honest during M1: `tool_call` and `llm_judge`
are part of the suite format and land in M2, so a suite naming them loads
cleanly and is refused at execution rather than being quietly skipped.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..types import Output
from . import exact_match, llm_judge, tool_call

Scorer = Callable[[Output, Mapping[str, Any]], float]
Validator = Callable[[Mapping[str, Any]], None]


@dataclass(frozen=True)
class ScorerSpec:
    name: str
    required_fields: tuple[str, ...]
    implemented: bool
    summary: str
    # Deferred scorers need a model, so they cannot run inline during the eval.
    # The runner leaves their rows unscored and `pareto-eval judge` fills them in.
    deferred: bool = False
    score: Scorer | None = None
    validate: Validator | None = None


SCORERS: dict[str, ScorerSpec] = {
    "exact_match": ScorerSpec(
        name="exact_match",
        required_fields=("expected",),
        implemented=True,
        summary="Output equals `expected` after the declared normalisation.",
        score=exact_match.score,
        validate=exact_match.validate,
    ),
    "tool_call": ScorerSpec(
        name="tool_call",
        required_fields=("expected_tool",),
        implemented=True,
        summary="Correct tool, correct arguments; binary, any matching call counts.",
        score=tool_call.score,
        validate=tool_call.validate,
    ),
    "llm_judge": ScorerSpec(
        name="llm_judge",
        required_fields=("rubric",),
        implemented=True,
        deferred=True,
        summary="Rubric-driven judge; separate pass, and gated on calibration.",
        validate=llm_judge.validate,
    ),
}


def known_scorers() -> list[str]:
    return sorted(SCORERS)


def spec_for(name: str) -> ScorerSpec:
    try:
        return SCORERS[name]
    except KeyError as exc:
        raise ValueError(f"unknown scorer {name!r}; known scorers: {known_scorers()}") from exc


def score_with(name: str, output: Output, expectation: Mapping[str, Any]) -> float:
    """Run a scorer, refusing rather than approximating an unbuilt one."""
    spec = spec_for(name)
    if spec.deferred:
        raise ValueError(
            f"scorer {name!r} cannot score inline: {llm_judge.deferred_reason()}. "
            "The runner leaves its rows unscored rather than calling this."
        )
    if spec.score is None:
        raise ValueError(
            f"scorer {name!r} is declared but not implemented yet ({spec.summary}). "
            "Tasks using it cannot be scored, and skipping them would produce an "
            "operating point over a different set of tasks than the others."
        )
    return spec.score(output, expectation)
