"""Did the model call the right tool with the right arguments?

BINARY, AND THE DETAIL LIVES IN THE ROW
---------------------------------------
"Called the wrong tool" and "called the right tool with wrong arguments" are
genuinely different failures, and it is tempting to give the second partial
credit. That would fold two distinct outcomes into one number, which is the
mistake this whole project exists to avoid -- so the score stays binary and the
actual calls are persisted on the run row, where the distinction survives and
can be looked at.

ARGUMENTS MATCH ON WHAT YOU ASKED ABOUT
---------------------------------------
`expected_args` is a subset check by default: the keys you name must match, and
anything else the model passed is ignored. A task that cares about extra
arguments says `exact_args: true`. Normalisation of string values is declared
exactly as it is for exact_match, for the same reason -- a quiet `.lower()`
turns a wrong answer into a right one.

ANY MATCHING CALL COUNTS
------------------------
A model that calls three tools, one of them correctly, has done the thing the
task asked. The number of calls it made is recorded on the row rather than
folded into the score.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..types import Output, ToolCall
from .exact_match import DEFAULT_NORMALIZE, NORMALISERS, normalize


def validate(expectation: Mapping[str, Any]) -> None:
    """Reject a malformed expectation at suite-load time, not mid-run."""
    tool = expectation.get("expected_tool")
    if not isinstance(tool, str) or not tool.strip():
        raise ValueError(f"'expected_tool' must be a non-empty string, got {tool!r}")

    args = expectation.get("expected_args")
    if args is not None and not isinstance(args, Mapping):
        raise ValueError(f"'expected_args' must be a mapping, got {type(args).__name__}")

    exact = expectation.get("exact_args", False)
    if not isinstance(exact, bool):
        raise ValueError(f"'exact_args' must be true or false, got {exact!r}")

    steps = expectation.get("normalize", DEFAULT_NORMALIZE)
    if isinstance(steps, str) or not isinstance(steps, Sequence):
        raise ValueError(f"'normalize' must be a list of step names, got {steps!r}")
    unknown = [s for s in steps if s not in NORMALISERS]
    if unknown:
        raise ValueError(
            f"unknown normalize step(s) {unknown}; known steps: {sorted(NORMALISERS)}"
        )


def score(output: Output, expectation: Mapping[str, Any]) -> float:
    """1.0 when some call matches the expectation, 0.0 otherwise."""
    expected_tool = expectation["expected_tool"]
    expected_args = expectation.get("expected_args") or {}
    exact = bool(expectation.get("exact_args", False))
    steps = tuple(expectation.get("normalize", DEFAULT_NORMALIZE))

    return float(
        any(
            call.name == expected_tool and _args_match(call, expected_args, exact, steps)
            for call in output.tool_calls
        )
    )


def _args_match(
    call: ToolCall,
    expected: Mapping[str, Any],
    exact: bool,
    steps: Sequence[str],
) -> bool:
    if exact and set(call.arguments) != set(expected):
        return False
    return all(
        key in call.arguments and _values_match(call.arguments[key], want, steps)
        for key, want in expected.items()
    )


def _values_match(got: Any, want: Any, steps: Sequence[str]) -> bool:
    """Compare argument values, normalising strings only.

    Numbers and booleans are compared as-is: a model returning 3 where the task
    wants "3" has produced a different thing, and papering over that would hide
    a real schema failure. `True == 1` in Python, so booleans are checked by
    type first.
    """
    if isinstance(got, str) and isinstance(want, str):
        return normalize(got, steps) == normalize(want, steps)
    if isinstance(got, bool) != isinstance(want, bool):
        return False
    return bool(got == want)
