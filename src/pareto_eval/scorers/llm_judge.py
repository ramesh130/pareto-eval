"""Rubric-driven judging: a label, not a vibe.

WHY THIS SCORER IS DEFERRED
---------------------------
Every other scorer is a pure function of the output. This one needs a model,
which makes it a different kind of thing, and it runs as a separate pass over
the persisted rows rather than inline during the eval. Three reasons:

- The deterministic scorers stay pure and network-free.
- The judge's own cost and latency stay visible and separable. They are the
  cost of the *instrument*, not of the system under test, and folding them into
  a variant's cost would charge that variant for something it never spent.
- Re-judging does not require re-running. That is what `types.Output` was made
  serialisable for.

WHY A CLOSED LABEL SET
----------------------
The judge is asked for one label from a declared vocabulary and nothing else.
A free-text verdict would have to be interpreted, and interpretation is where
an unvalidated instrument smuggles its bias back in. A reply that is not one of
the declared labels is an error, not a value to be guessed at -- see
`parse_label`.

Even a well-parsed label is not quality yet. Whether these scores may reach the
quality axis is decided by `calibration.py`, and until a calibration exists the
harness refuses to build an operating point from them at all.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

from ..types import Output

# Binary pass/fail unless the task declares otherwise. Deliberately nominal:
# with two labels there is no ordinal distance to argue about, which is why
# the calibration layer demands an explicit weighting only when it matters.
DEFAULT_LABELS: Mapping[str, float] = {"pass": 1.0, "fail": 0.0}

JUDGE_SYSTEM = "You are a strict grader. Reply with one label and nothing else."

PAIRWISE_TEMPLATE = """\
You are comparing two responses to the same task against a rubric. Apply the
rubric exactly as written; do not add criteria of your own.

RUBRIC
{rubric}

TASK GIVEN TO BOTH MODELS
{task_input}

RESPONSE A
{response_a}

RESPONSE B
{response_b}

Reply with exactly one of these labels and nothing else: {labels}
"""

PROMPT_TEMPLATE = """\
You are grading one response against a rubric. Apply the rubric exactly as
written; do not add criteria of your own.

RUBRIC
{rubric}

TASK GIVEN TO THE MODEL
{task_input}

RESPONSE TO GRADE
{response}

Reply with exactly one of these labels and nothing else: {labels}
"""


def build_pairwise_prompt(
    outputs: Sequence[str], task_input: str, expectation: Mapping[str, Any]
) -> str:
    """Ask which of two responses is better.

    A different question from the absolute prompt, and deliberately a different
    template: a judge calibrated to score one answer against a rubric has not
    been shown to choose well between two, and vice versa.
    """
    labels = labels_for(expectation)
    a, b = (outputs + ("", ""))[:2]
    return PAIRWISE_TEMPLATE.format(
        rubric=expectation["rubric"].strip(),
        task_input=task_input.strip(),
        response_a=a.strip() or "(the model returned nothing)",
        response_b=b.strip() or "(the model returned nothing)",
        labels=", ".join(labels),
    )


def prompt_fingerprint() -> str:
    """Identity of the grading instrument's wording.

    The rubric is the suite's and is covered by the suite hash; this template
    and system line are the harness's. Editing them changes every judgement
    without changing anything a run currently records, which is the same
    invisible corruption a stale price table produces -- so it is pinned and
    compared.
    """
    material = PROMPT_TEMPLATE + PAIRWISE_TEMPLATE + JUDGE_SYSTEM
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]


class JudgeError(RuntimeError):
    """The judge did not return a usable label."""


def labels_for(expectation: Mapping[str, Any]) -> Mapping[str, float]:
    declared = expectation.get("labels")
    return DEFAULT_LABELS if declared is None else declared


def validate(expectation: Mapping[str, Any]) -> None:
    """Reject a malformed rubric at suite-load time, before anything is spent."""
    rubric = expectation.get("rubric")
    if not isinstance(rubric, str) or not rubric.strip():
        raise ValueError(f"'rubric' must be a non-empty string, got {rubric!r}")

    declared = expectation.get("labels")
    if declared is None:
        return
    if not isinstance(declared, Mapping) or not declared:
        raise ValueError(
            f"'labels' must be a non-empty mapping of label -> score, got {declared!r}"
        )

    for label, value in declared.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"label names must be non-empty strings, got {label!r}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"label {label!r} must map to a number, got {value!r}")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"label {label!r} maps to {value}, outside the 0.0-1.0 score range")

    lowered = [label.strip().lower() for label in declared]
    if len(set(lowered)) != len(lowered):
        raise ValueError(
            f"labels must differ case-insensitively, since matching is case-insensitive: "
            f"{sorted(declared)}"
        )


def build_prompt(output: Output, task_input: str, expectation: Mapping[str, Any]) -> str:
    labels = labels_for(expectation)
    response = output.text.strip()
    if output.tool_calls:
        rendered = ", ".join(f"{c.name}({dict(c.arguments)})" for c in output.tool_calls)
        calls = f"[tool calls: {rendered}]"
        response = f"{response}\n{calls}" if response else calls
    return PROMPT_TEMPLATE.format(
        rubric=expectation["rubric"].strip(),
        task_input=task_input.strip(),
        response=response or "(the model returned nothing)",
        labels=", ".join(labels),
    )


def parse_label(text: str, expectation: Mapping[str, Any]) -> str:
    """Return the declared label the judge replied with.

    Matching is case-insensitive against a CLOSED vocabulary, which is safe in a
    way that normalising a free-text answer would not be: the label set is ours,
    not the model's. Anything outside it raises rather than being coerced to the
    nearest guess -- a judge that will not answer in the required form is a
    broken instrument, and quietly rounding it off is how its bias gets in.
    """
    labels = labels_for(expectation)
    by_lower = {label.strip().lower(): label for label in labels}

    for line in reversed([ln.strip() for ln in text.splitlines() if ln.strip()]):
        candidate = line.strip().strip(".:*_`\"' ").lower()
        if candidate in by_lower:
            return by_lower[candidate]

    raise JudgeError(
        f"judge replied with no declared label. Expected one of {sorted(labels)}; got "
        f"{text.strip()[:200]!r}"
    )


def score_for(label: str, expectation: Mapping[str, Any]) -> float:
    return float(labels_for(expectation)[label])


def score(output: Output, expectation: Mapping[str, Any]) -> float:  # pragma: no cover
    raise ValueError(
        "llm_judge cannot score inline: it needs a model, so it runs as a separate "
        "pass over the persisted rows. Run the eval, then `pareto-eval judge runs/{id}`."
    )


def deferred_reason() -> str:
    return "needs a model; run `pareto-eval judge runs/{id}` after the eval"


__all__ = [
    "DEFAULT_LABELS",
    "JUDGE_SYSTEM",
    "PAIRWISE_TEMPLATE",
    "JudgeError",
    "prompt_fingerprint",
    "build_pairwise_prompt",
    "build_prompt",
    "deferred_reason",
    "labels_for",
    "parse_label",
    "score_for",
    "validate",
]
