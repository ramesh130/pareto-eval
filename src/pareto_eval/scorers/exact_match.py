"""Exact match -- the trivial scorer, and the one worth being pedantic about.

NORMALISATION IS DECLARED, NOT ASSUMED
--------------------------------------
Every exact-match implementation quietly strips and lowercases, and then the
eval silently rewards a model for answering "canberra" when the task asked for
a proper noun. Normalisation changes what is being measured, so the suite
states it: `normalize: [strip, lower]`. The default is `[strip]` -- trailing
newlines are an artefact of the transport, everything else is the answer.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from ..types import Output

_WHITESPACE = re.compile(r"\s+")

NORMALISERS = {
    "strip": str.strip,
    "lower": str.lower,
    "collapse_whitespace": lambda s: _WHITESPACE.sub(" ", s),
    "strip_trailing_period": lambda s: s[:-1] if s.endswith(".") else s,
}

DEFAULT_NORMALIZE = ("strip",)


def validate(expectation: Mapping[str, Any]) -> None:
    """Reject a bad `normalize` list at suite-load time, not mid-run."""
    steps = expectation.get("normalize", DEFAULT_NORMALIZE)
    if isinstance(steps, str) or not isinstance(steps, Sequence):
        raise ValueError(f"'normalize' must be a list of step names, got {steps!r}")
    unknown = [s for s in steps if s not in NORMALISERS]
    if unknown:
        raise ValueError(
            f"unknown normalize step(s) {unknown}; known steps: {sorted(NORMALISERS)}"
        )
    if not isinstance(expectation.get("expected"), str):
        raise ValueError(
            f"'expected' must be a string, got {expectation.get('expected')!r}. "
            "Quote numeric answers so 1320.00 is not read as a float."
        )


def normalize(text: str, steps: Sequence[str] = DEFAULT_NORMALIZE) -> str:
    for step in steps:
        text = NORMALISERS[step](text)
    return text


def score(output: Output, expectation: Mapping[str, Any]) -> float:
    """1.0 on an exact match after normalisation, 0.0 otherwise.

    Binary by design. A partial-credit exact match is a different scorer with
    a different name, not a softened version of this one.
    """
    steps = tuple(expectation.get("normalize", DEFAULT_NORMALIZE))
    return float(normalize(output.text, steps) == normalize(expectation["expected"], steps))
