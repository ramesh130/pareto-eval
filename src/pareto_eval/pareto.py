"""Pareto frontier and dominance.

THE CORE IDEA
-------------
Agent evaluation is usually reported as a single scalar ("87% on the suite"),
which hides the two axes that decide whether a system can actually ship: what
it costs and how long it takes. A configuration that scores 2 points higher
for 5x the cost is not an improvement, but a scalar score calls it one.

This is the same problem video compression solved decades ago. A codec is never
judged by quality alone -- it is judged by a rate-distortion curve, quality
plotted against bitrate, and a codec is better only if its curve sits above
another's. The decision is made on the curve, not on a point.

We apply that directly. Every variant becomes an operating point in
(quality, cost, latency) space. A variant is DOMINATED when some other variant
is at least as good on every axis and strictly better on at least one -- there
is no reason to ever choose it. What remains is the Pareto frontier: the set of
genuinely defensible configurations, each representing a real trade-off rather
than a strict loss.

WHY THIS MATTERS FOR CI
-----------------------
"Did quality drop?" is the wrong regression question. The right one is "did the
new configuration fall behind the frontier we already had?" A change that
raises quality while tripling cost should be surfaced as a trade, not merged as
a win. See `ci/gate.py`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from .types import DEFAULT_AXES, Axis, OperatingPoint


def dominates(a: OperatingPoint, b: OperatingPoint, axes: Sequence[Axis]) -> bool:
    """True when `a` dominates `b`.

    Domination requires `a` to be at least as good as `b` on EVERY axis and
    strictly better on AT LEAST ONE. Equal points do not dominate each other,
    which keeps both on the frontier -- deliberately, since two identical
    operating points reached by different configurations is a real and
    interesting result, not a tie to be broken arbitrarily.
    """
    if not axes:
        raise ValueError("dominates() requires at least one axis")

    at_least_as_good = all(ax.at_least_as_good(a.get(ax), b.get(ax)) for ax in axes)
    if not at_least_as_good:
        return False
    return any(ax.better(a.get(ax), b.get(ax)) for ax in axes)


def frontier(
    points: Iterable[OperatingPoint],
    axes: Sequence[Axis] = DEFAULT_AXES,
) -> list[OperatingPoint]:
    """Return the non-dominated subset, input order preserved.

    O(n^2). Deliberately so: n is the number of configurations under test,
    which is tens, not millions. A dimension-sweep algorithm would be faster
    and considerably harder to verify, and being obviously correct matters more
    here than being fast.
    """
    pts = list(points)
    _assert_unique_ids(pts)
    _assert_axes_present(pts, axes)
    return [
        p for p in pts
        if not any(other is not p and dominates(other, p, axes) for other in pts)
    ]


def dominated_by(
    point: OperatingPoint,
    points: Iterable[OperatingPoint],
    axes: Sequence[Axis] = DEFAULT_AXES,
) -> list[OperatingPoint]:
    """Every point that dominates `point`. Empty means it is on the frontier.

    Used by the CI gate to explain a failure: naming which configuration beat
    the candidate outright is far more actionable than "regression detected".
    """
    return [p for p in points if p.variant_id != point.variant_id and dominates(p, point, axes)]


def _assert_axes_present(points: Sequence[OperatingPoint], axes: Sequence[Axis]) -> None:
    """Fail fast on a point missing an axis.

    Validated up front rather than left to dominates(): a single-point frontier
    never runs a comparison, so a malformed point would otherwise sail through
    unnoticed and only break on some later run when a second variant appeared.
    """
    for p in points:
        for ax in axes:
            p.get(ax)


def _assert_unique_ids(points: Sequence[OperatingPoint]) -> None:
    seen: set[str] = set()
    dupes: set[str] = set()
    for p in points:
        (dupes if p.variant_id in seen else seen).add(p.variant_id)
    if dupes:
        raise ValueError(
            f"duplicate variant_id(s) on the frontier input: {sorted(dupes)}. "
            "Each configuration must appear exactly once."
        )
