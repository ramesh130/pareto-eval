"""The frontier report.

WHAT THIS HAS TO SAY THAT A SCORE TABLE DOES NOT
------------------------------------------------
Two things, and they are the reason the project exists.

A dominated variant is named along with WHAT beat it and ON WHICH AXES, because
"regression detected" is not actionable and "sonnet-cot is beaten by
sonnet-terse on quality, cost and latency" is.

A trade-off is reported as a trade-off. Two points on the frontier are not
ranked, because ranking them would require the weighted composite this harness
refuses to compute. The reader picks against whichever constraint binds for
them, and the report's job is to make that pickable.

The table is also the accessibility channel for the chart beside it: the SVG is
static and carries no tooltips, so every number it encodes is here in text.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..aggregate import AGGREGATION
from ..pareto import dominated_by, frontier
from ..pricing import provider_for_model
from ..types import COST_USD, DEFAULT_AXES, LATENCY_P95_MS, QUALITY, Axis, OperatingPoint

CHART_FILE = "frontier.svg"


def render_report(
    points: Sequence[OperatingPoint],
    *,
    manifest: Mapping[str, Any] | None = None,
    axes: Sequence[Axis] = DEFAULT_AXES,
    chart: str | None = CHART_FILE,
) -> str:
    if not points:
        raise ValueError("cannot report on zero operating points")

    meta = manifest or {}
    on_frontier = [p.variant_id for p in frontier(points, axes)]
    lines: list[str] = ["# Frontier report", ""]

    lines += _provenance(meta, points)
    if chart:
        lines += [f"![Quality against cost]({chart})", ""]

    lines += _table(points, on_frontier)
    lines += _dominated(points, on_frontier, axes)
    lines += _trades(points, on_frontier)
    lines += _caveats(points, meta)
    return "\n".join(lines).rstrip() + "\n"


def _provenance(meta: Mapping[str, Any], points: Sequence[OperatingPoint]) -> list[str]:
    suite = meta.get("suite") or {}
    rows = [
        ("suite", suite.get("fingerprint")),
        ("run", meta.get("run_id")),
        ("provider(s)", ", ".join(meta.get("providers", [])) or None),
        ("priced as of", meta.get("priced_as_of_run_date")),
        ("harness", meta.get("harness_version")),
        ("git", (meta.get("git_sha") or "")[:12] or None),
    ]
    out = [f"- **{k}**: {v}" for k, v in rows if v]
    if any(p.meta.get("dry_run") for p in points):
        out.append(
            "- **DRY RUN — these are not results.** No model was called; quality is "
            "zero because nothing was answered."
        )
    return [*out, ""] if out else []


def _table(points: Sequence[OperatingPoint], on_frontier: Sequence[str]) -> list[str]:
    out = [
        "## Operating points",
        "",
        "| variant | quality | cost (USD) | p95 latency (ms) | frontier |",
        "|---|---:|---:|---:|:--:|",
    ]
    for point in points:
        mark = "**yes**" if point.variant_id in on_frontier else "no"
        out.append(
            f"| `{point.variant_id}` | {point.get(QUALITY):.3f} | "
            f"{point.get(COST_USD):.6f} | {point.get(LATENCY_P95_MS):.0f} | {mark} |"
        )
    return [*out, ""]


def _dominated(
    points: Sequence[OperatingPoint], on_frontier: Sequence[str], axes: Sequence[Axis]
) -> list[str]:
    losers = [p for p in points if p.variant_id not in on_frontier]
    if not losers:
        return [
            "## Dominated",
            "",
            "None. Every variant is on the frontier, so each one is the best "
            "available choice under some constraint.",
            "",
        ]

    out = ["## Dominated", "", "Beaten outright — there is no constraint under which "
           "these are the right choice.", ""]
    for point in losers:
        for winner in dominated_by(point, points, axes):
            beats = [
                ax.name for ax in axes if ax.better(winner.get(ax), point.get(ax))
            ]
            ties = [
                ax.name
                for ax in axes
                if not ax.better(winner.get(ax), point.get(ax))
                and winner.get(ax) == point.get(ax)
            ]
            detail = f"better on {_join(beats)}"
            if ties:
                detail += f", equal on {_join(ties)}"
            out.append(f"- `{point.variant_id}` is beaten by `{winner.variant_id}` — {detail}")
    return [*out, ""]


def _trades(points: Sequence[OperatingPoint], on_frontier: Sequence[str]) -> list[str]:
    kept = [p for p in points if p.variant_id in on_frontier]
    if len(kept) < 2:
        return []

    out = [
        "## Trade-offs",
        "",
        "These are not ranked. Each wins on some axis and loses on another, which is "
        "a result rather than a tie to break — collapsing them into one number is "
        "exactly what this harness refuses to do. Pick against the constraint that "
        "binds for you.",
        "",
    ]
    cheapest = min(kept, key=lambda p: p.get(COST_USD))
    best = max(kept, key=lambda p: p.get(QUALITY))
    fastest = min(kept, key=lambda p: p.get(LATENCY_P95_MS))
    out += [
        f"- cheapest: `{cheapest.variant_id}` at ${cheapest.get(COST_USD):.6f}",
        f"- highest quality: `{best.variant_id}` at {best.get(QUALITY):.3f}",
        f"- fastest: `{fastest.variant_id}` at {fastest.get(LATENCY_P95_MS):.0f} ms p95",
    ]
    if best.variant_id != cheapest.variant_id:
        extra = best.get(COST_USD) - cheapest.get(COST_USD)
        gain = best.get(QUALITY) - cheapest.get(QUALITY)
        if gain > 0:
            out.append(
                f"- the top of the frontier costs ${extra:.6f} more than the bottom "
                f"for {gain:.3f} more quality"
            )
    return [*out, ""]


def _caveats(points: Sequence[OperatingPoint], meta: Mapping[str, Any]) -> list[str]:
    first = points[0]
    out = ["## How these numbers were made", ""]
    out += [f"- {axis}: {rule}" for axis, rule in AGGREGATION.items()]

    shifting = [p for p in points if p.meta.get("nondeterministic")]
    if shifting:
        named = ", ".join(f"`{p.variant_id}` ({p.meta.get('params', '')})" for p in shifting)
        out.append(
            f"- **{len(shifting)} variant(s) sample non-deterministically**: {named}. "
            "The same suite run again will not reproduce these points, so comparing "
            "this frontier against another run compares two draws as well as two "
            "configurations. Neither vendor SDK exposes a seed."
        )

    rank = first.meta.get("p95_rank")
    if rank:
        out.append(f"- p95 taken at {rank}")
    if first.n_tasks < 20:
        out.append(
            f"- **{first.n_tasks} tasks.** p95 nearest-rank on a suite this short is at "
            "or near the maximum, so the latency axis rests on one or two "
            "measurements."
        )
    judged = sorted({p.meta.get("judged_by") for p in points if p.meta.get("judged_by")})
    if judged:
        out += _judge_provenance(judged, points)
        out += _conflict_of_interest(judged, points, meta)
    out.append(
        "- **A domination resting only on latency may not be real.** Variants run "
        "variant-major, so the first slot pays whatever ramp survives the warm-up; "
        "see the limitations in docs/writeup.md."
    )
    return [*out, ""]


def _judge_provenance(
    judged: Sequence[str], points: Sequence[OperatingPoint]
) -> list[str]:
    """Say which verdict licensed these scores, not merely that one did.

    `super_consistent` is the reason this exists. A judge agreeing with humans
    MORE than they agree with each other may be flattening ambiguity they
    legitimately disagree about, and the harness reports that rather than
    resolving it -- which it cannot do if the flag never leaves calibration.json.
    """
    first = next((p for p in points if p.meta.get("judge_verdict")), None)
    if first is None:
        return [
            f"- quality came from judge(s) {_join(judged)}, whose calibration was "
            "checked before these scores were reported."
        ]

    verdict = first.meta["judge_verdict"]
    labelset = first.meta.get("judge_labelset")
    where = f" on `{labelset}`" if labelset else ""
    out = [
        f"- quality came from judge(s) {_join(judged)}, calibrated{where} with the "
        f"verdict **{verdict}**."
    ]

    if verdict == "super_consistent":
        out.append(
            "- **The judge agrees with the humans more than they agree with each "
            "other.** That may be sharper judgement, or it may be flattening "
            "ambiguity those humans legitimately disagree about — the literature "
            "does not settle it and neither does this harness. Quality here is "
            "reported with that flag attached, not endorsed by it."
        )
    if first.meta.get("judge_calibration_degraded"):
        out.append(
            "- **The calibration is degraded**: too few raters to measure a human "
            "baseline, so it fell back to an absolute floor. That floor is a "
            "convention rather than a measurement."
        )
    return out


def _conflict_of_interest(
    judged: Sequence[str], points: Sequence[OperatingPoint], meta: Mapping[str, Any]
) -> list[str]:
    """Say so when the judge shares a vendor with something it is grading.

    A calibrated judge has been shown to agree with humans about a fixed set of
    outputs. That says nothing about whether it is NEUTRAL between candidates,
    and here the candidates are models being ranked against each other -- so
    same-family favouritism would land directly on the axis that decides which
    variant wins. Calibration cannot detect it, because calibrating never
    exercises it.

    This names the conflict rather than correcting it. A reader can discount
    accordingly; silently proceeding gives them nothing to discount.
    """
    models = {
        v.get("model"): v.get("id")
        for v in meta.get("variants", [])
        if v.get("model")
    }
    if not models:
        return []

    conflicted: list[str] = []
    for judge in judged:
        try:
            judge_vendor = provider_for_model(judge)
        except ValueError:
            continue
        for model, variant_id in models.items():
            try:
                if provider_for_model(model) == judge_vendor:
                    conflicted.append(f"`{variant_id}` ({model})")
            except ValueError:
                continue

    if not conflicted:
        return []
    return [
        f"- **The judge shares a vendor with {_join(sorted(set(conflicted)))}.** A "
        "calibrated judge has been shown to agree with humans; it has not been shown "
        "to be neutral between candidates, and calibration cannot show that because "
        "it never exercises it. Same-family favouritism would land on the axis that "
        "decides which variant wins. Treat quality differences involving those "
        "variants as less certain than the number suggests."
    ]


def _join(names: Sequence[str]) -> str:
    names = list(names)
    if len(names) <= 1:
        return names[0] if names else ""
    return ", ".join(names[:-1]) + f" and {names[-1]}"
