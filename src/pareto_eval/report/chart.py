"""The frontier chart: quality against cost, with latency in the marks.

WHY THIS CHART AND NOT A BAR OF SCORES
--------------------------------------
The whole argument of this project is that the trade-off IS the result, and a
bar chart of quality cannot show a trade-off. A scatter can: position carries
two axes at once, so a point that is higher AND further left is better in a way
the reader sees rather than computes.

The third axis rides in the mark size. Area scales with latency -- radius with
its square root -- because a circle twice as wide reads as four times as big,
and encoding the value on the radius silently quadruples what it claims.

DOMINATED POINTS ARE GREYED, NOT DROPPED
----------------------------------------
Removing them would hide the comparison that justifies the frontier. Grey is a
de-emphasis, not a second series identity, which is why this chart carries one
hue rather than two: the reader should see "these matter, those are beaten",
not two categories of equal standing.

NO SCRIPT, AND NO HOVER
-----------------------
The chart is a static SVG so it survives a markdown file, a README and a PDF.
That rules out the tooltip layer an interactive chart would carry, so identity
is never left to colour: every point is directly labelled, and the report puts
the same numbers in a table beside it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from html import escape

from ..pareto import frontier
from ..types import COST_USD, LATENCY_P95_MS, QUALITY, Axis, OperatingPoint

WIDTH, HEIGHT = 720, 420
PAD_LEFT, PAD_RIGHT, PAD_TOP, PAD_BOTTOM = 74, 158, 48, 56

# Markers are >= 8px across per the mark spec; the upper bound keeps a slow
# variant from swallowing its neighbours.
R_MIN, R_MAX = 5.0, 15.0

# Categorical slot 1 for the frontier; muted chrome grey for dominated points,
# which is a de-emphasis role rather than a second series.
STYLE = """
  .surface { fill: #fcfcfb; }
  .grid    { stroke: #e1e0d9; stroke-width: 1; }
  .axis    { stroke: #c3c2b7; stroke-width: 1; }
  .tick    { fill: #898781; font-size: 11px; }
  .title   { fill: #0b0b0b; font-size: 14px; font-weight: 600; }
  .sub     { fill: #52514e; font-size: 11px; }
  .label   { fill: #0b0b0b; font-size: 11px; }
  .label-d { fill: #52514e; font-size: 11px; }
  .ring    { stroke: #fcfcfb; stroke-width: 2; }
  .front   { fill: #2a78d6; }
  .front-l { stroke: #2a78d6; stroke-width: 2; fill: none; }
  .dom     { fill: #898781; }
  @media (prefers-color-scheme: dark) {
    .surface { fill: #1a1a19; }
    .grid    { stroke: #2c2c2a; }
    .axis    { stroke: #383835; }
    .title   { fill: #ffffff; }
    .sub     { fill: #c3c2b7; }
    .label   { fill: #ffffff; }
    .label-d { fill: #c3c2b7; }
    .ring    { stroke: #1a1a19; }
    .front   { fill: #3987e5; }
    .front-l { stroke: #3987e5; }
  }
"""


def frontier_svg(
    points: Sequence[OperatingPoint],
    *,
    title: str = "Quality against cost",
    subtitle: str = "",
) -> str:
    """A self-contained SVG. No script, no external references, no fonts."""
    if not points:
        raise ValueError("cannot chart zero operating points")

    on_frontier = {p.variant_id for p in frontier(points)}
    costs = [p.get(COST_USD) for p in points]
    qualities = [p.get(QUALITY) for p in points]
    latencies = [p.get(LATENCY_P95_MS) for p in points]

    x_lo, x_hi = _padded(min(costs), max(costs))
    y_lo, y_hi = _padded(min(qualities), max(qualities), floor=0.0, ceil=1.0)
    slowest = max(latencies) or 1.0

    def sx(value: float) -> float:
        span = x_hi - x_lo
        return PAD_LEFT + (0.0 if span == 0 else (value - x_lo) / span) * _plot_w()

    def sy(value: float) -> float:
        span = y_hi - y_lo
        return PAD_TOP + (1.0 - (0.0 if span == 0 else (value - y_lo) / span)) * _plot_h()

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" role="img" '
        f'aria-label="{escape(title)}">',
        f"<style>{STYLE}</style>",
        f'<rect class="surface" width="{WIDTH}" height="{HEIGHT}"/>',
        f'<text class="title" x="{PAD_LEFT}" y="20">{escape(title)}</text>',
    ]
    if subtitle:
        parts.append(
            f'<text class="sub" x="{PAD_LEFT}" y="36">{escape(subtitle)}</text>'
        )

    parts += _grid(x_lo, x_hi, y_lo, y_hi, sx, sy)

    # The frontier joined, drawn under the marks so the ring reads cleanly.
    ordered = sorted(
        (p for p in points if p.variant_id in on_frontier), key=lambda p: p.get(COST_USD)
    )
    if len(ordered) > 1:
        path = " ".join(f"{sx(p.get(COST_USD)):.1f},{sy(p.get(QUALITY)):.1f}" for p in ordered)
        parts.append(f'<polyline class="front-l" points="{path}"/>')

    # Dominated first, so a frontier point always wins an overlap.
    for point in sorted(points, key=lambda p: p.variant_id in on_frontier):
        best = point.variant_id in on_frontier
        cx, cy = sx(point.get(COST_USD)), sy(point.get(QUALITY))
        r = R_MIN + (R_MAX - R_MIN) * math.sqrt(point.get(LATENCY_P95_MS) / slowest)
        cls = "front" if best else "dom"
        parts.append(
            f'<circle class="mark ring {cls}" cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}"/>'
        )
        parts.append(
            f'<text class="{"label" if best else "label-d"}" x="{cx + r + 5:.1f}" '
            f'y="{cy + 4:.1f}">{escape(point.variant_id)}</text>'
        )

    parts += _legend(slowest)
    parts.append("</svg>")
    return "\n".join(parts)


def _plot_w() -> float:
    return WIDTH - PAD_LEFT - PAD_RIGHT


def _plot_h() -> float:
    return HEIGHT - PAD_TOP - PAD_BOTTOM


def _padded(lo: float, hi: float, floor: float | None = None, ceil: float | None = None):
    """Give the marks room, and never produce a zero-width axis."""
    if hi == lo:
        pad = abs(hi) * 0.5 or 0.5
    else:
        pad = (hi - lo) * 0.18
    lo, hi = lo - pad, hi + pad
    if floor is not None:
        lo = max(lo, floor)
    if ceil is not None:
        hi = min(hi, ceil)
    return lo, hi


def _grid(x_lo, x_hi, y_lo, y_hi, sx, sy) -> list[str]:
    out: list[str] = []
    for value in _ticks(y_lo, y_hi):
        y = sy(value)
        out.append(f'<line class="grid" x1="{PAD_LEFT}" y1="{y:.1f}" '
                   f'x2="{PAD_LEFT + _plot_w():.1f}" y2="{y:.1f}"/>')
        out.append(f'<text class="tick" x="{PAD_LEFT - 8}" y="{y + 4:.1f}" '
                   f'text-anchor="end">{value:.2f}</text>')
    for value in _ticks(x_lo, x_hi):
        x = sx(value)
        out.append(f'<line class="grid" x1="{x:.1f}" y1="{PAD_TOP}" '
                   f'x2="{x:.1f}" y2="{PAD_TOP + _plot_h():.1f}"/>')
        out.append(f'<text class="tick" x="{x:.1f}" y="{PAD_TOP + _plot_h() + 18:.1f}" '
                   f'text-anchor="middle">{_money(value)}</text>')

    base_y = PAD_TOP + _plot_h()
    out.append(f'<line class="axis" x1="{PAD_LEFT}" y1="{base_y:.1f}" '
               f'x2="{PAD_LEFT + _plot_w():.1f}" y2="{base_y:.1f}"/>')
    out.append(f'<line class="axis" x1="{PAD_LEFT}" y1="{PAD_TOP}" '
               f'x2="{PAD_LEFT}" y2="{base_y:.1f}"/>')
    out.append(f'<text class="sub" x="{PAD_LEFT + _plot_w() / 2:.1f}" '
               f'y="{base_y + 38:.1f}" text-anchor="middle">cost, USD per suite run</text>')
    out.append(f'<text class="sub" x="16" y="{PAD_TOP + _plot_h() / 2:.1f}" '
               f'text-anchor="middle" transform="rotate(-90 16 '
               f'{PAD_TOP + _plot_h() / 2:.1f})">quality</text>')
    return out


def _legend(slowest: float) -> list[str]:
    x = PAD_LEFT + _plot_w() + 24
    y = PAD_TOP + 8
    return [
        f'<circle class="key ring front" cx="{x + 6}" cy="{y}" r="6"/>',
        f'<text class="label" x="{x + 18}" y="{y + 4}">on the frontier</text>',
        f'<circle class="key ring dom" cx="{x + 6}" cy="{y + 22}" r="6"/>',
        f'<text class="label-d" x="{x + 18}" y="{y + 26}">dominated</text>',
        f'<text class="sub" x="{x}" y="{y + 56}">area = p95 latency</text>',
        f'<circle class="key ring dom" cx="{x + 6}" cy="{y + 76}" r="{R_MAX}"/>',
        f'<text class="sub" x="{x + 26}" y="{y + 80}">{slowest:.0f} ms</text>',
    ]


def _ticks(lo: float, hi: float, count: int = 4) -> list[float]:
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / count
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next((m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw), magnitude * 10)
    first = math.ceil(lo / step) * step
    out, value = [], first
    while value <= hi + step * 1e-9:
        out.append(round(value, 10))
        value += step
    return out


def _money(value: float) -> str:
    """Format a tick without inventing precision or losing it.

    Naive rstrip("0") turned 0.0 into "$0." and 0.00600 into "$0.006" only by
    luck; stripping the trailing dot as well is the part that was missing.
    """
    if value >= 1:
        return f"${value:,.2f}"
    if value <= 0:
        return "$0"
    return "$" + f"{value:.6f}".rstrip("0").rstrip(".")


def axis_note(axes: Sequence[Axis]) -> str:  # pragma: no cover - presentation only
    return ", ".join(a.name for a in axes)
