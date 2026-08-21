import re

import pytest

from pareto_eval.report import CHART_FILE, frontier_svg, render_report
from pareto_eval.report.chart import _money, _ticks
from pareto_eval.types import OperatingPoint


def op(vid, quality, cost, latency, **meta):
    return OperatingPoint(
        variant_id=vid,
        values={"quality": quality, "cost_usd": cost, "latency_p95_ms": latency},
        n_tasks=meta.pop("n_tasks", 20),
        meta=meta,
    )


POINTS = [
    op("cheap", 0.667, 0.000576, 680),
    op("beaten", 0.333, 0.006900, 1180),
    op("mid", 0.833, 0.006000, 980),
    op("premium", 1.000, 0.019200, 2680),
]


# --- the report says the two things a score table cannot --------------------


def test_a_dominated_variant_is_named_with_what_beat_it_and_on_which_axes():
    """"Regression detected" is not actionable; naming the winner and the axes
    is the whole reason the gate exists."""
    report = render_report(POINTS)
    assert "`beaten` is beaten by `cheap`" in report
    assert "better on quality, cost_usd and latency_p95_ms" in report


def test_frontier_points_are_not_ranked_against_each_other():
    report = render_report(POINTS)
    assert "These are not ranked" in report
    assert "cheapest: `cheap`" in report
    assert "highest quality: `premium`" in report


def test_every_variant_appears_in_the_table_with_its_frontier_status():
    report = render_report(POINTS)
    for point in POINTS:
        assert f"`{point.variant_id}`" in report
    assert report.count("**yes**") == 3
    assert re.search(r"\| no \|", report)


def test_a_run_with_nothing_dominated_says_so_rather_than_omitting_the_section():
    report = render_report([op("a", 0.9, 1.0, 100), op("b", 0.5, 0.1, 50)])
    assert "None. Every variant is on the frontier" in report


def test_the_aggregation_rules_are_restated_with_the_numbers():
    report = render_report(POINTS)
    assert "sum across tasks" in report and "p95, nearest-rank" in report


def test_a_short_suite_warns_that_p95_is_the_maximum():
    report = render_report([op("a", 0.9, 1.0, 100, n_tasks=4), op("b", 0.5, 0.1, 50, n_tasks=4)])
    assert "p95 nearest-rank on a suite this short" in report


def test_the_latency_ordering_caveat_is_always_carried():
    """The parked bias is a live caveat about current behaviour, so a reader of
    the report has to meet it."""
    assert "may not be real" in render_report(POINTS)


def test_a_dry_run_report_says_it_is_not_a_result():
    report = render_report([op("a", 0.0, 0.1, 10, dry_run=True), op("b", 0.0, 0.2, 20)])
    assert "DRY RUN" in report and "not results" in report


def test_judge_scored_quality_is_attributed():
    report = render_report(
        [op("a", 0.9, 1.0, 100, judged_by="m"), op("b", 0.5, 0.1, 50, judged_by="m")]
    )
    assert "judge(s) m" in report


def test_provenance_comes_from_the_manifest():
    report = render_report(POINTS, manifest={"run_id": "R1", "providers": ["openai"],
                                             "suite": {"fingerprint": "s@1:abc"}})
    assert "s@1:abc" in report and "R1" in report and "openai" in report


def test_the_chart_is_referenced_by_default_and_can_be_omitted():
    assert f"({CHART_FILE})" in render_report(POINTS)
    assert CHART_FILE not in render_report(POINTS, chart=None)


def test_reporting_nothing_is_an_error():
    with pytest.raises(ValueError, match="zero operating points"):
        render_report([])


# --- the chart ---------------------------------------------------------------


def test_the_svg_is_self_contained():
    """It has to survive a markdown file, a README and a PDF."""
    svg = frontier_svg(POINTS)
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
    assert "<script" not in svg
    assert "http://www.w3.org/2000/svg" in svg
    assert not re.search(r'(href|src)="(?!#)', svg)


def test_the_chart_carries_both_themes():
    """Rendered into a markdown file it has no control over the background."""
    svg = frontier_svg(POINTS)
    assert "prefers-color-scheme: dark" in svg
    assert "#fcfcfb" in svg and "#1a1a19" in svg


def test_every_point_is_directly_labelled():
    """A static SVG has no tooltips, so identity must never rest on colour."""
    svg = frontier_svg(POINTS)
    for point in POINTS:
        assert f">{point.variant_id}</text>" in svg


def test_legend_swatches_are_distinguishable_from_data_marks():
    """They share colours but are not the same thing, and anything selecting
    data points would otherwise pick up the key as well."""
    svg = frontier_svg(POINTS)
    assert svg.count('class="mark ring') == len(POINTS)
    assert svg.count('class="key ring') == 3


def test_dominated_points_are_greyed_not_dropped():
    svg = frontier_svg(POINTS)
    assert 'class="mark ring dom"' in svg
    assert svg.count('class="mark ring front"') == 3


def test_the_frontier_is_joined_in_cost_order():
    svg = frontier_svg(POINTS)
    points = re.search(r'<polyline class="front-l" points="([^"]+)"', svg).group(1)
    xs = [float(pair.split(",")[0]) for pair in points.split()]
    assert xs == sorted(xs)


def test_latency_is_encoded_as_area_not_radius():
    """A circle twice as wide reads as four times as big, so encoding on the
    radius silently quadruples what the mark claims."""
    svg = frontier_svg([op("slow", 0.5, 1.0, 400), op("fast", 0.9, 2.0, 100)])
    pattern = r'<circle class="mark ring (?:front|dom)"[^>]*r="([\d.]+)"'
    radii = [float(r) for r in re.findall(pattern, svg)]
    assert len(radii) == 2
    # 4x the latency is 2x the radius once the floor is removed.
    big, small = max(radii), min(radii)
    assert (big - 5.0) == pytest.approx((small - 5.0) * 2, rel=0.02)


def test_a_single_point_still_renders():
    svg = frontier_svg([op("only", 0.5, 0.01, 100)])
    assert "only</text>" in svg
    assert "<polyline" not in svg  # nothing to join


def test_identical_points_do_not_collapse_the_axes():
    svg = frontier_svg([op("a", 0.5, 0.01, 100), op("b", 0.5, 0.01, 100)])
    assert "nan" not in svg.lower() and "inf" not in svg.lower()


def test_charting_nothing_is_an_error():
    with pytest.raises(ValueError, match="zero operating points"):
        frontier_svg([])


def test_variant_names_are_escaped():
    svg = frontier_svg([op("<script>x</script>", 0.5, 0.01, 100)])
    assert "<script>" not in svg and "&lt;script&gt;" in svg


@pytest.mark.parametrize(
    "value,expected",
    [(0.0, "$0"), (0.000576, "$0.000576"), (0.006, "$0.006"), (0.02, "$0.02"), (12.0, "$12.00")],
)
def test_tick_money_keeps_precision_without_inventing_it(value, expected):
    """Regression: naive rstrip("0") rendered a zero tick as "$0."."""
    assert _money(value) == expected


def test_ticks_fall_inside_the_range():
    ticks = _ticks(0.0, 0.02)
    assert ticks and all(0.0 <= t <= 0.0201 for t in ticks)


def test_a_non_deterministic_variant_is_flagged_in_the_report():
    """A reader of a frontier has to be able to see that a point will move next
    run, or they will compare two draws as if they were two configurations."""
    points = [
        op("warm", 0.9, 1.0, 100, nondeterministic=True, params="temperature=0.8"),
        op("cold", 0.5, 0.1, 50, nondeterministic=False, params="vendor defaults"),
    ]
    report = render_report(points)

    assert "1 variant(s) sample non-deterministically" in report
    assert "`warm` (temperature=0.8)" in report
    assert "cold" not in report.split("sample non-deterministically")[1].split("\n")[0]


def test_a_deterministic_run_carries_no_such_flag():
    assert "non-deterministically" not in render_report(POINTS)


def test_a_judge_sharing_a_vendor_with_a_candidate_is_declared():
    """Calibration shows a judge agrees with humans. It does not show the judge
    is neutral between candidates, and here the candidates are models being
    ranked against each other."""
    points = [op("a", 0.9, 1.0, 100, judged_by="claude-haiku-4-5")]
    manifest = {"variants": [{"id": "a", "model": "claude-sonnet-5"}]}
    report = render_report(points, manifest=manifest)

    assert "shares a vendor with" in report
    assert "`a` (claude-sonnet-5)" in report
    assert "has not been shown" in report


def test_a_judge_from_another_vendor_raises_no_conflict():
    points = [op("a", 0.9, 1.0, 100, judged_by="gpt-5.6-luna")]
    manifest = {"variants": [{"id": "a", "model": "claude-sonnet-5"}]}
    assert "shares a vendor" not in render_report(points, manifest=manifest)


def test_only_the_conflicted_variants_are_named():
    points = [
        op("clau", 0.9, 1.0, 100, judged_by="claude-haiku-4-5"),
        op("oai", 0.8, 1.0, 100, judged_by="claude-haiku-4-5"),
    ]
    manifest = {"variants": [{"id": "clau", "model": "claude-sonnet-5"},
                             {"id": "oai", "model": "gpt-5.6-luna"}]}
    report = render_report(points, manifest=manifest)
    conflict = [ln for ln in report.splitlines() if "shares a vendor" in ln][0]
    assert "clau" in conflict and "oai" not in conflict


def test_an_unpriced_judge_model_does_not_break_the_report():
    points = [op("a", 0.9, 1.0, 100, judged_by="some-local-model")]
    manifest = {"variants": [{"id": "a", "model": "claude-sonnet-5"}]}
    assert "shares a vendor" not in render_report(points, manifest=manifest)


# --- the judge verdict reaches the reader ------------------------------------


def judged_point(verdict, **extra):
    return op("v", 0.9, 1.0, 100, judged_by="claude-haiku-4-5",
              judge_verdict=verdict, judge_labelset="our-rubrics-v1", **extra)


def test_the_verdict_that_licensed_the_quality_is_named():
    report = render_report([judged_point("human_like")])
    assert "verdict **human_like**" in report
    assert "our-rubrics-v1" in report


def test_super_consistency_is_flagged_beside_the_numbers_it_qualifies():
    """Non-negotiable #3: report the scores AND the flag. The flag living only
    in calibration.json meant a reader of a frontier could not tell a typical
    judge from one that may be flattening ambiguity."""
    report = render_report([judged_point("super_consistent")])
    assert "more than they agree with each other" in report
    assert "not endorsed by it" in report


def test_a_human_like_verdict_carries_no_such_flag():
    assert "flattening" not in render_report([judged_point("human_like")])


def test_a_degraded_calibration_says_the_floor_is_a_convention():
    report = render_report([judged_point("meets_floor", judge_calibration_degraded=True)])
    assert "calibration is degraded" in report
    assert "convention rather than a measurement" in report


def test_an_unjudged_run_says_nothing_about_verdicts():
    assert "verdict" not in render_report(POINTS)
