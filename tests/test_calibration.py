import pytest

from pareto_eval.calibration import (
    ABSOLUTE_FLOOR,
    MIN_RATERS_FOR_BASELINE,
    Verdict,
    calibrate,
    human_baseline,
)

# The ordered scale a rubric judge scores on: no / partial / full alignment.
SCALE = ["0", "0.5", "1"]


def r(pattern):
    return pattern.split()


# Sixteen items. The raters agree on the clear cases and diverge on the
# ambiguous middle ones in different directions -- which is the situation the
# whole method exists for. Their pairwise kappas are 0.53 / 0.44 / -0.03, so
# the baseline has real spread rather than being an artefact of tidy data.
HUMANS = {
    "ann": r("1 1 1 1 0 0 0 0 0.5 0.5 1 0 0.5 1 0 0.5"),
    "bob": r("1 1 1 0.5 0 0 0 0.5 0.5 1 1 0 0.5 0.5 0 1"),
    "cal": r("1 1 0.5 1 0 0 0.5 0 1 0.5 0.5 0.5 0 1 0 0.5"),
}

JUDGE_LIKE_A_HUMAN = r("1 0.5 1 1 0 0.5 0 0 0.5 1 0.5 0.5 0 0.5 0 1")
JUDGE_TOO_CONSISTENT = r("1 1 1 1 0 0 0 0.5 0.5 1 1 0 0.5 1 0 0.5")
JUDGE_WAY_OFF = r("0 0 0.5 0 1 1 1 1 0 0 0 1 1 0 1 0")


# --- the human baseline ------------------------------------------------------


def test_the_baseline_is_measured_from_the_raters_themselves():
    base = human_baseline(HUMANS, weights=None)
    assert base.n_raters == 3
    assert base.n_pairs == 3  # every unordered pair of three raters
    assert base.stdev > 0.0


def test_two_raters_cannot_produce_a_baseline():
    """One pair has no spread, and the z-score divides by it."""
    with pytest.raises(ValueError, match=f"at least {MIN_RATERS_FOR_BASELINE} raters"):
        human_baseline({"ann": HUMANS["ann"], "bob": HUMANS["bob"]}, weights=None)


def test_the_baseline_names_every_pair_it_measured():
    base = human_baseline(HUMANS, weights=None)
    assert sorted(base.pairwise) == ["ann|bob", "ann|cal", "bob|cal"]


# --- the three-valued verdict ------------------------------------------------


def test_a_judge_that_agrees_like_a_typical_annotator_is_human_like():
    result = calibrate(JUDGE_LIKE_A_HUMAN, HUMANS, weights=None, categories=SCALE)

    assert result.verdict is Verdict.HUMAN_LIKE
    assert result.may_report_quality
    assert not result.degraded
    assert abs(result.z) < 1.0


def test_a_judge_that_agrees_far_less_than_the_humans_is_refused():
    """The point of the gate: these scores must not reach the quality axis."""
    result = calibrate(JUDGE_WAY_OFF, HUMANS, weights=None, categories=SCALE)

    assert result.verdict is Verdict.BELOW_BASELINE
    assert not result.may_report_quality
    assert result.z < -1.0


def test_agreeing_more_than_the_humans_do_is_a_third_outcome_not_a_win():
    """A judge can out-agree the human spread. That is reported as its own
    state and left for a person to interpret -- it may be sharper judgement, or
    ambiguity the humans legitimately disagreed about being flattened away."""
    result = calibrate(JUDGE_TOO_CONSISTENT, HUMANS, weights=None, categories=SCALE)

    assert result.verdict is Verdict.SUPER_CONSISTENT
    assert result.z > 1.0
    # Not a failure. The harness declines to decide which reading is right.
    assert result.may_report_quality
    assert "not resolved" in result.reason


def test_higher_kappa_is_not_monotonically_better():
    """The judge with the higher raw kappa is the one flagged, not the one
    endorsed -- which unweighted "higher is better" thinking gets backwards."""
    human_like = calibrate(JUDGE_LIKE_A_HUMAN, HUMANS, weights=None, categories=SCALE)
    flagged = calibrate(JUDGE_TOO_CONSISTENT, HUMANS, weights=None, categories=SCALE)

    assert flagged.judge_kappa > human_like.judge_kappa
    assert flagged.verdict is Verdict.SUPER_CONSISTENT
    assert human_like.verdict is Verdict.HUMAN_LIKE


def test_the_verdict_carries_the_baseline_it_was_measured_against():
    result = calibrate(JUDGE_LIKE_A_HUMAN, HUMANS, weights=None, categories=SCALE)
    assert result.baseline is not None and result.baseline.n_raters == 3
    assert result.per_human_kappa.keys() == {"ann", "bob", "cal"}


# --- the degraded path -------------------------------------------------------


def test_two_raters_fall_back_to_the_absolute_floor_and_say_so():
    two = {"ann": HUMANS["ann"], "bob": HUMANS["bob"]}
    result = calibrate(JUDGE_TOO_CONSISTENT, two, weights=None, categories=SCALE)

    assert result.degraded
    assert result.z is None
    assert result.verdict in {Verdict.MEETS_FLOOR, Verdict.BELOW_FLOOR}
    assert "convention rather than a measurement" in result.reason


def test_a_degraded_judge_below_the_floor_is_still_refused():
    two = {"ann": HUMANS["ann"], "bob": HUMANS["bob"]}
    result = calibrate(JUDGE_WAY_OFF, two, weights=None, categories=SCALE)

    assert result.verdict is Verdict.BELOW_FLOOR
    assert not result.may_report_quality
    assert result.judge_kappa < ABSOLUTE_FLOOR


def test_identical_human_agreement_degrades_rather_than_dividing_by_zero():
    """Three raters agreeing identically is a real state, and z is 0/0 there --
    the same shape kappa.py handles explicitly rather than hides."""
    same = HUMANS["ann"]
    result = calibrate(same, {"ann": same, "bob": same, "cal": same}, weights=None,
                        categories=SCALE)

    assert result.degraded
    assert result.z is None
    assert "zero spread" in result.reason


def test_no_humans_at_all_is_an_error():
    with pytest.raises(ValueError, match="at least one human rater"):
        calibrate(JUDGE_LIKE_A_HUMAN, {}, weights=None, categories=SCALE)


# --- weighting flows through -------------------------------------------------


def test_weighting_changes_the_answer_on_an_ordered_scale():
    """0 / 0.5 / 1 is ordered, so "off by one" should not count the same as
    "off by two". Unweighted kappa cannot see the difference."""
    weighted = calibrate(JUDGE_LIKE_A_HUMAN, HUMANS, weights="linear", categories=SCALE)
    unweighted = calibrate(JUDGE_LIKE_A_HUMAN, HUMANS, weights=None, categories=SCALE)

    assert weighted.judge_kappa > unweighted.judge_kappa
    assert weighted.baseline.mean > unweighted.baseline.mean


def test_weighting_without_a_declared_order_is_refused():
    with pytest.raises(ValueError, match="needs `categories`"):
        calibrate(JUDGE_LIKE_A_HUMAN, HUMANS, weights="linear")


def test_the_weighting_decision_cannot_be_made_by_accident():
    """Ordinal distance is a judgement about the rubric, not a default. On real
    data the same labels give a baseline of 0.410 / 0.477 / 0.523 depending on
    the choice, so silently picking one would move the gate invisibly."""
    with pytest.raises(ValueError, match="needs an explicit weights= decision"):
        calibrate(JUDGE_LIKE_A_HUMAN, HUMANS, categories=SCALE)
    with pytest.raises(ValueError, match="needs an explicit weights= decision"):
        human_baseline(HUMANS)


def test_nominal_labels_are_a_valid_answer_to_that_decision():
    """weights=None is a choice, not an absence of one."""
    assert calibrate(JUDGE_LIKE_A_HUMAN, HUMANS, weights=None, categories=SCALE).verdict


# --- z decides the verdict but is not what gets reported ---------------------


def test_no_reason_quotes_a_z_score():
    """sigma comes from three pairwise kappas however many items there are, so
    the direction survives a poor sigma and the magnitude does not."""
    for judge in (JUDGE_LIKE_A_HUMAN, JUDGE_TOO_CONSISTENT, JUDGE_WAY_OFF):
        result = calibrate(judge, HUMANS, weights=None, categories=SCALE)
        assert "z=" not in result.reason
        assert str(result).count("z=") == 0


def test_the_z_is_still_computed_and_kept():
    """Hidden from the reader, not withheld from the record."""
    result = calibrate(JUDGE_LIKE_A_HUMAN, HUMANS, weights=None, categories=SCALE)
    assert result.z is not None
    assert abs(result.z) < 1.0


def test_the_reason_carries_the_numbers_a_reader_can_use():
    """Dropping z means the baseline itself has to be legible instead."""
    result = calibrate(JUDGE_TOO_CONSISTENT, HUMANS, weights=None, categories=SCALE)
    assert result.baseline.mean > 0 and result.baseline.stdev > 0
    assert "more than they agree with each other" in result.reason
