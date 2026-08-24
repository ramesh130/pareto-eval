import pytest

from pareto_eval.correlation import (
    CORRELATION_THRESHOLD,
    correlation_screen,
    pearson_r,
)

SCORES = {"0": 0.0, "0.5": 0.5, "1": 1.0}


def test_identical_scores_correlate_perfectly():
    assert pearson_r([0.0, 0.5, 1.0, 0.5], [0.0, 0.5, 1.0, 0.5]) == pytest.approx(1.0)


def test_a_constant_offset_still_correlates_perfectly():
    """The reason correlation is not agreement: a judge that scores everything
    one step low tracks the humans exactly and agrees with none of them."""
    assert pearson_r([0.0, 0.5, 1.0], [0.5, 1.0, 1.5]) == pytest.approx(1.0)


def test_inverted_scores_correlate_negatively():
    assert pearson_r([0.0, 0.5, 1.0], [1.0, 0.5, 0.0]) == pytest.approx(-1.0)


def test_a_rater_with_no_variance_makes_correlation_undefined():
    """Reporting 0.0 would read as "no relationship" rather than "not a
    question that can be asked"."""
    with pytest.raises(ValueError, match="no variation to correlate"):
        pearson_r([1.0, 1.0, 1.0], [0.0, 0.5, 1.0])


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError, match="paired values"):
        pearson_r([1.0, 2.0], [1.0])


# --- the screen --------------------------------------------------------------


HUMANS = {
    "ann": ["1", "0", "1", "0", "0.5", "1", "0", "0.5"],
    "bob": ["1", "0", "1", "0.5", "0.5", "1", "0", "0"],
    "cal": ["1", "0.5", "1", "0", "0", "1", "0", "0.5"],
}


def test_a_judge_tracking_the_humans_passes():
    assert correlation_screen(HUMANS["ann"], HUMANS, SCORES).passed


def test_a_judge_that_ignores_the_humans_fails():
    noise = ["0", "1", "0", "1", "1", "0", "1", "0"]
    assert not correlation_screen(noise, HUMANS, SCORES).passed


def test_the_screen_reports_how_well_the_humans_track_each_other():
    """Without it there is no way to see that the threshold may be asking more
    of the judge than the humans manage."""
    screen = correlation_screen(HUMANS["ann"], HUMANS, SCORES)
    assert sorted(screen.human_pairwise) == ["ann|bob", "ann|cal", "bob|cal"]
    assert 0.0 < screen.human_mean_r <= 1.0


def test_the_screen_is_relative_not_absolute():
    """The decision this replaced an absolute 0.80 with. A judge correlating
    below 0.80 but no worse than a typical pair of annotators must pass, or the
    screen rejects judges that are fine by the only standard available."""
    # r = 0.778, below Akoglu's 0.80 -- and exactly what these annotators
    # manage with each other, so rejecting it would be indefensible.
    loose = ["1", "0", "1", "0", "1", "1", "0", "0.5"]
    screen = correlation_screen(loose, HUMANS, SCORES)

    assert screen.mean_r < 0.80
    assert screen.z is not None and screen.z > -1.0
    assert screen.passed
    assert not screen.degraded


def test_a_judge_far_below_the_human_baseline_is_screened_out():
    inverted = ["0", "1", "0", "1", "0.5", "0", "1", "0.5"]
    screen = correlation_screen(inverted, HUMANS, SCORES)
    assert screen.z < -1.0 and not screen.passed


def test_the_screen_is_one_sided():
    """A judge correlating MORE than the humans is not a screening concern.
    Whether that is good is the question the kappa stage's super-consistent
    flag exists to raise, and answering it here would pre-empt that."""
    exact = HUMANS["ann"]
    screen = correlation_screen(exact, HUMANS, SCORES)
    assert screen.z > 1.0
    assert screen.passed


def test_two_raters_fall_back_to_the_absolute_convention_and_say_so():
    """Sigma over the pairwise correlations does not exist at one pair -- the
    same constraint as the kappa gate."""
    two = {"ann": HUMANS["ann"], "bob": HUMANS["bob"]}
    screen = correlation_screen(HUMANS["ann"], two, SCORES)

    assert screen.degraded and screen.z is None
    assert "not a measurement" in screen.reason


def test_an_unscored_label_is_rejected():
    with pytest.raises(ValueError, match="no numeric score"):
        correlation_screen(["maybe"], {"ann": ["1"]}, SCORES)


def test_the_absolute_convention_is_only_a_fallback():
    """0.80 survives only for the too-few-raters path, where it is labelled
    degraded. It is no longer the screen."""
    assert CORRELATION_THRESHOLD == 0.80
    screen = correlation_screen(HUMANS["ann"], HUMANS, SCORES)
    assert not screen.degraded and screen.z is not None


def test_passing_from_above_is_not_described_as_within_the_range():
    """Regression: a judge correlating MORE than the humans passes the
    one-sided screen, and saying it fell "within the range" was simply wrong
    for that case."""
    screen = correlation_screen(HUMANS["ann"], HUMANS, SCORES)
    assert screen.z > 1.0 and screen.passed
    assert "within the range" not in screen.reason
    assert "not meaningfully worse" in screen.reason


def test_the_screen_reports_both_correlations_rather_than_their_ratio():
    """The judge's r and the human baseline are what a reader can act on; the
    z between them is a fragile multiple of a three-sample spread."""
    screen = correlation_screen(HUMANS["ann"], HUMANS, SCORES)
    assert "z=" not in screen.reason
    assert f"{screen.mean_r:.3f}" in screen.reason
    assert f"{screen.human_mean_r:.3f}" in screen.reason
    assert screen.z is not None


def test_a_degraded_screen_says_so_rather_than_showing_a_z():
    two = {"ann": HUMANS["ann"], "bob": HUMANS["bob"]}
    screen = correlation_screen(HUMANS["ann"], two, SCORES)
    assert screen.z is None and "[DEGRADED]" in str(screen)
