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
    screen = correlation_screen(HUMANS["ann"], HUMANS, SCORES)
    assert screen.mean_r > 0.8 and screen.passed


def test_a_judge_that_ignores_the_humans_fails():
    noise = ["0", "1", "0", "1", "1", "0", "1", "0"]
    assert not correlation_screen(noise, HUMANS, SCORES).passed


def test_the_screen_reports_how_well_the_humans_track_each_other():
    """Without it there is no way to see that the threshold may be asking more
    of the judge than the humans manage."""
    screen = correlation_screen(HUMANS["ann"], HUMANS, SCORES)
    assert sorted(screen.human_pairwise) == ["ann|bob", "ann|cal", "bob|cal"]
    assert 0.0 < screen.human_mean_r <= 1.0


def test_a_threshold_above_the_human_ceiling_is_flagged():
    """A borrowed constant applied to data with a lower ceiling rejects judges
    that are fine by the only standard available -- the same failure that made
    an absolute kappa gate untenable."""
    screen = correlation_screen(HUMANS["ann"], HUMANS, SCORES, threshold=0.99)
    assert screen.threshold_exceeds_humans
    assert not screen.passed


def test_an_unscored_label_is_rejected():
    with pytest.raises(ValueError, match="no numeric score"):
        correlation_screen(["maybe"], {"ann": ["1"]}, SCORES)


def test_the_default_threshold_is_the_borrowed_convention():
    assert CORRELATION_THRESHOLD == 0.80
