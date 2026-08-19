import pytest

from pareto_eval.kappa import cohens_kappa, interpret


def test_perfect_agreement():
    r = cohens_kappa(["pass", "fail", "pass"], ["pass", "fail", "pass"])
    assert r.kappa == pytest.approx(1.0)
    assert r.interpretation == "almost perfect"


def test_always_pass_judge_on_skewed_data_scores_near_zero():
    """The reason kappa exists: high raw agreement, no real skill.

    A judge that answers "pass" every time on data that is 90% pass reaches
    90% observed agreement -- and kappa correctly calls it worthless.
    """
    human = ["pass"] * 9 + ["fail"]
    judge = ["pass"] * 10
    r = cohens_kappa(human, judge)
    assert r.observed_agreement == pytest.approx(0.9)
    assert r.kappa == pytest.approx(0.0)


def test_systematic_disagreement_is_negative():
    r = cohens_kappa(["pass", "fail", "pass", "fail"], ["fail", "pass", "fail", "pass"])
    assert r.kappa < 0
    assert r.interpretation == "poor"


def test_partial_agreement_lands_between():
    human = ["pass", "pass", "fail", "fail", "pass", "fail"]
    judge = ["pass", "pass", "fail", "pass", "pass", "fail"]
    r = cohens_kappa(human, judge)
    assert 0.0 < r.kappa < 1.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="same items"):
        cohens_kappa(["pass"], ["pass", "fail"])


def test_empty_input_raises():
    with pytest.raises(ValueError, match="at least one"):
        cohens_kappa([], [])


@pytest.mark.parametrize(
    "value,expected",
    [(-0.1, "poor"), (0.1, "slight"), (0.3, "fair"),
     (0.5, "moderate"), (0.7, "substantial"), (0.9, "almost perfect")],
)
def test_interpretation_bands(value, expected):
    assert interpret(value) == expected
