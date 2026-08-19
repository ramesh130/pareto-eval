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


# --- weighted kappa ----------------------------------------------------------

ORDERED = ["0", "0.5", "1"]


@pytest.mark.parametrize("weights", ["linear", "quadratic"])
def test_with_two_categories_weighting_changes_nothing(weights):
    """A correctness pin, not a preference. With k=2 the only disagreement is
    the maximal one, so every weighting collapses to the unweighted case. If
    this drifts, the weight matrix is wrong."""
    a = ["0", "1", "0", "1", "1", "0"]
    b = ["0", "1", "1", "1", "0", "0"]
    plain = cohens_kappa(a, b)
    weighted = cohens_kappa(a, b, weights=weights, categories=["0", "1"])
    assert weighted.kappa == pytest.approx(plain.kappa)


def test_being_off_by_one_costs_less_than_being_wrong():
    """The reason weighted kappa exists. A judge that says 0.5 where a human
    said 1 is nearer to right than one that says 0, and unweighted kappa
    cannot tell those apart."""
    human = ["1", "1", "1", "0", "0", "0"]
    near = ["0.5", "1", "1", "0", "0", "0.5"]  # off by one, twice
    far = ["0", "1", "1", "0", "0", "1"]  # off by two, twice

    near_w = cohens_kappa(human, near, weights="linear", categories=ORDERED).kappa
    far_w = cohens_kappa(human, far, weights="linear", categories=ORDERED).kappa
    near_u = cohens_kappa(human, near, categories=ORDERED).kappa

    assert near_w > far_w
    assert near_w > near_u


def test_quadratic_is_more_forgiving_of_near_misses_than_linear():
    """Quadratic weights fall off with the square of the distance, so a
    one-step miss keeps more credit (0.75 vs 0.50) while a maximal miss keeps
    none under either. The schemes therefore only diverge on near misses --
    on maximal disagreements they are identical, which is why the comparison
    has to be made with off-by-one data."""
    human = ["1", "1", "1", "0", "0", "0"]
    near = ["0.5", "1", "1", "0", "0", "0.5"]
    far = ["0", "1", "1", "0", "0", "1"]

    near_lin = cohens_kappa(human, near, weights="linear", categories=ORDERED).kappa
    near_quad = cohens_kappa(human, near, weights="quadratic", categories=ORDERED).kappa
    far_lin = cohens_kappa(human, far, weights="linear", categories=ORDERED).kappa
    far_quad = cohens_kappa(human, far, weights="quadratic", categories=ORDERED).kappa

    assert near_quad > near_lin
    assert far_quad == pytest.approx(far_lin)


@pytest.mark.parametrize("weights", [None, "linear", "quadratic"])
def test_perfect_agreement_is_one_under_any_weighting(weights):
    labels = ["0", "0.5", "1", "0.5"]
    assert cohens_kappa(labels, labels, weights=weights, categories=ORDERED).kappa == 1.0


def test_weighting_without_an_explicit_order_is_refused():
    """Sorted order would rank 'high' below 'low'."""
    with pytest.raises(ValueError, match="needs `categories`"):
        cohens_kappa(["low"], ["high"], weights="linear")


def test_an_unknown_weighting_is_refused():
    with pytest.raises(ValueError, match="unknown weighting 'cubic'"):
        cohens_kappa(["0"], ["1"], weights="cubic", categories=ORDERED)


def test_a_label_outside_the_declared_order_is_refused():
    with pytest.raises(ValueError, match=r"not in categories"):
        cohens_kappa(["0", "7"], ["0", "1"], weights="linear", categories=ORDERED)


def test_repeated_categories_are_refused():
    with pytest.raises(ValueError, match="must not repeat"):
        cohens_kappa(["0"], ["0"], weights="linear", categories=["0", "0", "1"])


def test_widening_the_declared_scale_cannot_move_a_two_label_result():
    """A stronger form of the k=2 pin above, and not obvious: what matters is
    how many labels are USED, not how many are declared. With two in play the
    weight cancels -- (A-c)(1-w) over (1-c)(1-w) -- so no declared scale, however
    wide, can change the answer. Anything that makes this fail means weights
    are leaking in where they cannot legitimately apply."""
    a = ["0", "0", "0.5", "0.5", "0"]
    b = ["0", "0.5", "0.5", "0", "0"]

    narrow = cohens_kappa(a, b, weights="linear", categories=["0", "0.5"]).kappa
    wide = cohens_kappa(a, b, weights="linear", categories=ORDERED).kappa
    unweighted = cohens_kappa(a, b, categories=ORDERED).kappa

    assert narrow == pytest.approx(wide) == pytest.approx(unweighted)


def test_the_result_records_how_it_was_computed():
    result = cohens_kappa(["0"], ["1"], weights="linear", categories=ORDERED)
    assert result.weights == "linear"
    assert result.categories == ("0", "0.5", "1")


# --- implementation validation against derivable answers ---------------------
#
# These pin the arithmetic against values worked out by hand in the docstrings,
# rather than against a figure someone else published. That was the original
# plan -- reproduce NVIDIA's human baseline of 0.801 -- and it is not possible:
# the annotations behind that number were not released. See
# docs/related-work.md. An answer you can derive is a better anchor than one
# you can only cite.


def test_the_classic_two_by_two_worked_example():
    """Confusion matrix: both-yes 20, A-yes/B-no 5, A-no/B-yes 10, both-no 15.

        Po = (20 + 15) / 50                       = 0.70
        Pe = (25/50)(30/50) + (25/50)(20/50)      = 0.30 + 0.20 = 0.50
        k  = (0.70 - 0.50) / (1 - 0.50)           = 0.40
    """
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15

    result = cohens_kappa(a, b)
    assert result.observed_agreement == pytest.approx(0.70)
    assert result.expected_agreement == pytest.approx(0.50)
    assert result.kappa == pytest.approx(0.40)


def test_a_three_point_linear_weighted_worked_example():
    """A = [0, 0, 1, 1], B = [0, 0.5, 1, 0] on the ordered scale 0 / 0.5 / 1,
    where the linear agreement weights are 1 identical, 0.5 adjacent, 0 apart.

        Po = (1 + 0.5 + 1 + 0) / 4                             = 0.625
        marginals  A: 0->0.50, 1->0.50     B: 0->0.50, 0.5->0.25, 1->0.25
        Pe = 0.50(0.50*1 + 0.25*0.5) + 0.50(0.25*0.5 + 0.25*1) = 0.50
        k  = (0.625 - 0.50) / (1 - 0.50)                       = 0.25
    """
    a = ["0", "0", "1", "1"]
    b = ["0", "0.5", "1", "0"]

    result = cohens_kappa(a, b, weights="linear", categories=["0", "0.5", "1"])
    assert result.observed_agreement == pytest.approx(0.625)
    assert result.expected_agreement == pytest.approx(0.50)
    assert result.kappa == pytest.approx(0.25)
