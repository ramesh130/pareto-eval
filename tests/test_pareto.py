import pytest

from pareto_eval.pareto import dominated_by, dominates, frontier
from pareto_eval.types import DEFAULT_AXES, OperatingPoint


def op(vid, quality, cost, latency):
    return OperatingPoint(
        variant_id=vid,
        values={"quality": quality, "cost_usd": cost, "latency_p95_ms": latency},
        n_tasks=10,
    )


def test_strictly_better_point_dominates():
    better = op("a", 0.9, 1.0, 1000)
    worse = op("b", 0.8, 2.0, 2000)
    assert dominates(better, worse, DEFAULT_AXES)
    assert not dominates(worse, better, DEFAULT_AXES)


def test_trade_off_is_not_domination():
    # Higher quality but more expensive: a real trade, both stay on the frontier.
    high_quality = op("a", 0.95, 5.0, 1000)
    cheap = op("b", 0.80, 0.5, 1000)
    assert not dominates(high_quality, cheap, DEFAULT_AXES)
    assert not dominates(cheap, high_quality, DEFAULT_AXES)
    assert len(frontier([high_quality, cheap])) == 2


def test_equal_points_do_not_dominate_each_other():
    a, b = op("a", 0.9, 1.0, 1000), op("b", 0.9, 1.0, 1000)
    assert not dominates(a, b, DEFAULT_AXES)
    assert len(frontier([a, b])) == 2


def test_tie_on_one_axis_still_dominates_when_better_elsewhere():
    a = op("a", 0.9, 1.0, 1000)
    b = op("b", 0.9, 2.0, 1000)  # same quality and latency, strictly worse cost
    assert dominates(a, b, DEFAULT_AXES)


def test_frontier_drops_dominated_and_preserves_order():
    pts = [
        op("cheap", 0.70, 0.10, 500),
        op("dominated", 0.60, 0.50, 900),   # worse than cheap on every axis
        op("balanced", 0.85, 1.00, 800),
        op("premium", 0.95, 8.00, 3000),
    ]
    got = [p.variant_id for p in frontier(pts)]
    assert got == ["cheap", "balanced", "premium"]


def test_frontier_of_empty_input_is_empty():
    assert frontier([]) == []


def test_single_point_is_its_own_frontier():
    assert [p.variant_id for p in frontier([op("only", 0.5, 1.0, 100)])] == ["only"]


def test_dominated_by_names_the_winners():
    loser = op("loser", 0.5, 5.0, 5000)
    winner = op("winner", 0.9, 1.0, 1000)
    unrelated = op("cheap", 0.4, 0.1, 100)
    assert [p.variant_id for p in dominated_by(loser, [winner, unrelated, loser])] == ["winner"]
    assert dominated_by(winner, [winner, unrelated, loser]) == []


def test_duplicate_variant_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate variant_id"):
        frontier([op("same", 0.9, 1.0, 100), op("same", 0.8, 2.0, 200)])


def test_missing_axis_raises_with_a_useful_message():
    incomplete = OperatingPoint(variant_id="x", values={"quality": 0.9})
    with pytest.raises(KeyError, match="cost_usd"):
        frontier([incomplete])
