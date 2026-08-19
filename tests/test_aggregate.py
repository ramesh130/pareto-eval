import pytest

from pareto_eval.aggregate import aggregate, aggregate_all, percentile_nearest_rank
from pareto_eval.types import RunResult


def warmup_row(variant="v", cost=0.01, latency=5000.0):
    r = row(variant=variant, task="__warmup__", score=0.0, cost=cost, latency=latency)
    r.meta["warmup"] = True
    return r


def row(variant="v", task="t", score=1.0, cost=0.10, latency=100.0, error=None):
    return RunResult(
        variant_id=variant,
        task_id=task,
        output="out",
        score=score,
        cost_usd=cost,
        latency_ms=latency,
        tokens_in=10,
        tokens_out=5,
        error=error,
    )


# --- the three rules ---------------------------------------------------------


def test_quality_is_the_mean_of_task_scores():
    point = aggregate([row(task="a", score=1.0), row(task="b", score=0.0)])
    assert point.values["quality"] == pytest.approx(0.5)


def test_cost_is_summed_not_averaged():
    """Cost is the bill for one full run of the suite, not a per-task figure."""
    point = aggregate([row(task="a", cost=0.10), row(task="b", cost=0.30)])
    assert point.values["cost_usd"] == pytest.approx(0.40)


def test_latency_is_the_tail_not_the_mean():
    """Two slow tasks out of twenty barely move a mean and are exactly what
    hurts in production. p95 has to see them."""
    rows = [row(task=f"t{i}", latency=100.0) for i in range(18)]
    rows += [row(task="slow1", latency=9000.0), row(task="slow2", latency=9000.0)]
    point = aggregate(rows)

    mean = sum(r.latency_ms for r in rows) / len(rows)
    assert mean == pytest.approx(990.0)
    assert point.values["latency_p95_ms"] == 9000.0


def test_p95_of_twenty_tasks_sits_below_a_lone_outlier():
    """Nearest-rank p95 of 20 samples is the 19th, so one freak task stays
    above the line. p95 is a tail measure, not a maximum, and the run records
    latency_max_ms alongside it rather than letting that be a surprise."""
    rows = [row(task=f"t{i}", latency=100.0) for i in range(19)]
    rows.append(row(task="freak", latency=9000.0))
    point = aggregate(rows)

    assert point.values["latency_p95_ms"] == 100.0
    assert point.meta["latency_max_ms"] == 9000.0
    assert point.meta["p95_rank"] == "rank 19 of 20"


# --- p95 on short suites -----------------------------------------------------


def test_p95_of_a_four_task_suite_is_the_maximum_and_says_so():
    rows = [row(task=f"t{i}", latency=lat) for i, lat in enumerate([10.0, 20.0, 30.0, 40.0])]
    point = aggregate(rows)
    assert point.values["latency_p95_ms"] == 40.0
    assert point.meta["p95_rank"] == "rank 4 of 4"


def test_p95_never_invents_a_latency_that_did_not_occur():
    observed = [10.0, 20.0, 30.0, 40.0, 55.0]
    rows = [row(task=f"t{i}", latency=lat) for i, lat in enumerate(observed)]
    assert aggregate(rows).values["latency_p95_ms"] in observed


def test_nearest_rank_picks_the_ninety_fifth_of_a_hundred():
    value, rank = percentile_nearest_rank([float(i) for i in range(1, 101)], 0.95)
    assert (value, rank) == (95.0, 95)


def test_percentile_of_a_single_value_is_that_value():
    assert percentile_nearest_rank([42.0], 0.95) == (42.0, 1)


def test_percentile_of_nothing_raises():
    with pytest.raises(ValueError, match="empty sequence"):
        percentile_nearest_rank([], 0.95)


# --- refusing to produce a misleading point ----------------------------------


def test_an_errored_task_refuses_aggregation_rather_than_scoring_zero():
    rows = [row(task="ok"), row(task="broke", score=0.0, error="529 overloaded")]
    with pytest.raises(ValueError, match="Refusing to aggregate"):
        aggregate(rows)


def test_the_refusal_names_which_tasks_failed():
    rows = [row(task="ok"), row(task="broke", error="timeout")]
    with pytest.raises(ValueError, match="'broke': 'timeout'"):
        aggregate(rows)


def test_duplicate_task_rows_are_rejected_because_cost_would_double_count():
    with pytest.raises(ValueError, match="duplicate rows for task"):
        aggregate([row(task="a"), row(task="a")])


def test_aggregating_zero_rows_raises():
    with pytest.raises(ValueError, match="cannot aggregate zero results"):
        aggregate([])


def test_mixing_variants_in_one_point_is_rejected():
    with pytest.raises(ValueError, match="takes one variant's rows"):
        aggregate([row(variant="a", task="t1"), row(variant="b", task="t2")])


# --- whole runs --------------------------------------------------------------


def test_a_run_becomes_one_point_per_variant_in_first_seen_order():
    rows = [
        row(variant="fast", task="a"),
        row(variant="slow", task="a"),
        row(variant="fast", task="b"),
        row(variant="slow", task="b"),
    ]
    assert [p.variant_id for p in aggregate_all(rows)] == ["fast", "slow"]


def test_variants_that_ran_different_task_counts_are_rejected():
    """Two points built from different task sets are not comparable, and the
    frontier would compare them anyway without complaining."""
    rows = [row(variant="a", task="t1"), row(variant="a", task="t2"), row(variant="b", task="t1")]
    with pytest.raises(ValueError, match="ran different numbers of tasks"):
        aggregate_all(rows)


def test_the_point_records_how_it_was_computed():
    point = aggregate([row(task="a"), row(task="b")])
    assert point.n_tasks == 2
    assert point.meta["aggregation"]["cost_usd"] == "sum across tasks"
    assert point.meta["aggregation"]["latency_p95_ms"] == "p95, nearest-rank"
    assert point.meta["tokens_in"] == 20


def test_caller_metadata_is_carried_onto_the_point():
    point = aggregate([row()], meta={"dry_run": True})
    assert point.meta["dry_run"] is True


# --- warm-up rows ------------------------------------------------------------


def test_a_warm_up_row_does_not_reach_the_operating_point():
    """A cold first call is connection setup, not a measurement of the model.
    Leaving it in let it decide p95 on a short suite."""
    point = aggregate([warmup_row(latency=5000.0), row(task="a"), row(task="b")])

    assert point.n_tasks == 2
    assert point.values["latency_p95_ms"] == 100.0
    assert point.meta["warmup_rows_excluded"] == 1


def test_warm_up_cost_is_not_charged_to_the_cost_axis():
    """The axis is the bill for one full run of the suite; a warm-up is
    harness overhead, and charging it would inflate whichever vendor went
    first. The row still exists on disk, so the spend is not hidden."""
    point = aggregate([warmup_row(cost=0.99), row(task="a", cost=0.10)])
    assert point.values["cost_usd"] == pytest.approx(0.10)


def test_a_run_of_nothing_but_warm_ups_says_so():
    with pytest.raises(ValueError, match="every row was a warm-up"):
        aggregate([warmup_row()])


def test_warm_ups_do_not_upset_the_equal_task_count_check():
    rows = [
        warmup_row(variant="a"),
        row(variant="a", task="t1"),
        row(variant="b", task="t1"),
    ]
    assert [p.variant_id for p in aggregate_all(rows)] == ["a", "b"]
