import pytest

from pareto_eval.gate import (
    Baseline,
    NotComparable,
    assert_comparable,
    gate,
    load_baseline,
    provenance_of,
    save_baseline,
)
from pareto_eval.types import OperatingPoint


def op(vid, quality, cost, latency, **meta):
    return OperatingPoint(vid, {"quality": quality, "cost_usd": cost,
                                "latency_p95_ms": latency}, n_tasks=20, meta=meta)


def baseline(*points, **prov):
    return Baseline(name="b", points=tuple(points),
                    provenance={"suite": "s@1:abc", "prices": {"anthropic": "2026-08-19"},
                                "judges": [], "judge_prompts": [], "judge_labelsets": [], **prov})


PROV = {"suite": "s@1:abc", "prices": {"anthropic": "2026-08-19"},
        "judges": [], "judge_prompts": [], "judge_labelsets": []}


# --- the distinction the project exists for ----------------------------------


def test_a_variant_beaten_on_every_axis_blocks():
    result = gate([op("v", 0.5, 2.0, 2000)], baseline(op("v", 0.9, 1.0, 1000)))
    assert not result.passed
    assert result.blocked[0].better_on == ("quality", "cost_usd", "latency_p95_ms")


def test_raising_quality_while_tripling_cost_is_a_trade_not_a_failure():
    """The demo this milestone exists for. A human decides whether the trade is
    wanted; the gate must not decide for them."""
    result = gate([op("v", 1.0, 3.0, 1000)], baseline(op("v", 0.7, 1.0, 1000)))
    assert result.passed
    assert not result.blocked and not result.set_aside


def test_trading_quality_for_a_large_cost_cut_is_also_not_a_failure():
    result = gate([op("v", 0.9, 0.1, 1000)], baseline(op("v", 1.0, 5.0, 1000)))
    assert result.passed


def test_the_failure_names_the_winner_and_the_axes():
    """"Regression detected" is not actionable."""
    described = gate([op("v", 0.5, 2.0, 2000)],
                     baseline(op("w", 0.9, 1.0, 1000))).blocked[0].describe()
    assert "`v` is beaten by baseline `w`" in described
    assert "quality, cost_usd, latency_p95_ms" in described


# --- what the gate refuses to act on -----------------------------------------


def test_a_latency_only_domination_never_fails_a_build():
    """Execution order biases that axis: reversing variant order flipped which
    point was called dominated."""
    result = gate([op("v", 0.9, 1.0, 2400)], baseline(op("v", 0.9, 1.0, 800)))
    assert result.passed
    assert len(result.set_aside) == 1
    assert "execution order" in result.set_aside[0].set_aside


def test_latency_alongside_a_real_axis_still_blocks():
    """Only a domination resting ONLY on latency is set aside."""
    result = gate([op("v", 0.5, 1.0, 2400)], baseline(op("v", 0.9, 1.0, 800)))
    assert not result.passed


def test_a_non_deterministic_variant_is_never_blocked_on():
    """Temperature above zero moves the frontier with no code change, so this
    compares one draw against another."""
    result = gate([op("v", 0.5, 2.0, 2000, nondeterministic=True)],
                  baseline(op("v", 0.9, 1.0, 1000)))
    assert result.passed
    assert "one draw against another" in result.set_aside[0].set_aside


def test_a_non_deterministic_baseline_counts_too():
    result = gate([op("v", 0.5, 2.0, 2000)],
                  baseline(op("v", 0.9, 1.0, 1000, nondeterministic=True)))
    assert result.passed


def test_a_quality_drop_a_conflicted_judge_may_have_caused_is_set_aside():
    """Calibration cannot detect self-preference, because calibrating never
    exercises it."""
    conflicted = {"judged_by": "claude-haiku-4-5", "model": "claude-sonnet-5"}
    result = gate([op("v", 0.5, 1.0, 1000, **conflicted)],
                  baseline(op("v", 0.9, 1.0, 1000, **conflicted)))
    assert result.passed
    assert "may be the judge's" in result.set_aside[0].set_aside


def test_a_judge_from_another_vendor_raises_no_such_doubt():
    clean = {"judged_by": "gpt-5.6-luna", "model": "claude-sonnet-5"}
    result = gate([op("v", 0.5, 1.0, 1000, **clean)],
                  baseline(op("v", 0.9, 1.0, 1000, **clean)))
    assert not result.passed


def test_a_conflicted_judge_does_not_excuse_a_cost_regression():
    """The doubt is about quality; cost is measured from token counts."""
    conflicted = {"judged_by": "claude-haiku-4-5", "model": "claude-sonnet-5"}
    result = gate([op("v", 0.9, 5.0, 1000, **conflicted)],
                  baseline(op("v", 0.9, 1.0, 1000, **conflicted)))
    assert not result.passed


def test_acting_on_nothing_is_reported_rather_than_passed_quietly():
    result = gate([op("v", 0.9, 1.0, 2400)], baseline(op("v", 0.9, 1.0, 800)))
    assert result.passed and result.acted_on_nothing


def test_a_clean_pass_is_not_confused_with_acting_on_nothing():
    result = gate([op("v", 1.0, 0.5, 500)], baseline(op("v", 0.9, 1.0, 1000)))
    assert result.passed and not result.acted_on_nothing


# --- what the gate refuses to compare ----------------------------------------


@pytest.mark.parametrize(
    "field,value,expected",
    [
        ("suite", "s@2:def", "Suites are versioned data"),
        ("judges", ["claude-opus-5"], "Judge choice moves the quality axis"),
        ("judge_prompts", ["deadbeef"], "wording changed"),
        ("judge_labelsets", ["other-domain"], "different kind of work"),
    ],
)
def test_a_provenance_mismatch_refuses_the_comparison(field, value, expected):
    with pytest.raises(NotComparable, match=expected):
        assert_comparable(baseline(op("v", 0.9, 1.0, 1000)), {**PROV, field: value})


def test_a_price_table_mismatch_refuses_the_comparison():
    """Sonnet 5's introductory rate reverting is enough to move a frontier."""
    candidate = {**PROV, "prices": {"anthropic": "2026-09-01"}}
    with pytest.raises(NotComparable, match="priced at different rates"):
        assert_comparable(baseline(op("v", 0.9, 1.0, 1000)), candidate)


def test_matching_provenance_compares_fine():
    assert_comparable(baseline(op("v", 0.9, 1.0, 1000)), dict(PROV))  # does not raise


def test_a_candidate_with_no_points_cannot_be_gated():
    with pytest.raises(NotComparable, match="no operating points"):
        gate([], baseline(op("v", 0.9, 1.0, 1000)))


# --- bookkeeping -------------------------------------------------------------


def test_new_and_missing_variants_are_reported_not_failed():
    result = gate([op("added", 0.9, 1.0, 1000)], baseline(op("gone", 0.9, 1.0, 1000)))
    assert result.new_variants == ("added",) and result.missing_variants == ("gone",)


def test_an_improvement_is_named():
    result = gate([op("v", 1.0, 0.5, 500)], baseline(op("v", 0.9, 1.0, 1000)))
    assert result.improved == ("v",)


def test_a_baseline_round_trips(tmp_path):
    points = [op("v", 0.9, 1.0, 1000, nondeterministic=True)]
    save_baseline(tmp_path / "b.json", "smoke", points, PROV, created_at="2026-08-24")
    back = load_baseline(tmp_path / "b.json")
    assert back.name == "smoke" and back.provenance == PROV
    assert back.points[0].values == points[0].values
    assert back.points[0].meta["nondeterministic"] is True


def test_a_baseline_from_a_different_format_version_is_refused(tmp_path):
    import json

    path = tmp_path / "b.json"
    save_baseline(path, "smoke", [op("v", 0.9, 1.0, 1000)], PROV)
    raw = json.loads(path.read_text())
    raw["version"] = 99
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="baseline format version"):
        load_baseline(path)


def test_provenance_is_read_from_the_manifest_and_the_points():
    manifest = {"suite": {"fingerprint": "s@1:abc"},
                "price_tables": [{"provider": "openai", "as_of": "2026-08-19"}]}
    points = [op("v", 0.9, 1.0, 1000, judged_by="m", judge_prompt="abc123",
                 judge_labelset="our-rubrics-v1")]
    prov = provenance_of(manifest, points)
    assert prov == {"suite": "s@1:abc", "prices": {"openai": "2026-08-19"},
                    "judges": ["m"], "judge_prompts": ["abc123"],
                    "judge_labelsets": ["our-rubrics-v1"]}
