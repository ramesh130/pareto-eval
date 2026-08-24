import json

import pytest

from pareto_eval.calibration import (
    CalibrationRecord,
    Verdict,
    calibrate,
    load_calibration,
    save_calibration,
)
from pareto_eval.judge import judge_labelset
from pareto_eval.labelset import from_rows, load_labelset, save_labelset
from pareto_eval.providers.fake import FakeProvider, FakeReply

LABELS = {"0": 0.0, "0.5": 0.5, "1": 1.0}
RUBRIC = "1 fully addresses, 0.5 partial, 0 fails."


def rows(n=6, raters=("ann", "bob", "cal")):
    pattern = ["1", "0", "0.5", "1", "0", "0.5"]
    out = []
    for i in range(n):
        base = pattern[i % len(pattern)]
        out.append({
            "item_id": f"i{i}",
            "input": f"q{i}",
            "output": f"a{i}",
            "labels": {r: base for r in raters},
        })
    return out


def make(rows_=None, **kw):
    return from_rows(
        name=kw.get("name", "demo"),
        source="https://example.invalid",
        rubric=RUBRIC,
        labels=kw.get("labels", LABELS),
        rows=rows_ if rows_ is not None else rows(),
    )


# --- the format --------------------------------------------------------------


def test_a_label_set_exposes_ratings_aligned_by_item():
    ls = make()
    assert ls.raters == ("ann", "bob", "cal")
    assert ls.ratings()["ann"] == [i["labels"]["ann"] for i in rows()]


def test_the_scale_keeps_its_declared_order():
    """Ascending order is the claim that 0.5 sits between 0 and 1, which is
    what weighted kappa needs."""
    assert make().scale == ("0", "0.5", "1")


def test_a_label_outside_the_scale_is_rejected():
    bad = rows()
    bad[0]["labels"]["ann"] = "excellent"
    with pytest.raises(ValueError, match="not in the declared scale"):
        make(bad)


def test_every_rater_must_label_every_item():
    """Otherwise the pairwise kappas are computed over different item sets."""
    bad = rows()
    del bad[1]["labels"]["cal"]
    with pytest.raises(ValueError, match="Every rater must label every item"):
        make(bad)


def test_duplicate_item_ids_are_rejected():
    bad = rows()
    bad[1]["item_id"] = bad[0]["item_id"]
    with pytest.raises(ValueError, match="duplicate item_id"):
        make(bad)


def test_a_label_scoring_outside_zero_to_one_is_rejected():
    with pytest.raises(ValueError, match="outside 0.0-1.0"):
        make(labels={"0": 0.0, "1": 7.0})


def test_a_label_set_round_trips_through_disk(tmp_path):
    ls = make()
    path = tmp_path / "ls.json"
    save_labelset(ls, path)
    reloaded = load_labelset(path)
    assert reloaded.ratings() == ls.ratings()
    assert reloaded.scale == ls.scale


def test_editing_a_label_changes_the_fingerprint(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    save_labelset(make(), a)
    changed = rows()
    changed[0]["labels"]["ann"] = "0"
    save_labelset(make(changed), b)
    assert load_labelset(a).content_hash != load_labelset(b).content_hash


# --- judging a label set -----------------------------------------------------


def echoing(rater):
    """A judge that reproduces one rater exactly."""
    seen = iter([r["labels"][rater] for r in rows()])
    return FakeProvider(lambda req: FakeReply(text=next(seen), tokens_in=20, tokens_out=1))


def test_judging_a_label_set_aligns_the_judge_with_the_humans():
    graded = judge_labelset(make(), echoing("ann"), judge_model="claude-haiku-4-5")
    assert graded.n_items == 6
    assert list(graded.judge_labels) == graded.ratings["ann"]
    assert graded.spend_usd > 0


def test_unparseable_verdicts_are_dropped_from_both_sides_and_counted():
    """A judge label and a human label must describe the same item, or the
    kappas are meaningless."""
    replies = iter(["1", "waffle", "0.5", "1", "0", "0.5"])
    provider = FakeProvider(lambda req: FakeReply(text=next(replies)))
    graded = judge_labelset(make(), provider, judge_model="claude-haiku-4-5")

    assert graded.n_unparseable == 1
    assert graded.n_items == 5
    assert all(len(v) == 5 for v in graded.ratings.values())


def test_a_judge_that_never_complies_leaves_nothing_to_calibrate():
    provider = FakeProvider(lambda req: FakeReply(text="hmm"))
    with pytest.raises(ValueError, match="nothing to calibrate against"):
        judge_labelset(make(), provider, judge_model="claude-haiku-4-5")


# --- the record --------------------------------------------------------------


def test_a_calibration_records_what_it_was_measured_on(tmp_path):
    """A verdict says 'this judge, on this rubric, against these raters'. The
    bindings are what stop it licensing a judge elsewhere."""
    ls = make()
    graded = judge_labelset(ls, echoing("ann"), judge_model="claude-haiku-4-5")
    result = calibrate(
        list(graded.judge_labels), graded.ratings, weights=None, categories=ls.scale
    )
    record = CalibrationRecord(
        result=result,
        judge_model="claude-haiku-4-5",
        labelset=ls.name,
        labelset_hash=ls.content_hash,
        weights=None,
        judge_spend_usd=graded.spend_usd,
    )
    path = tmp_path / "calibration.json"
    save_calibration(record, path)

    stored = json.loads(path.read_text())
    assert stored["judge_model"] == "claude-haiku-4-5"
    assert stored["labelset"] == "demo"
    assert stored["labelset_hash"] == ls.content_hash

    reloaded = load_calibration(path)
    assert reloaded.result.verdict is result.verdict
    assert reloaded.result.may_report_quality == result.may_report_quality


def test_a_reloaded_calibration_can_gate_aggregation(tmp_path):
    from pareto_eval.calibration import CalibrationResult

    record = CalibrationRecord(
        result=CalibrationResult(
            verdict=Verdict.BELOW_BASELINE, judge_kappa=0.1, n_items=10,
            degraded=False, reason="too low", per_human_kappa={},
        ),
        judge_model="m", labelset="demo", labelset_hash="abc", weights="linear",
    )
    path = tmp_path / "c.json"
    save_calibration(record, path)
    assert load_calibration(path).result.may_report_quality is False


def test_reformatting_a_label_set_does_not_change_its_identity(tmp_path):
    """Regression: the hash was over file bytes, so writing a set and reading
    it back gave two different fingerprints for identical content. The
    fingerprint is a binding used to detect real change, and it is worth
    nothing if indentation breaks it."""
    ls = make()
    path = tmp_path / "ls.json"
    save_labelset(ls, path)
    assert load_labelset(path).content_hash == ls.content_hash

    reindented = json.dumps(json.loads(path.read_text()), indent=8)
    (tmp_path / "wide.json").write_text(reindented, encoding="utf-8")
    assert load_labelset(tmp_path / "wide.json").content_hash == ls.content_hash


# --- per-item labels are persisted -------------------------------------------


def test_judge_labels_are_persisted_as_they_land(tmp_path):
    """Same rule as run rows: the calls cost money, so re-analysing what was
    already paid for must be free. Without this a calibration threw away 200
    labels and any later question meant paying again."""
    from pareto_eval.judge import read_item_judgements

    path = tmp_path / "c.labels.jsonl"
    graded = judge_labelset(
        make(), echoing("ann"), judge_model="claude-haiku-4-5", record_path=path
    )

    stored = read_item_judgements(path)
    assert [j.label for j in stored] == list(graded.judge_labels)
    assert [j.item_id for j in stored] == [r["item_id"] for r in rows()]
    assert all(j.cost_usd > 0 for j in stored)


def test_persisted_labels_carry_no_human_labels(tmp_path):
    """Human labels belong to whoever published the label set -- NVIDIA's are
    CC BY-SA. This file is ours; item_id joins them back together."""

    path = tmp_path / "c.labels.jsonl"
    judge_labelset(make(), echoing("ann"), judge_model="claude-haiku-4-5", record_path=path)

    fields = set(json.loads(path.read_text().splitlines()[0]))
    assert fields == {"item_id", "label", "cost_usd", "latency_ms",
                      "tokens_in", "tokens_out", "error"}


def test_an_unparseable_item_is_still_recorded_with_its_reason(tmp_path):
    from pareto_eval.judge import read_item_judgements

    replies = iter(["1", "waffle", "0.5", "1", "0", "0.5"])
    provider = FakeProvider(lambda req: FakeReply(text=next(replies)))
    path = tmp_path / "c.labels.jsonl"
    judge_labelset(make(), provider, judge_model="claude-haiku-4-5", record_path=path)

    stored = read_item_judgements(path)
    assert len(stored) == 6  # every item accounted for, not just the usable ones
    bad = [j for j in stored if j.label is None]
    assert len(bad) == 1 and "no declared label" in bad[0].error


def test_a_failed_correlation_screen_blocks_the_gate_whatever_kappa_says(tmp_path):
    """A judge that cannot even track the humans never earned the right to be
    measured on agreement, so a kappa verdict computed anyway licenses nothing."""
    from pareto_eval.calibration import CalibrationResult
    from pareto_eval.correlation import CorrelationResult

    record = CalibrationRecord(
        result=CalibrationResult(
            verdict=Verdict.HUMAN_LIKE, judge_kappa=0.7, n_items=10,
            degraded=False, reason="agrees like a typical annotator.", per_human_kappa={},
        ),
        correlation=CorrelationResult(
            mean_r=0.4, per_human={}, human_pairwise={}, passed=False,
            reason="meaningfully worse than a typical pair of annotators.", z=-3.1,
        ),
        judge_model="m", labelset="demo", labelset_hash="abc", weights=None,
    )
    assert record.result.may_report_quality is True
    assert record.may_report_quality is False
    assert "screened out on correlation" in record.reason

    path = tmp_path / "c.json"
    save_calibration(record, path)
    assert load_calibration(path).may_report_quality is False


def test_the_calibration_record_still_stores_the_z(tmp_path):
    """Not shown by default, always recorded -- an audit trail is a different
    thing from a headline."""
    import json as _json

    from pareto_eval.calibration import CalibrationResult

    record = CalibrationRecord(
        result=CalibrationResult(
            verdict=Verdict.SUPER_CONSISTENT, judge_kappa=0.62, n_items=200,
            degraded=False, reason="agrees more than they agree with each other.",
            z=1.46, per_human_kappa={},
        ),
        judge_model="m", labelset="demo", labelset_hash="abc", weights="quadratic",
    )
    path = tmp_path / "c.json"
    save_calibration(record, path)
    assert _json.loads(path.read_text())["z"] == 1.46
    assert load_calibration(path).result.z == 1.46
