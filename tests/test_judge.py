import json

import pytest
import yaml

from pareto_eval.aggregate import aggregate_all
from pareto_eval.calibration import CalibrationRecord, CalibrationResult, Verdict
from pareto_eval.judge import (
    apply_judgements,
    judge_run,
    judge_spend,
    read_judgements,
)
from pareto_eval.providers.fake import FakeProvider, FakeReply
from pareto_eval.runner import read_results, run_suite
from pareto_eval.scorers.llm_judge import JudgeError, build_prompt, parse_label
from pareto_eval.suite import load_suite
from pareto_eval.types import Output, ToolCall

RUBRIC = "Pass if the answer names Canberra. Fail otherwise."
JUDGE_MODEL = "claude-haiku-4-5"


def judge_suite(tmp_path, labels=None):
    (tmp_path / "prompts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "prompts" / "p.md").write_text("be terse", encoding="utf-8")
    task = {"id": "capital", "input": "capital of Australia?",
            "scorer": "llm_judge", "rubric": RUBRIC}
    if labels:
        task["labels"] = labels
    (tmp_path / "tasks.yaml").write_text(
        yaml.safe_dump({
            "suite": "t", "version": 1, "defaults": {"max_tokens": 64},
            "judge": {"labelset": "demo", "weights": "quadratic"},
            "variants": [{"id": "v", "model": "claude-sonnet-5", "prompt": "prompts/p.md"}],
            "tasks": [task],
        }),
        encoding="utf-8",
    )
    return load_suite(tmp_path)


def answering(text):
    return FakeProvider(lambda r: FakeReply(text=text, tokens_in=50, tokens_out=2))


# --- prompt and parsing (pure) -----------------------------------------------


def test_the_prompt_carries_the_rubric_the_task_and_the_response():
    prompt = build_prompt(Output(text="Canberra"), "capital of Australia?",
                          {"rubric": RUBRIC})
    assert RUBRIC in prompt and "capital of Australia?" in prompt and "Canberra" in prompt
    assert "pass, fail" in prompt


def test_tool_calls_are_shown_to_the_judge():
    out = Output(text="", tool_calls=(ToolCall("get_forecast", {"location": "Sydney"}),))
    assert "get_forecast" in build_prompt(out, "weather?", {"rubric": RUBRIC})


def test_an_empty_response_is_described_rather_than_left_blank():
    assert "returned nothing" in build_prompt(Output(text=""), "q", {"rubric": RUBRIC})


@pytest.mark.parametrize("reply", ["pass", "PASS", "  pass  ", "Reasoning...\npass",
                                   "**pass**", "pass."])
def test_a_declared_label_is_recognised_however_it_is_dressed(reply):
    assert parse_label(reply, {"rubric": RUBRIC}) == "pass"


def test_a_reply_outside_the_vocabulary_is_an_error_not_a_guess():
    """A judge that will not answer in the required form is a broken
    instrument, and rounding it to the nearest label is how its bias gets in."""
    with pytest.raises(JudgeError, match="no declared label"):
        parse_label("It seems mostly fine, I'd say roughly acceptable", {"rubric": RUBRIC})


def test_a_custom_label_scale_is_honoured():
    expectation = {"rubric": RUBRIC, "labels": {"good": 1.0, "partial": 0.5, "bad": 0.0}}
    assert parse_label("partial", expectation) == "partial"


# --- the pass ----------------------------------------------------------------


def test_the_runner_leaves_judge_rows_unscored(tmp_path):
    suite = judge_suite(tmp_path / "s")
    run = run_suite(suite, answering("Canberra"), out_dir=tmp_path / "runs")
    assert run.results[0].score is None
    assert run.results[0].meta["pending_scorer"] == "llm_judge"


def test_judging_fills_in_the_score(tmp_path):
    suite = judge_suite(tmp_path / "s")
    run = run_suite(suite, answering("Canberra"), out_dir=tmp_path / "runs")

    judgements = judge_run(run.directory, suite, list(run.results), answering("pass"),
                           judge_model=JUDGE_MODEL)
    assert [(j.label, j.score) for j in judgements] == [("pass", 1.0)]


def test_the_judges_cost_is_recorded_but_never_charged_to_the_variant(tmp_path):
    """The judge is the instrument, not the system under test."""
    suite = judge_suite(tmp_path / "s")
    run = run_suite(suite, answering("Canberra"), out_dir=tmp_path / "runs")
    before = run.results[0].cost_usd

    judgements = judge_run(run.directory, suite, list(run.results), answering("pass"),
                           judge_model=JUDGE_MODEL)
    merged = apply_judgements(list(run.results), judgements)

    assert judge_spend(judgements) > 0
    assert merged[0].cost_usd == before
    assert merged[0].meta["judge_cost_usd"] == judgements[0].cost_usd


def test_judgements_are_persisted_as_they_land(tmp_path):
    suite = judge_suite(tmp_path / "s")
    run = run_suite(suite, answering("Canberra"), out_dir=tmp_path / "runs")
    judge_run(run.directory, suite, list(run.results), answering("pass"),
              judge_model=JUDGE_MODEL)

    stored = read_judgements(run.directory)
    assert [j.label for j in stored] == ["pass"]
    assert stored[0].judge_model == JUDGE_MODEL


def test_the_raw_rows_on_disk_are_left_untouched_by_judging(tmp_path):
    suite = judge_suite(tmp_path / "s")
    run = run_suite(suite, answering("Canberra"), out_dir=tmp_path / "runs")
    judge_run(run.directory, suite, list(run.results), answering("pass"),
              judge_model=JUDGE_MODEL)

    reread = [r for r in read_results(run.directory) if r.task_id != "__warmup__"]
    assert reread[0].score is None  # judging writes a separate file


def test_an_unparseable_verdict_is_recorded_rather_than_crashing_the_pass(tmp_path):
    """The call was made and billed, and a judge that will not comply is a
    finding about the judge."""
    suite = judge_suite(tmp_path / "s")
    run = run_suite(suite, answering("Canberra"), out_dir=tmp_path / "runs")

    judgements = judge_run(run.directory, suite, list(run.results),
                           answering("hard to say really"), judge_model=JUDGE_MODEL)
    assert judgements[0].score is None
    assert "no declared label" in judgements[0].error


# --- the gate ----------------------------------------------------------------


def record(verdict, kappa, reason, judge=JUDGE_MODEL, prompt=None):
    """A calibration as the CLI produces one: bound to the judge it measured."""
    from pareto_eval.scorers.llm_judge import prompt_fingerprint

    return CalibrationRecord(
        result=CalibrationResult(
            verdict=verdict, judge_kappa=kappa, n_items=50,
            degraded=False, reason=reason, per_human_kappa={},
        ),
        judge_model=judge,
        labelset="demo",
        labelset_hash="abc",
        weights="quadratic",
        judge_prompt=prompt_fingerprint() if prompt is None else prompt,
    )


def passing_calibration():
    return record(Verdict.HUMAN_LIKE, 0.7, "ok")


def failing_calibration():
    return record(Verdict.BELOW_BASELINE, 0.1, "agrees far less than the humans do.")


def judged(tmp_path, verdict_text="pass"):
    suite = judge_suite(tmp_path / "s")
    run = run_suite(suite, answering("Canberra"), out_dir=tmp_path / "runs")
    judgements = judge_run(run.directory, suite, list(run.results),
                           answering(verdict_text), judge_model=JUDGE_MODEL)
    return apply_judgements(list(run.results), judgements)


def test_unscored_rows_refuse_aggregation_rather_than_counting_as_zero(tmp_path):
    """Nobody has looked at them yet. That is not a failed task."""
    suite = judge_suite(tmp_path / "s")
    run = run_suite(suite, answering("Canberra"), out_dir=tmp_path / "runs")
    with pytest.raises(ValueError, match="unscored task"):
        aggregate_all(list(run.results))


def test_judge_scores_without_calibration_produce_no_operating_point(tmp_path):
    """The gate is load-bearing: not a warning beside the number, no number."""
    with pytest.raises(ValueError, match="no calibration was supplied"):
        aggregate_all(judged(tmp_path))


def test_a_judge_below_baseline_produces_no_operating_point(tmp_path):
    with pytest.raises(ValueError, match="below_baseline"):
        aggregate_all(judged(tmp_path), calibration=failing_calibration())


def test_a_calibrated_judge_finally_yields_a_point(tmp_path):
    points = aggregate_all(judged(tmp_path), calibration=passing_calibration())
    assert points[0].values["quality"] == 1.0


def test_a_failing_verdict_scores_zero_once_calibrated(tmp_path):
    points = aggregate_all(judged(tmp_path, "fail"), calibration=passing_calibration())
    assert points[0].values["quality"] == 0.0


def test_the_judge_model_is_recorded_on_every_judged_row(tmp_path):
    """Grading variants with different instruments would measure the
    instruments as much as the variants."""
    merged = judged(tmp_path)
    assert merged[0].meta["judged_by"] == JUDGE_MODEL


def test_judging_a_run_whose_suite_has_moved_on_is_refused(tmp_path):
    suite = judge_suite(tmp_path / "s")
    run = run_suite(suite, answering("Canberra"), out_dir=tmp_path / "runs")

    changed = judge_suite(tmp_path / "s2")
    stale = [r for r in run.results]
    object.__setattr__(changed, "tasks", ())
    with pytest.raises(ValueError, match="no matching task in suite"):
        judge_run(run.directory, changed, stale, answering("pass"), judge_model=JUDGE_MODEL)


def test_the_manifest_records_where_the_suite_lives_so_judging_can_find_it(tmp_path):
    suite = judge_suite(tmp_path / "s")
    run = run_suite(suite, answering("Canberra"), out_dir=tmp_path / "runs")
    manifest = json.loads((run.directory / "manifest.json").read_text())
    assert load_suite(manifest["suite"]["path"]).fingerprint == suite.fingerprint


def test_a_calibration_of_a_different_judge_is_refused(tmp_path):
    """Calibrate one model, judge with another, and the gate would otherwise
    pass with a number that looks entirely ordinary."""
    merged = judged(tmp_path)
    other = record(Verdict.HUMAN_LIKE, 0.9, "ok", judge="claude-opus-5")

    with pytest.raises(ValueError, match="calibration measured 'claude-opus-5'"):
        aggregate_all(merged, calibration=other)


def test_a_calibration_with_no_provenance_is_refused(tmp_path):
    """A bare result cannot be shown to belong to these rows."""
    bare = CalibrationResult(
        verdict=Verdict.HUMAN_LIKE, judge_kappa=0.7, n_items=50,
        degraded=False, reason="ok", per_human_kappa={},
    )
    with pytest.raises(ValueError, match="carries no judge provenance"):
        aggregate_all(judged(tmp_path), calibration=bare)


def test_a_changed_judge_prompt_invalidates_the_calibration(tmp_path):
    """The rubric is the suite's and is hashed there; this template is the
    harness's, and editing it changes every judgement while changing nothing a
    run otherwise records."""
    stale = record(Verdict.HUMAN_LIKE, 0.7, "ok", prompt="deadbeef1234")

    with pytest.raises(ValueError, match="grading instrument's wording changed"):
        aggregate_all(judged(tmp_path), calibration=stale)


def test_the_judge_prompt_pin_is_recorded_on_every_judgement(tmp_path):
    from pareto_eval.scorers.llm_judge import prompt_fingerprint

    suite = judge_suite(tmp_path / "s")
    run = run_suite(suite, answering("Canberra"), out_dir=tmp_path / "runs")
    judgements = judge_run(run.directory, suite, list(run.results), answering("pass"),
                           judge_model=JUDGE_MODEL)
    assert judgements[0].judge_prompt == prompt_fingerprint()


def test_a_suite_that_declares_no_judge_requirement_gets_no_point(tmp_path):
    """Matching the judge model proves the same instrument was used; it says
    nothing about whether it was ever validated for this kind of task."""
    (tmp_path / "s" / "prompts").mkdir(parents=True)
    (tmp_path / "s" / "prompts" / "p.md").write_text("be terse", encoding="utf-8")
    (tmp_path / "s" / "tasks.yaml").write_text(
        yaml.safe_dump({
            "suite": "t", "version": 1, "defaults": {"max_tokens": 64},
            "variants": [{"id": "v", "model": "claude-sonnet-5", "prompt": "prompts/p.md"}],
            "tasks": [{"id": "capital", "input": "capital of Australia?",
                       "scorer": "llm_judge", "rubric": RUBRIC}],
        }),
        encoding="utf-8",
    )
    suite = load_suite(tmp_path / "s")
    run = run_suite(suite, answering("Canberra"), out_dir=tmp_path / "runs")
    js = judge_run(run.directory, suite, list(run.results), answering("pass"),
                   judge_model=JUDGE_MODEL)

    with pytest.raises(ValueError, match="declares no `judge:` requirement"):
        aggregate_all(apply_judgements(list(run.results), js),
                      calibration=passing_calibration())


def test_a_calibration_from_another_labelset_is_refused(tmp_path):
    """Agreement on one kind of task is not agreement on another."""
    elsewhere = record(Verdict.HUMAN_LIKE, 0.9, "ok")
    object.__setattr__(elsewhere, "labelset", "somebody-elses-domain")

    with pytest.raises(ValueError, match="measured on 'somebody-elses-domain'"):
        aggregate_all(judged(tmp_path), calibration=elsewhere)


def test_a_calibration_with_the_wrong_weighting_is_refused(tmp_path):
    """The weighting flips the verdict on identical data, so the two are not
    interchangeable."""
    linear = record(Verdict.HUMAN_LIKE, 0.9, "ok")
    object.__setattr__(linear, "weights", "linear")

    with pytest.raises(ValueError, match="requires the judge calibrated with weights"):
        aggregate_all(judged(tmp_path), calibration=linear)


def test_the_requirement_travels_on_the_row_not_just_the_manifest(tmp_path):
    """Re-aggregating from disk has to know what the suite would accept."""
    merged = judged(tmp_path)
    assert merged[0].meta["judge_requires"] == {"labelset": "demo", "weights": "quadratic"}


def test_the_verdict_is_stamped_onto_the_point_it_licensed(tmp_path):
    """Leaving it in calibration.json meant the report had nothing to show."""
    points = aggregate_all(judged(tmp_path), calibration=passing_calibration())
    assert points[0].meta["judge_verdict"] == "human_like"
    assert points[0].meta["judge_labelset"] == "demo"
    assert points[0].meta["judge_calibration_degraded"] is False


def test_a_super_consistent_verdict_still_yields_a_point_and_says_so(tmp_path):
    """It is neither a pass nor a failure; the harness reports and does not
    decide which reading is right."""
    flagged = record(Verdict.SUPER_CONSISTENT, 0.95,
                     "agrees more than the humans agree with each other.")
    points = aggregate_all(judged(tmp_path), calibration=flagged)
    assert points[0].values["quality"] == 1.0
    assert points[0].meta["judge_verdict"] == "super_consistent"
