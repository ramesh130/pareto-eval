import pytest
import yaml

from pareto_eval.scorers import spec_for
from pareto_eval.scorers.tool_call import score
from pareto_eval.suite import load_suite
from pareto_eval.types import Output, ToolCall

FORECAST = {"expected_tool": "get_forecast", "expected_args": {"location": "Sydney"}}


def called(*calls):
    return Output(text="", tool_calls=tuple(ToolCall(n, a) for n, a in calls))


# --- the core judgement ------------------------------------------------------


def test_the_right_tool_with_the_right_arguments_scores_one():
    assert score(called(("get_forecast", {"location": "Sydney"})), FORECAST) == 1.0


def test_the_wrong_tool_scores_zero():
    assert score(called(("get_stock_price", {"location": "Sydney"})), FORECAST) == 0.0


def test_the_right_tool_with_wrong_arguments_scores_zero():
    assert score(called(("get_forecast", {"location": "Melbourne"})), FORECAST) == 0.0


def test_a_missing_expected_argument_scores_zero():
    assert score(called(("get_forecast", {"when": "tomorrow"})), FORECAST) == 0.0


def test_calling_nothing_scores_zero():
    assert score(Output(text="It will be sunny."), FORECAST) == 0.0


def test_scoring_is_binary_with_no_partial_credit_for_the_right_tool():
    """Wrong tool and right-tool-wrong-args are different failures, and folding
    them into one number is the mistake this project exists to avoid. Both
    score 0; the run row keeps the distinction."""
    wrong_tool = score(called(("other", {"location": "Sydney"})), FORECAST)
    wrong_args = score(called(("get_forecast", {"location": "Perth"})), FORECAST)
    assert wrong_tool == wrong_args == 0.0


# --- argument matching -------------------------------------------------------


def test_unmentioned_arguments_are_ignored_by_default():
    out = called(("get_forecast", {"location": "Sydney", "when": "tomorrow", "units": "C"}))
    assert score(out, FORECAST) == 1.0


def test_exact_args_rejects_anything_extra():
    out = called(("get_forecast", {"location": "Sydney", "units": "C"}))
    assert score(out, {**FORECAST, "exact_args": True}) == 0.0
    assert score(called(("get_forecast", {"location": "Sydney"})),
                 {**FORECAST, "exact_args": True}) == 1.0


def test_string_arguments_use_the_declared_normalisation():
    out = called(("get_forecast", {"location": "  sydney "}))
    assert score(out, FORECAST) == 0.0
    assert score(out, {**FORECAST, "normalize": ["strip", "lower"]}) == 1.0


def test_a_number_is_not_the_string_of_that_number():
    """A model returning 3 where the schema wants "3" has produced a different
    thing, and hiding that would mask a real schema failure."""
    expectation = {"expected_tool": "t", "expected_args": {"days": "3"}}
    assert score(called(("t", {"days": 3})), expectation) == 0.0
    assert score(called(("t", {"days": "3"})), expectation) == 1.0


def test_true_is_not_one():
    """Python says True == 1; a tool schema does not."""
    expectation = {"expected_tool": "t", "expected_args": {"metric": 1}}
    assert score(called(("t", {"metric": True})), expectation) == 0.0
    assert score(called(("t", {"metric": 1})), expectation) == 1.0


def test_a_tool_with_no_expected_args_only_checks_the_name():
    assert score(called(("get_forecast", {"anything": "goes"})),
                 {"expected_tool": "get_forecast"}) == 1.0


def test_any_matching_call_counts_among_several():
    out = called(("search", {"q": "x"}), ("get_forecast", {"location": "Sydney"}))
    assert score(out, FORECAST) == 1.0


# --- validation at load time -------------------------------------------------


def test_a_missing_expected_tool_is_rejected():
    with pytest.raises(ValueError, match="'expected_tool' must be a non-empty string"):
        spec_for("tool_call").validate({"expected_args": {}})


def test_non_mapping_expected_args_are_rejected():
    with pytest.raises(ValueError, match="'expected_args' must be a mapping"):
        spec_for("tool_call").validate({"expected_tool": "t", "expected_args": ["a"]})


def test_an_unknown_normalisation_step_is_rejected():
    with pytest.raises(ValueError, match="unknown normalize step"):
        spec_for("tool_call").validate({"expected_tool": "t", "normalize": ["shout"]})


# --- the suite must declare the tool -----------------------------------------


def suite_with(tmp_path, tools, expected_tool="get_forecast"):
    (tmp_path / "prompts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "prompts" / "p.md").write_text("x", encoding="utf-8")
    data = {
        "suite": "t",
        "version": 1,
        "defaults": {"max_tokens": 64},
        "variants": [{"id": "v", "model": "claude-sonnet-5", "prompt": "prompts/p.md"}],
        "tasks": [
            {"id": "t1", "input": "weather?", "scorer": "tool_call",
             "expected_tool": expected_tool},
        ],
    }
    if tools is not None:
        data["tools"] = tools
    (tmp_path / "tasks.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    return tmp_path


TOOL = [{"name": "get_forecast", "description": "d",
         "input_schema": {"type": "object", "properties": {}}}]


def test_a_task_expecting_an_undeclared_tool_is_rejected_at_load(tmp_path):
    """The model is never told the tool exists, so the task could only score 0."""
    with pytest.raises(ValueError, match="does not declare"):
        load_suite(suite_with(tmp_path, tools=None))


def test_declaring_the_tool_makes_the_suite_load(tmp_path):
    suite = load_suite(suite_with(tmp_path, tools=TOOL))
    assert [t.name for t in suite.tools] == ["get_forecast"]
    assert suite.unimplemented_scorers() == []


def test_a_tool_without_a_schema_is_rejected(tmp_path):
    bad = [{"name": "get_forecast", "description": "d", "input_schema": {}}]
    with pytest.raises(ValueError, match="needs a non-empty 'input_schema'"):
        load_suite(suite_with(tmp_path, tools=bad))


def test_duplicate_tool_names_are_rejected(tmp_path):
    with pytest.raises(ValueError, match=r"duplicate tool id\(s\)"):
        load_suite(suite_with(tmp_path, tools=TOOL + TOOL))


def test_the_example_suite_declares_the_tool_its_task_expects():
    from pathlib import Path

    suite = load_suite(Path(__file__).resolve().parent.parent / "suites" / "example")
    assert [t.name for t in suite.tools] == ["get_forecast"]
