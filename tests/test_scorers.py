import pytest
import yaml

from pareto_eval.scorers import score_with, spec_for
from pareto_eval.scorers.exact_match import score as _score
from pareto_eval.suite import load_suite
from pareto_eval.types import Output


def score(text, expectation):
    return _score(Output(text=text), expectation)


def test_an_exact_answer_scores_one():
    assert score("Canberra", {"expected": "Canberra"}) == 1.0


def test_a_wrong_answer_scores_zero():
    assert score("Sydney", {"expected": "Canberra"}) == 0.0


def test_surrounding_whitespace_is_stripped_by_default():
    """Trailing newlines are an artefact of the transport, not the answer."""
    assert score("  Canberra\n", {"expected": "Canberra"}) == 1.0


def test_case_matters_unless_the_suite_says_otherwise():
    """The quiet lowercase is how an eval silently rewards the wrong answer."""
    assert score("canberra", {"expected": "Canberra"}) == 0.0
    assert score("canberra", {"expected": "Canberra", "normalize": ["strip", "lower"]}) == 1.0


def test_declared_normalisation_steps_apply_in_order():
    expectation = {
        "expected": "a b",
        "normalize": ["strip", "collapse_whitespace", "strip_trailing_period"],
    }
    assert score("  a    b.  ", expectation) == 1.0


def test_scoring_is_binary():
    assert score("Canberra is the capital", {"expected": "Canberra"}) == 0.0


def test_an_unknown_normalisation_step_is_rejected():
    with pytest.raises(ValueError, match="unknown normalize step"):
        spec_for("exact_match").validate({"expected": "x", "normalize": ["shout"]})


def test_an_unquoted_numeric_expectation_is_rejected():
    """1320.00 parsed as a float never equals the string a model returns."""
    with pytest.raises(ValueError, match="Quote numeric answers"):
        spec_for("exact_match").validate({"expected": 1320.00})


def test_a_deferred_scorer_refuses_to_run_inline(tmp_path):
    """It needs a model, so the runner leaves its rows unscored instead."""
    with pytest.raises(ValueError, match="cannot score inline"):
        score_with("llm_judge", Output(text="anything"), {"rubric": "..."})


def test_a_declared_but_unbuilt_scorer_refuses_rather_than_returning_zero(monkeypatch):
    """No scorer is unbuilt today, so the mechanism is tested directly: a name
    in the registry with no implementation must refuse, never score 0."""
    from pareto_eval.scorers import SCORERS, ScorerSpec

    monkeypatch.setitem(
        SCORERS,
        "future_scorer",
        ScorerSpec("future_scorer", (), implemented=False, summary="M9"),
    )
    with pytest.raises(ValueError, match="declared but not implemented yet"):
        score_with("future_scorer", Output(text="anything"), {})


def test_a_bad_normalisation_step_fails_when_the_suite_loads(tmp_path):
    """Scorer options are validated before the run, not during it."""
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "p.md").write_text("x", encoding="utf-8")
    (tmp_path / "tasks.yaml").write_text(
        yaml.safe_dump(
            {
                "suite": "t",
                "version": 1,
                "defaults": {"max_tokens": 8},
                "variants": [{"id": "v", "model": "m", "prompt": "prompts/p.md"}],
                "tasks": [
                    {
                        "id": "t1",
                        "input": "hi",
                        "scorer": "exact_match",
                        "expected": "x",
                        "normalize": ["shout"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown normalize step"):
        load_suite(tmp_path)
