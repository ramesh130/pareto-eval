from pathlib import Path

import pytest
import yaml

from pareto_eval.suite import load_suite

REPO = Path(__file__).resolve().parent.parent

MINIMAL = {
    "suite": "t",
    "version": 1,
    "defaults": {"max_tokens": 256},
    "variants": [{"id": "v1", "model": "claude-sonnet-5", "prompt": "prompts/p.md"}],
    "tasks": [{"id": "t1", "input": "hi", "scorer": "exact_match", "expected": "x"}],
}


def write_suite(tmp_path, overrides=None, prompt="be terse"):
    data = {**MINIMAL, **(overrides or {})}
    (tmp_path / "prompts").mkdir(exist_ok=True)
    if prompt is not None:
        (tmp_path / "prompts" / "p.md").write_text(prompt, encoding="utf-8")
    (tmp_path / "tasks.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    return tmp_path


# --- versioning and identity -------------------------------------------------


def test_a_suite_carries_its_version(tmp_path):
    assert load_suite(write_suite(tmp_path)).version == 1


def test_editing_a_task_changes_the_hash_even_when_the_version_does_not(tmp_path):
    """The version is what people quote; the hash is what catches them not
    bumping it."""
    before = load_suite(write_suite(tmp_path)).content_hash
    edited = {**MINIMAL, "tasks": [{**MINIMAL["tasks"][0], "expected": "y"}]}
    after = load_suite(write_suite(tmp_path, edited)).content_hash
    assert before != after


def test_editing_a_prompt_changes_the_hash(tmp_path):
    """A prompt edit changes the result exactly as a task edit does, and it is
    the one change tasks.yaml alone cannot see."""
    before = load_suite(write_suite(tmp_path, prompt="be terse")).content_hash
    after = load_suite(write_suite(tmp_path, prompt="be verbose")).content_hash
    assert before != after


def test_reloading_an_unchanged_suite_gives_the_same_hash(tmp_path):
    assert load_suite(write_suite(tmp_path)).content_hash == load_suite(tmp_path).content_hash


def test_fingerprint_reads_as_name_version_and_hash(tmp_path):
    fingerprint = load_suite(write_suite(tmp_path)).fingerprint
    assert fingerprint.startswith("t@1:")
    assert len(fingerprint.split(":")[1]) == 8


# --- failing before anything is spent ----------------------------------------


def test_an_unknown_scorer_is_rejected_at_load(tmp_path):
    tasks = [{"id": "t1", "input": "hi", "scorer": "vibes", "expected": "x"}]
    with pytest.raises(ValueError, match="unknown scorer 'vibes'"):
        load_suite(write_suite(tmp_path, {"tasks": tasks}))


def test_a_task_missing_its_scorers_required_field_is_rejected(tmp_path):
    tasks = [{"id": "t1", "input": "hi", "scorer": "exact_match"}]
    with pytest.raises(ValueError, match=r"missing \['expected'\]"):
        load_suite(write_suite(tmp_path, {"tasks": tasks}))


def test_a_missing_prompt_file_is_rejected_at_load(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        load_suite(write_suite(tmp_path, prompt=None))


def test_an_empty_prompt_file_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="is empty"):
        load_suite(write_suite(tmp_path, prompt="   \n"))


def test_duplicate_task_ids_are_rejected(tmp_path):
    task = MINIMAL["tasks"][0]
    with pytest.raises(ValueError, match=r"duplicate task id\(s\): \['t1'\]"):
        load_suite(write_suite(tmp_path, {"tasks": [task, dict(task)]}))


def test_duplicate_variant_ids_are_rejected(tmp_path):
    variant = MINIMAL["variants"][0]
    with pytest.raises(ValueError, match=r"duplicate variant id\(s\): \['v1'\]"):
        load_suite(write_suite(tmp_path, {"variants": [variant, dict(variant)]}))


def test_a_malformed_suite_fails_loudly_rather_than_skipping_tasks(tmp_path):
    (tmp_path / "tasks.yaml").write_text("suite: t\nversion: 1\ntasks: [", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid YAML"):
        load_suite(tmp_path)


def test_a_missing_version_is_rejected(tmp_path):
    data = {k: v for k, v in MINIMAL.items() if k != "version"}
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "p.md").write_text("x", encoding="utf-8")
    (tmp_path / "tasks.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Suites are versioned data"):
        load_suite(tmp_path)


def test_an_empty_task_list_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="'tasks' must be a non-empty list"):
        load_suite(write_suite(tmp_path, {"tasks": []}))


def test_a_directory_without_tasks_yaml_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="no tasks.yaml"):
        load_suite(tmp_path)


# --- variant knobs -----------------------------------------------------------


def test_max_tokens_must_be_stated_somewhere(tmp_path):
    with pytest.raises(ValueError, match="has no max_tokens"):
        load_suite(write_suite(tmp_path, {"defaults": {}}))


def test_a_variant_overrides_the_suite_default(tmp_path):
    variants = [{**MINIMAL["variants"][0], "max_tokens": 99, "effort": "low"}]
    suite = load_suite(write_suite(tmp_path, {"variants": variants}))
    assert suite.variants[0].max_tokens == 99
    assert suite.variants[0].effort == "low"


def test_variants_inherit_suite_defaults(tmp_path):
    suite = load_suite(write_suite(tmp_path, {"defaults": {"max_tokens": 256, "effort": "high"}}))
    assert suite.variants[0].max_tokens == 256
    assert suite.variants[0].effort == "high"


def test_an_invalid_effort_level_is_rejected_at_load_not_as_an_api_error(tmp_path):
    variants = [{**MINIMAL["variants"][0], "effort": "maximum"}]
    with pytest.raises(ValueError, match="effort 'maximum' is not one of"):
        load_suite(write_suite(tmp_path, {"variants": variants}))


def test_an_unknown_default_key_is_rejected(tmp_path):
    with pytest.raises(ValueError, match=r"unknown key\(s\) in 'defaults'"):
        load_suite(write_suite(tmp_path, {"defaults": {"max_tokens": 8, "temprature": 1}}))


# --- the suites in the repository --------------------------------------------


def test_the_smoke_suite_loads_and_can_run_today(tmp_path):
    suite = load_suite(REPO / "suites" / "smoke")
    assert suite.unimplemented_scorers() == []
    assert len(suite.variants) == 2
    assert {v.effort for v in suite.variants} == {"low", "high"}


def test_the_example_suite_uses_every_scorer_and_all_of_them_are_built(tmp_path):
    """It is the format reference, so it covers all three scorers. llm_judge is
    built but deferred -- it runs in a second pass, not inline."""
    suite = load_suite(REPO / "suites" / "example")
    assert suite.unimplemented_scorers() == []
    assert {t.scorer for t in suite.tasks} == {"exact_match", "tool_call", "llm_judge"}


# --- the judge requirement ---------------------------------------------------


def test_a_suite_can_declare_which_calibration_it_accepts(tmp_path):
    judge = {"judge": {"labelset": "our-rubrics-v1", "weights": "quadratic"}}
    suite = load_suite(write_suite(tmp_path, judge))
    assert suite.judge.labelset == "our-rubrics-v1"
    assert suite.judge.weights == "quadratic"


def test_omitting_the_weighting_accepts_any(tmp_path):
    suite = load_suite(write_suite(tmp_path, {"judge": {"labelset": "x"}}))
    assert suite.judge.weights is None
    assert "any weighting" in suite.judge.describe()


def test_weights_none_is_a_choice_not_an_absence(tmp_path):
    """Unweighted is correct for nominal pass/fail, so it has to be sayable."""
    suite = load_suite(write_suite(tmp_path, {"judge": {"labelset": "x", "weights": "none"}}))
    assert suite.judge.weights is None


def test_an_invalid_weighting_is_rejected_at_load(tmp_path):
    with pytest.raises(ValueError, match="judge weights 'cubic'"):
        load_suite(write_suite(tmp_path, {"judge": {"labelset": "x", "weights": "cubic"}}))


def test_a_judge_block_without_a_labelset_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="'labelset'"):
        load_suite(write_suite(tmp_path, {"judge": {"weights": "linear"}}))


def test_an_unknown_judge_key_is_rejected(tmp_path):
    with pytest.raises(ValueError, match=r"unknown key\(s\) in 'judge'"):
        load_suite(write_suite(tmp_path, {"judge": {"labelset": "x", "model": "claude-opus-5"}}))


def test_a_suite_without_a_judge_block_still_loads(tmp_path):
    """Only turning judge scores into an operating point needs the
    declaration; running and judging to inspect the labels does not."""
    assert load_suite(write_suite(tmp_path)).judge is None


def test_the_example_suite_declares_its_judge_requirement():
    assert load_suite(REPO / "suites" / "example").judge.labelset == "our-rubrics-v1"
