import pytest
import yaml

from pareto_eval.params import (
    describe,
    is_nondeterministic,
    known_params,
    validate_params,
)
from pareto_eval.providers.anthropic import build_params as anthropic_params
from pareto_eval.providers.base import ProviderError, Request
from pareto_eval.providers.openai import build_params as openai_params
from pareto_eval.suite import load_suite


def req(model, params=None, passthrough=None, **kw):
    return Request(
        model=model, system="s", user="u", max_tokens=64,
        params=params or {}, passthrough=passthrough or {}, **kw,
    )


# --- the vocabulary ----------------------------------------------------------


def test_a_known_param_passes():
    assert validate_params({"temperature": 0.7}, "v") == {"temperature": 0.7}


def test_an_unknown_param_is_refused_and_the_escape_hatch_is_named():
    with pytest.raises(ValueError, match="unknown param.*'presence_penalty'"):
        validate_params({"presence_penalty": 1}, "v")
    with pytest.raises(ValueError, match="passthrough"):
        validate_params({"presence_penalty": 1}, "v")


def test_a_param_out_of_bounds_is_refused():
    with pytest.raises(ValueError, match="must be <= 2.0"):
        validate_params({"temperature": 5}, "v")
    with pytest.raises(ValueError, match="must be >= 0.0"):
        validate_params({"temperature": -1}, "v")


def test_a_param_of_the_wrong_type_is_refused():
    with pytest.raises(ValueError, match="must be int"):
        validate_params({"top_k": 1.5}, "v")


def test_a_boolean_is_not_a_number():
    with pytest.raises(ValueError, match="temperature"):
        validate_params({"temperature": True}, "v")


def test_stop_sequences_must_be_non_empty_strings():
    with pytest.raises(ValueError, match="non-empty strings"):
        validate_params({"stop_sequences": ["ok", ""]}, "v")


def test_the_known_list_is_reported_for_a_typo():
    with pytest.raises(ValueError, match="temperature"):
        validate_params({"temperatur": 0.5}, "v")
    assert "temperature" in known_params()


# --- determinism -------------------------------------------------------------


@pytest.mark.parametrize(
    "params,expected",
    [
        ({}, False),
        ({"temperature": 0}, False),
        ({"temperature": 0.0}, False),
        ({"temperature": 0.7}, True),
        ({"top_p": 1.0}, False),
        ({"top_p": 0.9}, True),
        ({"top_k": 40}, True),
        ({"stop_sequences": ["x"]}, False),
    ],
)
def test_which_settings_make_a_run_irreproducible(params, expected):
    assert is_nondeterministic(params) is expected


def test_params_render_stably_for_manifests():
    assert describe({"top_p": 0.9, "temperature": 0.7}) == "temperature=0.7, top_p=0.9"
    assert describe({}) == "vendor defaults"


# --- provider gating ---------------------------------------------------------


def test_sampling_is_refused_on_models_that_removed_it():
    """Sonnet 5 and the rest of the current generation return a 400."""
    with pytest.raises(ProviderError, match="does not accept param"):
        anthropic_params(req("claude-sonnet-5", {"temperature": 0.7}))


def test_sampling_is_allowed_on_models_that_still_take_it():
    built = anthropic_params(req("claude-haiku-4-5", {"temperature": 0.7, "top_k": 40}))
    assert built["temperature"] == 0.7 and built["top_k"] == 40


def test_anthropic_caps_temperature_lower_than_the_shared_bound():
    with pytest.raises(ProviderError, match="maximum of 1.0"):
        anthropic_params(req("claude-haiku-4-5", {"temperature": 1.8}))


def test_openai_reasoning_models_refuse_sampling():
    with pytest.raises(ProviderError, match="Reasoning models do not take"):
        openai_params(req("gpt-5.6-luna", {"temperature": 0.7}, thinking=False))


def test_openai_non_reasoning_models_accept_sampling():
    built = openai_params(req("gpt-4o-mini", {"temperature": 0.7, "top_p": 0.9}))
    assert built["temperature"] == 0.7 and built["top_p"] == 0.9


def test_stop_sequences_are_refused_on_the_responses_api():
    with pytest.raises(ProviderError, match="no stop_sequences"):
        openai_params(req("gpt-4o-mini", {"stop_sequences": ["END"]}))


def test_passthrough_reaches_the_request_unchecked():
    """Explicitly not validated by us -- that is the whole point of the hatch."""
    built = anthropic_params(req("claude-sonnet-5", passthrough={"service_tier": "auto"}))
    assert built["service_tier"] == "auto"


def test_no_params_sends_no_sampling_keys():
    built = anthropic_params(req("claude-sonnet-5"))
    assert not {"temperature", "top_p", "top_k"} & set(built)


# --- the suite ---------------------------------------------------------------


def write_suite(tmp_path, variant_extra):
    (tmp_path / "prompts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "prompts" / "p.md").write_text("x", encoding="utf-8")
    (tmp_path / "tasks.yaml").write_text(
        yaml.safe_dump({
            "suite": "t", "version": 1, "defaults": {"max_tokens": 64},
            "variants": [{"id": "v", "model": "claude-haiku-4-5",
                          "prompt": "prompts/p.md", **variant_extra}],
            "tasks": [{"id": "t1", "input": "hi", "scorer": "exact_match", "expected": "x"}],
        }),
        encoding="utf-8",
    )
    return tmp_path


def test_a_variant_carries_validated_params(tmp_path):
    suite = load_suite(write_suite(tmp_path, {"params": {"temperature": 0.7}}))
    assert suite.variants[0].params == {"temperature": 0.7}
    assert suite.variants[0].nondeterministic


def test_a_stray_top_level_key_is_no_longer_swallowed(tmp_path):
    """Regression: unknown keys were swept into `params` and silently dropped,
    so a suite could declare a configuration that was never executed."""
    with pytest.raises(ValueError, match="unknown key.*'temperature'"):
        load_suite(write_suite(tmp_path, {"temperature": 0.7}))


def test_a_bad_param_fails_when_the_suite_loads_not_mid_run(tmp_path):
    with pytest.raises(ValueError, match="must be <= 2.0"):
        load_suite(write_suite(tmp_path, {"params": {"temperature": 9}}))


def test_passthrough_must_be_opted_into_explicitly(tmp_path):
    suite = load_suite(write_suite(tmp_path, {"passthrough": {"service_tier": "auto"}}))
    assert suite.variants[0].passthrough == {"service_tier": "auto"}
    assert not suite.variants[0].nondeterministic


def test_a_variant_with_no_params_reports_vendor_defaults(tmp_path):
    suite = load_suite(write_suite(tmp_path, {}))
    assert suite.variants[0].describe_params() == "vendor defaults"
    assert not suite.variants[0].nondeterministic
