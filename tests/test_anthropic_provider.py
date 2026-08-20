import subprocess
import sys

import pytest

from pareto_eval.providers.anthropic import (
    MAX_NONSTREAMING_TOKENS,
    AnthropicProvider,
    build_params,
)
from pareto_eval.providers.base import ProviderError, Request


def req(model="claude-sonnet-5", effort=None, thinking=False, max_tokens=64):
    return Request(
        model=model,
        system="be terse",
        user="2+2?",
        max_tokens=max_tokens,
        effort=effort,
        thinking=thinking,
    )


class Block:
    def __init__(self, type_, text=""):
        self.type = type_
        self.text = text


class Usage:
    def __init__(self, input_tokens=100, output_tokens=10, **extra):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        for key, value in extra.items():
            setattr(self, key, value)


class Response:
    def __init__(self, blocks=None, usage=None, model="claude-sonnet-5", stop_reason="end_turn"):
        self.content = blocks if blocks is not None else [Block("text", "4")]
        self.usage = usage or Usage()
        self.model = model
        self.stop_reason = stop_reason
        self._request_id = "req_abc"


class StubClient:
    """Stands in for anthropic.Anthropic so no SDK, key or network is needed."""

    def __init__(self, response=None, error=None):
        self._response = response or Response()
        self._error = error
        self.calls = []
        self.messages = self

    def create(self, **params):
        self.calls.append(params)
        if self._error is not None:
            raise self._error
        return self._response


class ApiError(Exception):
    def __init__(self, status_code=None, request_id=None, message="boom"):
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id


# --- request shaping ---------------------------------------------------------


def test_a_basic_request_carries_the_system_prompt_and_one_user_turn():
    params = build_params(req())
    assert params["model"] == "claude-sonnet-5"
    assert params["max_tokens"] == 64
    assert params["system"] == "be terse"
    assert params["messages"] == [{"role": "user", "content": "2+2?"}]


def test_effort_goes_inside_output_config_not_at_the_top_level():
    params = build_params(req(effort="low"))
    assert params["output_config"] == {"effort": "low"}
    assert "effort" not in params


def test_thinking_true_sends_adaptive():
    assert build_params(req(thinking=True))["thinking"] == {"type": "adaptive"}


def test_thinking_false_is_sent_explicitly_rather_than_omitted():
    """Omitting `thinking` runs adaptive anyway on current models, so a variant
    declaring thinking: false would have measured a thinking run while the
    suite recorded otherwise. Declared config and executed config must match."""
    assert build_params(req(thinking=False))["thinking"] == {"type": "disabled"}


def test_a_model_without_adaptive_thinking_sends_no_thinking_key():
    assert "thinking" not in build_params(req(model="claude-haiku-4-5"))


# --- refusing before the call ------------------------------------------------


def test_effort_on_a_model_that_takes_none_is_refused():
    with pytest.raises(ProviderError, match="does not accept an effort level"):
        build_params(req(model="claude-haiku-4-5", effort="high"))


def test_an_effort_level_the_model_lacks_is_refused():
    with pytest.raises(ProviderError, match=r"does not accept effort 'xhigh'"):
        build_params(req(model="claude-sonnet-4-6", effort="xhigh"))


def test_adaptive_thinking_on_an_older_model_is_refused_not_translated():
    """budget_tokens is deprecated; quietly translating would send something
    the variant did not ask for."""
    with pytest.raises(ProviderError, match="predates adaptive thinking"):
        build_params(req(model="claude-haiku-4-5", thinking=True))


def test_disabling_thinking_above_high_effort_is_refused():
    with pytest.raises(ProviderError, match="cannot be disabled at effort 'max'"):
        build_params(req(effort="max", thinking=False))


def test_disabling_thinking_where_it_cannot_be_disabled_is_refused():
    with pytest.raises(ProviderError, match="cannot be disabled on 'claude-fable-5'"):
        build_params(req(model="claude-fable-5", thinking=False))


def test_an_unknown_model_cannot_have_its_effort_validated():
    with pytest.raises(ProviderError, match="not in this provider's capability table"):
        build_params(req(model="gpt-9", effort="low"))


def test_max_tokens_beyond_the_non_streaming_limit_is_refused():
    with pytest.raises(ProviderError, match="does not stream yet"):
        build_params(req(max_tokens=MAX_NONSTREAMING_TOKENS + 1))


def test_neither_fallbacks_nor_betas_are_ever_sent():
    """A server-side fallback would answer as a different model and the run
    would attribute its numbers to the one the variant named."""
    params = build_params(req(effort="high", thinking=True))
    assert "fallbacks" not in params and "betas" not in params


# --- reading the response ----------------------------------------------------


def test_thinking_blocks_are_excluded_from_the_scored_output():
    client = StubClient(
        Response(blocks=[Block("thinking", "let me see..."), Block("text", "4")])
    )
    assert AnthropicProvider(client=client).complete(req()).text == "4"


def test_token_counts_come_from_usage():
    client = StubClient(Response(usage=Usage(input_tokens=321, output_tokens=45)))
    completion = AnthropicProvider(client=client).complete(req())
    assert (completion.tokens_in, completion.tokens_out) == (321, 45)


def test_cache_counters_are_recorded_when_present():
    usage = Usage(cache_read_input_tokens=500, cache_creation_input_tokens=120)
    completion = AnthropicProvider(client=StubClient(Response(usage=usage))).complete(req())
    assert (completion.cache_read_tokens, completion.cache_write_tokens) == (500, 120)


def test_absent_cache_counters_are_zero_not_missing():
    completion = AnthropicProvider(client=StubClient()).complete(req())
    assert (completion.cache_read_tokens, completion.cache_write_tokens) == (0, 0)


def test_a_substituted_model_is_flagged_rather_than_averaged_in():
    client = StubClient(Response(model="claude-opus-4-8"))
    completion = AnthropicProvider(client=client).complete(req())
    assert completion.meta["served_by_model"] == "claude-opus-4-8"
    assert completion.meta["model_substituted"] is True


def test_the_model_the_variant_named_is_what_the_result_reports():
    completion = AnthropicProvider(client=StubClient()).complete(req())
    assert completion.model == "claude-sonnet-5"
    assert "model_substituted" not in completion.meta


def test_latency_is_measured_around_the_call():
    completion = AnthropicProvider(client=StubClient()).complete(req())
    assert completion.latency_ms >= 0.0


def test_the_stop_reason_is_carried_through():
    client = StubClient(Response(stop_reason="max_tokens"))
    assert AnthropicProvider(client=client).complete(req()).stop_reason == "max_tokens"


# --- failures ----------------------------------------------------------------


@pytest.mark.parametrize(
    "status,expected",
    [
        (401, "authentication failed"),
        (404, "exact and undated"),
        (429, "Retries are deliberately disabled"),
        (503, "server error 503"),
        (None, "call to 'claude-sonnet-5' failed"),
    ],
)
def test_api_failures_become_specific_provider_errors(status, expected):
    client = StubClient(error=ApiError(status_code=status))
    with pytest.raises(ProviderError, match=expected):
        AnthropicProvider(client=client).complete(req())


def test_a_failure_reports_the_request_id_when_the_sdk_gives_one():
    client = StubClient(error=ApiError(status_code=500, request_id="req_xyz"))
    with pytest.raises(ProviderError, match="request_id=req_xyz"):
        AnthropicProvider(client=client).complete(req())


# --- packaging ---------------------------------------------------------------


def test_importing_the_harness_does_not_import_the_sdk():
    """The SDK is an optional extra and CI syncs without it. An eager import
    anywhere in the package would break every test on a machine that never
    intends to make a call."""
    code = "import sys, pareto_eval, pareto_eval.cli; assert 'anthropic' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


# --- tools -------------------------------------------------------------------


def test_declared_tools_are_sent_in_the_anthropic_shape():
    from pareto_eval.types import ToolSpec

    schema = {"type": "object", "properties": {"location": {"type": "string"}}}
    params = build_params(
        Request(
            model="claude-sonnet-5", system="s", user="u", max_tokens=64,
            tools=(ToolSpec("get_forecast", "d", schema),),
        )
    )
    assert params["tools"] == [
        {"name": "get_forecast", "description": "d", "input_schema": schema}
    ]


def test_no_tools_means_no_tools_key():
    assert "tools" not in build_params(req())


def test_tool_use_blocks_become_tool_calls():
    class ToolBlock:
        type = "tool_use"
        name = "get_forecast"
        input = {"location": "Sydney"}

    client = StubClient(Response(blocks=[Block("text", ""), ToolBlock()]))
    calls = AnthropicProvider(client=client).complete(req()).tool_calls
    assert [(c.name, dict(c.arguments)) for c in calls] == [
        ("get_forecast", {"location": "Sydney"})
    ]
