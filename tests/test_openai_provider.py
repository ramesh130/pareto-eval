import subprocess
import sys

import pytest

from pareto_eval.providers.base import ProviderError, Request
from pareto_eval.providers.openai import OpenAIProvider, build_params

REASONING_MODEL = "gpt-5.6-luna"
PLAIN_MODEL = "gpt-4o-mini"


def req(model=REASONING_MODEL, effort=None, thinking=False, max_tokens=64):
    return Request(
        model=model,
        system="be terse",
        user="2+2?",
        max_tokens=max_tokens,
        effort=effort,
        thinking=thinking,
    )


class Details:
    def __init__(self, **kw):
        for key, value in kw.items():
            setattr(self, key, value)


class Usage:
    def __init__(self, input_tokens=100, output_tokens=10, input_details=None,
                 output_details=None):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.input_tokens_details = input_details
        self.output_tokens_details = output_details


class Response:
    def __init__(self, text="4", usage=None, model=REASONING_MODEL, status="completed",
                 incomplete=None):
        self.output_text = text
        self.usage = usage or Usage()
        self.model = model
        self.status = status
        self.incomplete_details = incomplete
        self.id = "resp_abc"


class StubClient:
    def __init__(self, response=None, error=None):
        self._response = response or Response()
        self._error = error
        self.calls = []
        self.responses = self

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


def test_the_system_prompt_becomes_instructions_and_the_task_becomes_input():
    params = build_params(req())
    assert params["model"] == REASONING_MODEL
    assert params["instructions"] == "be terse"
    assert params["input"] == "2+2?"
    assert params["max_output_tokens"] == 64


def test_responses_are_never_retained_server_side():
    """The Responses API stores by default. An eval's prompts and outputs
    should not land in vendor-side storage as a side effect of measuring."""
    assert build_params(req())["store"] is False


def test_thinking_with_an_effort_becomes_a_reasoning_effort():
    assert build_params(req(thinking=True, effort="low"))["reasoning"] == {"effort": "low"}


def test_thinking_off_is_stated_as_effort_none_rather_than_omitted():
    assert build_params(req(thinking=False))["reasoning"] == {"effort": "none"}


def test_a_non_reasoning_model_sends_no_reasoning_key():
    assert "reasoning" not in build_params(req(model=PLAIN_MODEL))


# --- refusing before the call ------------------------------------------------


def test_thinking_without_an_effort_is_refused_rather_than_defaulted():
    """OpenAI expresses thinking only as an effort level, and picking one
    would move cost and latency invisibly."""
    with pytest.raises(ProviderError, match="needs an explicit effort"):
        build_params(req(thinking=True))


def test_thinking_on_a_non_reasoning_model_is_refused():
    with pytest.raises(ProviderError, match="takes no reasoning parameter"):
        build_params(req(model=PLAIN_MODEL, thinking=True))


def test_effort_on_a_non_reasoning_model_is_refused():
    with pytest.raises(ProviderError, match="takes no reasoning parameter"):
        build_params(req(model=PLAIN_MODEL, effort="low"))


def test_an_effort_the_api_does_not_define_is_refused():
    with pytest.raises(ProviderError, match="is not one of"):
        build_params(req(thinking=True, effort="turbo"))


# --- reading the response ----------------------------------------------------


def test_the_text_comes_from_output_text():
    assert OpenAIProvider(client=StubClient(Response(text="4"))).complete(req()).text == "4"


def test_token_counts_and_cache_counters_are_read_from_usage():
    usage = Usage(
        input_tokens=321,
        output_tokens=45,
        input_details=Details(cached_tokens=200, cache_write_tokens=7),
        output_details=Details(reasoning_tokens=30),
    )
    completion = OpenAIProvider(client=StubClient(Response(usage=usage))).complete(req())
    assert (completion.tokens_in, completion.tokens_out) == (321, 45)
    assert (completion.cache_read_tokens, completion.cache_write_tokens) == (200, 7)
    assert completion.meta["reasoning_tokens"] == 30


def test_missing_usage_details_are_zero_not_missing():
    completion = OpenAIProvider(client=StubClient()).complete(req())
    assert (completion.cache_read_tokens, completion.cache_write_tokens) == (0, 0)
    assert completion.meta["reasoning_tokens"] == 0


def test_a_truncated_answer_records_why_it_stopped():
    """It scores like a wrong answer, so the reason has to be on the row."""
    response = Response(status="incomplete", incomplete=Details(reason="max_output_tokens"))
    completion = OpenAIProvider(client=StubClient(response)).complete(req())
    assert completion.stop_reason == "incomplete:max_output_tokens"


def test_a_substituted_model_is_flagged():
    completion = OpenAIProvider(client=StubClient(Response(model="gpt-5-nano"))).complete(req())
    assert completion.meta["model_substituted"] is True
    assert completion.model == REASONING_MODEL


# --- failures ----------------------------------------------------------------


@pytest.mark.parametrize(
    "status,expected",
    [
        (401, "check OPENAI_API_KEY"),
        (404, "not found or is not available"),
        (429, "Retries are deliberately disabled"),
        (503, "server error 503"),
        (None, "call to 'gpt-5.6-luna' failed"),
    ],
)
def test_api_failures_become_specific_provider_errors(status, expected):
    client = StubClient(error=ApiError(status_code=status))
    with pytest.raises(ProviderError, match=expected):
        OpenAIProvider(client=client).complete(req())


# --- packaging ---------------------------------------------------------------


def test_importing_the_harness_does_not_import_the_openai_sdk():
    code = "import sys, pareto_eval, pareto_eval.cli; assert 'openai' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


# --- tools -------------------------------------------------------------------


def test_declared_tools_are_sent_in_the_responses_shape():
    from pareto_eval.types import ToolSpec

    schema = {"type": "object", "properties": {"location": {"type": "string"}}}
    params = build_params(
        Request(
            model=REASONING_MODEL, system="s", user="u", max_tokens=64,
            tools=(ToolSpec("get_forecast", "d", schema),),
        )
    )
    assert params["tools"] == [
        {"type": "function", "name": "get_forecast", "description": "d", "parameters": schema}
    ]


class FunctionCall:
    type = "function_call"

    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


def test_function_call_arguments_are_parsed_from_json():
    """Unlike Anthropic, which hands back a dict."""
    response = Response()
    response.output = [FunctionCall("get_forecast", '{"location": "Sydney"}')]
    calls = OpenAIProvider(client=StubClient(response)).complete(req()).tool_calls
    assert [(c.name, dict(c.arguments)) for c in calls] == [
        ("get_forecast", {"location": "Sydney"})
    ]


def test_malformed_tool_arguments_do_not_crash_the_run():
    """The model did call the tool. A scorer comparing arguments fails it on
    the merits rather than the run dying on a JSON error."""
    response = Response()
    response.output = [FunctionCall("get_forecast", "{not json")]
    calls = OpenAIProvider(client=StubClient(response)).complete(req()).tool_calls
    assert [(c.name, dict(c.arguments)) for c in calls] == [("get_forecast", {})]
