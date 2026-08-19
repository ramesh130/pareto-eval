import pytest

from pareto_eval.providers.base import Provider, ProviderError, Request, measured
from pareto_eval.providers.fake import DRY_RUN_TEXT, FakeProvider, FakeReply

REQ = Request(model="claude-sonnet-5", system="be terse", user="2+2?", max_tokens=16)


def test_the_fake_satisfies_the_provider_interface():
    assert isinstance(FakeProvider(), Provider)


def test_a_scripted_reply_comes_back_with_its_token_counts():
    provider = FakeProvider(lambda r: FakeReply(text="4", tokens_in=7, tokens_out=1))
    completion = provider.complete(REQ)
    assert (completion.text, completion.tokens_in, completion.tokens_out) == ("4", 7, 1)
    assert completion.model == "claude-sonnet-5"


def test_scripted_latency_wins_so_timings_do_not_depend_on_the_test_machine():
    provider = FakeProvider(lambda r: FakeReply(text="4", latency_ms=1234.0))
    assert provider.complete(REQ).latency_ms == 1234.0


def test_replies_can_be_scripted_by_task_text():
    provider = FakeProvider({"2+2?": FakeReply(text="4")})
    assert provider.complete(REQ).text == "4"


def test_an_unscripted_request_raises_rather_than_inventing_an_answer():
    with pytest.raises(ProviderError, match="no scripted reply"):
        FakeProvider({}).complete(REQ)


def test_a_failed_call_raises_rather_than_returning_an_empty_completion():
    """A failure is not a zero-quality answer, and must not aggregate as one."""
    provider = FakeProvider(lambda r: FakeReply(text="", error="529 overloaded"))
    with pytest.raises(ProviderError, match="529 overloaded"):
        provider.complete(REQ)


def test_the_dry_run_reply_is_obviously_not_a_result():
    assert FakeProvider().complete(REQ).text == DRY_RUN_TEXT


def test_the_provider_records_what_it_was_asked():
    provider = FakeProvider()
    provider.complete(REQ)
    assert provider.requests == [REQ]


def test_measured_reports_elapsed_time_even_when_the_call_fails():
    holder = []
    with pytest.raises(ProviderError):
        with measured() as holder:
            raise ProviderError("boom")
    assert len(holder) == 1 and holder[0] >= 0.0
