import argparse
import json
from datetime import date
from pathlib import Path

import pytest
import yaml

from pareto_eval.cli import _providers_for, main
from pareto_eval.providers.base import ProviderError, Request
from pareto_eval.providers.fake import FakeProvider, FakeReply
from pareto_eval.runner import RunAborted, read_results, run_suite
from pareto_eval.suite import load_suite
from pareto_eval.types import ToolCall

ANSWERS = {"2+2?": "4", "capital of Australia?": "Canberra"}


def build_suite(tmp_path, *, models=("claude-sonnet-5", "claude-haiku-4-5"), scorer="exact_match"):
    (tmp_path / "prompts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "prompts" / "p.md").write_text("be terse", encoding="utf-8")
    data = {
        "suite": "t",
        "version": 1,
        "defaults": {"max_tokens": 64},
        "variants": [
            {"id": f"v{i}", "model": model, "prompt": "prompts/p.md"}
            for i, model in enumerate(models)
        ],
        "tasks": [
            {
                "id": "sum",
                "input": "2+2?",
                "scorer": scorer,
                "expected": "4",
                "rubric": "unused",
                "expected_tool": "unused",
            },
            {
                "id": "capital",
                "input": "capital of Australia?",
                "scorer": scorer,
                "expected": "Canberra",
                "rubric": "unused",
                "expected_tool": "unused",
            },
        ],
    }
    (tmp_path / "tasks.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_suite(tmp_path)


def correct_provider(latency_ms=100.0):
    # ANSWERS.get, not ANSWERS[...]: the runner warms each provider with a
    # "ping" before measuring, and that is not one of the suite's tasks.
    return FakeProvider(
        lambda r: FakeReply(text=ANSWERS.get(r.user, "warm"), tokens_in=100, tokens_out=10,
                            latency_ms=latency_ms)
    )


def task_requests(provider):
    return [r for r in provider.requests if r.user != "ping"]


# --- a run end to end --------------------------------------------------------


def test_a_run_produces_one_operating_point_per_variant(tmp_path):
    suite = build_suite(tmp_path / "s")
    run = run_suite(suite, correct_provider(), out_dir=tmp_path / "runs")

    assert [p.variant_id for p in run.points] == ["v0", "v1"]
    assert all(p.values["quality"] == 1.0 for p in run.points)
    assert all(p.n_tasks == 2 for p in run.points)


def test_the_cheaper_model_costs_less_for_the_same_tokens(tmp_path):
    suite = build_suite(tmp_path / "s")
    run = run_suite(suite, correct_provider(), out_dir=tmp_path / "runs")

    sonnet, haiku = run.points
    assert haiku.values["cost_usd"] < sonnet.values["cost_usd"]


def test_a_run_is_priced_at_the_rates_in_force_on_its_date(tmp_path):
    """The same run costs different amounts either side of a price change."""
    suite = build_suite(tmp_path / "s", models=("claude-sonnet-5",))
    august = run_suite(
        suite, correct_provider(), out_dir=tmp_path / "a", run_date=date(2026, 8, 19)
    )
    september = run_suite(
        suite, correct_provider(), out_dir=tmp_path / "b", run_date=date(2026, 9, 1)
    )

    assert september.points[0].values["cost_usd"] > august.points[0].values["cost_usd"]


def test_only_the_requested_variants_run(tmp_path):
    suite = build_suite(tmp_path / "s")
    provider = correct_provider()
    run = run_suite(suite, provider, out_dir=tmp_path / "runs", variants=["v1"])

    assert [p.variant_id for p in run.points] == ["v1"]
    assert len(task_requests(provider)) == 2


def test_an_unknown_variant_filter_is_rejected(tmp_path):
    suite = build_suite(tmp_path / "s")
    with pytest.raises(ValueError, match="has no variant"):
        run_suite(suite, correct_provider(), out_dir=tmp_path / "runs", variants=["nope"])


# --- failing before anything is spent ----------------------------------------


def test_an_unpriceable_model_stops_the_run_before_the_first_call(tmp_path):
    suite = build_suite(tmp_path / "s", models=("gpt-9",))
    provider = correct_provider()
    with pytest.raises(ValueError, match="no provider prices model 'gpt-9'"):
        run_suite(suite, provider, out_dir=tmp_path / "runs")
    assert provider.requests == []


def test_a_suite_needing_unbuilt_scorers_is_refused_before_the_first_call(
    tmp_path, monkeypatch
):
    from pareto_eval.scorers import SCORERS, ScorerSpec

    monkeypatch.setitem(
        SCORERS,
        "future_scorer",
        ScorerSpec("future_scorer", (), implemented=False, summary="M9"),
    )
    suite = build_suite(tmp_path / "s", scorer="future_scorer")
    provider = correct_provider()
    with pytest.raises(ValueError, match="declared but not built yet"):
        run_suite(suite, provider, out_dir=tmp_path / "runs")
    assert provider.requests == []


# --- raw rows survive a failure ----------------------------------------------


def test_rows_completed_before_a_failure_are_still_on_disk(tmp_path):
    """Re-running costs money; re-aggregating is free. A crash mid-run must
    not make the rows already paid for unrecoverable."""
    calls = {"n": 0}

    def flaky(request: Request) -> FakeReply:
        if request.user == "ping":
            return FakeReply(text="warm")
        calls["n"] += 1
        if calls["n"] == 3:
            return FakeReply(text="", error="529 overloaded")
        return FakeReply(text=ANSWERS[request.user])

    suite = build_suite(tmp_path / "s")
    with pytest.raises(RunAborted) as excinfo:
        run_suite(suite, FakeProvider(flaky), out_dir=tmp_path / "runs")

    rows = [r for r in read_results(excinfo.value.directory) if r.task_id != "__warmup__"]
    assert [r.task_id for r in rows] == ["sum", "capital", "sum"]
    assert [r.error for r in rows[:2]] == [None, None]
    assert rows[2].error == "529 overloaded"


def test_an_aborted_run_says_so_in_its_manifest(tmp_path):
    suite = build_suite(tmp_path / "s")
    provider = FakeProvider(lambda r: FakeReply(text="", error="boom"))
    with pytest.raises(RunAborted) as excinfo:
        run_suite(suite, provider, out_dir=tmp_path / "runs")

    manifest = json.loads((excinfo.value.directory / "manifest.json").read_text())
    assert manifest["status"] == "aborted"
    assert manifest["finished_at"] is not None


def test_a_failure_stops_the_run_rather_than_paying_for_the_rest(tmp_path):
    suite = build_suite(tmp_path / "s")
    provider = FakeProvider(lambda r: FakeReply(text="", error="boom"))
    with pytest.raises(RunAborted):
        run_suite(suite, provider, out_dir=tmp_path / "runs")

    # The warm-up is the first call, so a broken provider costs exactly one.
    assert len(provider.requests) == 1


# --- what a run records ------------------------------------------------------


def test_the_manifest_records_the_suite_fingerprint_and_the_price_table(tmp_path):
    suite = build_suite(tmp_path / "s")
    run = run_suite(suite, correct_provider(), out_dir=tmp_path / "runs")

    manifest = json.loads((run.directory / "manifest.json").read_text())
    assert manifest["suite"]["fingerprint"] == suite.fingerprint
    assert manifest["suite"]["content_hash"] == suite.content_hash
    assert [t["provider"] for t in manifest["price_tables"]] == ["anthropic"]
    assert manifest["price_tables"][0]["as_of"] == "2026-08-19"
    assert manifest["aggregation"]["latency_p95_ms"] == "p95, nearest-rank"
    assert manifest["status"] == "complete"


def test_raw_rows_can_be_re_read_without_re_running(tmp_path):
    suite = build_suite(tmp_path / "s")
    run = run_suite(suite, correct_provider(), out_dir=tmp_path / "runs")

    rows = read_results(run.directory)
    measured = [r for r in rows if r.task_id != "__warmup__"]
    assert len(measured) == 4
    assert measured == list(run.results)


def test_run_directories_sort_chronologically(tmp_path):
    suite = build_suite(tmp_path / "s")
    first = run_suite(suite, correct_provider(), out_dir=tmp_path / "runs")
    second = run_suite(suite, correct_provider(), out_dir=tmp_path / "runs")

    assert first.run_id != second.run_id
    assert sorted([second.run_id, first.run_id]) == [first.run_id, second.run_id]


def test_a_dry_run_is_marked_on_every_point(tmp_path):
    suite = build_suite(tmp_path / "s")
    run = run_suite(suite, FakeProvider(), out_dir=tmp_path / "runs", dry_run=True)
    assert all(p.meta["dry_run"] for p in run.points)


# --- the command line --------------------------------------------------------


def test_the_dry_run_command_succeeds_without_an_api_key(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    repo = Path(__file__).resolve().parent.parent
    code = main(["run", str(repo / "suites" / "smoke"), "--dry-run", "--out", str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "DRY RUN" in out
    assert "sonnet-low" in out and "sonnet-high" in out


def test_a_dry_run_never_reaches_a_live_provider(tmp_path):
    """The only CLI path the tests exercise. A live run is deliberately not
    covered end to end: on a machine with credentials resolved it would make a
    real billed call, which no test may do."""
    suite = build_suite(tmp_path / "s")
    args = argparse.Namespace(dry_run=True, variants=None)
    assert isinstance(_providers_for(args, suite), FakeProvider)


def test_a_provider_that_cannot_be_built_exits_nonzero_with_its_reason(tmp_path, capsys,
                                                                      monkeypatch):
    def refuse(_args, _suite):
        raise ProviderError("no Anthropic credentials resolved")

    monkeypatch.setattr("pareto_eval.cli._providers_for", refuse)
    repo = Path(__file__).resolve().parent.parent
    code = main(["run", str(repo / "suites" / "smoke"), "--out", str(tmp_path)])

    assert code == 1
    assert "no Anthropic credentials resolved" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []  # failed before any run directory


def test_a_suite_with_a_deferred_scorer_stops_and_says_what_to_run_next(tmp_path, capsys):
    """The example suite includes an llm_judge task. The run persists its rows
    and produces no operating point, because scoring those rows needs a model."""
    repo = Path(__file__).resolve().parent.parent
    code = main(["run", str(repo / "suites" / "example"), "--dry-run", "--out", str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "no operating point exists" in out.lower()
    assert "llm_judge" in out
    assert "pareto-eval judge" in out


# --- routing across vendors --------------------------------------------------


def test_one_run_can_mix_vendors_on_a_single_frontier(tmp_path):
    """The seam's whole purpose: quality, cost and latency compared across
    providers, which is the comparison a scalar score cannot express."""
    suite = build_suite(tmp_path / "s", models=("claude-sonnet-5", "gpt-5.6-luna"))
    anthropic, openai = correct_provider(), correct_provider()

    run = run_suite(
        suite,
        {"anthropic": anthropic, "openai": openai},
        out_dir=tmp_path / "runs",
    )

    assert [p.variant_id for p in run.points] == ["v0", "v1"]
    assert len(task_requests(anthropic)) == 2 and len(task_requests(openai)) == 2

    manifest = json.loads((run.directory / "manifest.json").read_text())
    assert manifest["providers"] == ["anthropic", "openai"]
    assert [t["provider"] for t in manifest["price_tables"]] == ["anthropic", "openai"]
    assert [v["provider"] for v in manifest["variants"]] == ["anthropic", "openai"]


def test_a_missing_provider_names_the_vendor_it_needed(tmp_path):
    suite = build_suite(tmp_path / "s", models=("gpt-5.6-luna",))
    with pytest.raises(ValueError, match="needs the 'openai' provider"):
        run_suite(suite, {"anthropic": correct_provider()}, out_dir=tmp_path / "runs")


def test_a_single_provider_still_serves_every_variant(tmp_path):
    """How the fake is used in dry runs: no routing, one provider for all."""
    suite = build_suite(tmp_path / "s", models=("claude-sonnet-5", "gpt-5.6-luna"))
    provider = correct_provider()
    run = run_suite(suite, provider, out_dir=tmp_path / "runs")
    assert len(task_requests(provider)) == 4 and len(run.points) == 2


def test_each_row_records_which_vendor_answered(tmp_path):
    suite = build_suite(tmp_path / "s", models=("gpt-5.6-luna",))
    run = run_suite(suite, {"openai": correct_provider()}, out_dir=tmp_path / "runs")
    assert {r.meta["provider"] for r in run.results} == {"openai"}


# --- warm-up -----------------------------------------------------------------


def test_each_provider_is_warmed_before_anything_is_measured(tmp_path):
    """The first call of a run pays TLS and connection setup. On a short suite
    that lands in p95 and can decide the latency axis on its own -- it did, on
    this harness's first real run, inventing a domination out of a cold socket.
    """
    suite = build_suite(tmp_path / "s", models=("claude-sonnet-5", "gpt-5.6-luna"))
    anthropic, openai = correct_provider(), correct_provider()
    run_suite(suite, {"anthropic": anthropic, "openai": openai}, out_dir=tmp_path / "runs")

    assert [r.user for r in anthropic.requests][0] == "ping"
    assert [r.user for r in openai.requests][0] == "ping"


def test_the_warm_up_uses_the_variants_own_knobs_but_a_small_ceiling(tmp_path):
    suite = build_suite(tmp_path / "s", models=("claude-sonnet-5",))
    provider = correct_provider()
    run_suite(suite, provider, out_dir=tmp_path / "runs")

    warmup = provider.requests[0]
    assert warmup.model == "claude-sonnet-5"
    assert warmup.max_tokens == 64


def test_the_warm_up_is_persisted_rather_than_discarded(tmp_path):
    """It cost money. No spend should be missing from the raw rows."""
    suite = build_suite(tmp_path / "s", models=("claude-sonnet-5",))
    run = run_suite(suite, correct_provider(), out_dir=tmp_path / "runs")

    rows = read_results(run.directory)
    warmups = [r for r in rows if r.task_id == "__warmup__"]
    assert len(warmups) == 1
    assert warmups[0].meta["warmup"] is True
    assert warmups[0].cost_usd > 0


def test_the_warm_up_is_kept_out_of_the_operating_point(tmp_path):
    suite = build_suite(tmp_path / "s", models=("claude-sonnet-5",))
    run = run_suite(suite, correct_provider(), out_dir=tmp_path / "runs")

    point = run.points[0]
    assert point.n_tasks == 2
    assert point.meta["warmup_rows_excluded"] == 0  # already filtered before aggregation


def test_re_aggregating_from_disk_cannot_fold_the_warm_up_back_in(tmp_path):
    """read_results returns every row, warm-ups included, so aggregation has
    to filter them itself or an offline re-run would double-count."""
    suite = build_suite(tmp_path / "s", models=("claude-sonnet-5",))
    run = run_suite(suite, correct_provider(), out_dir=tmp_path / "runs")

    from pareto_eval.aggregate import aggregate_all

    reaggregated = aggregate_all(read_results(run.directory))
    assert [p.values for p in reaggregated] == [p.values for p in run.points]


def test_a_warm_up_failure_aborts_before_any_task_is_paid_for(tmp_path):
    suite = build_suite(tmp_path / "s", models=("claude-sonnet-5",))
    provider = FakeProvider(lambda r: FakeReply(text="", error="401 bad key"))

    with pytest.raises(RunAborted, match="__warmup__"):
        run_suite(suite, provider, out_dir=tmp_path / "runs")
    assert len(provider.requests) == 1


# --- tool calls end to end ---------------------------------------------------


def tool_suite(tmp_path):
    (tmp_path / "prompts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "prompts" / "p.md").write_text("be terse", encoding="utf-8")
    (tmp_path / "tasks.yaml").write_text(
        yaml.safe_dump({
            "suite": "t",
            "version": 1,
            "defaults": {"max_tokens": 64},
            "variants": [{"id": "v", "model": "claude-sonnet-5", "prompt": "prompts/p.md"}],
            "tools": [{"name": "get_forecast", "description": "d",
                       "input_schema": {"type": "object",
                                        "properties": {"location": {"type": "string"}}}}],
            "tasks": [{"id": "weather", "input": "weather in Sydney?",
                       "scorer": "tool_call", "expected_tool": "get_forecast",
                       "expected_args": {"location": "Sydney"}}],
        }),
        encoding="utf-8",
    )
    return load_suite(tmp_path)


def test_a_correct_tool_call_scores_one_end_to_end(tmp_path):
    suite = tool_suite(tmp_path / "s")
    provider = FakeProvider(
        lambda r: FakeReply(text="", tool_calls=(ToolCall("get_forecast", {"location": "Sydney"}),))
    )
    run = run_suite(suite, provider, out_dir=tmp_path / "runs")
    assert run.points[0].values["quality"] == 1.0


def test_the_wrong_tool_scores_zero_end_to_end(tmp_path):
    suite = tool_suite(tmp_path / "s")
    provider = FakeProvider(
        lambda r: FakeReply(text="", tool_calls=(ToolCall("search", {"q": "Sydney"}),))
    )
    run = run_suite(suite, provider, out_dir=tmp_path / "runs")
    assert run.points[0].values["quality"] == 0.0


def test_the_calls_the_model_made_are_persisted_on_the_row(tmp_path):
    """Wrong tool and wrong arguments both score 0. Only the row shows which."""
    suite = tool_suite(tmp_path / "s")
    provider = FakeProvider(
        lambda r: FakeReply(text="", tool_calls=(ToolCall("get_forecast", {"location": "Perth"}),))
    )
    run = run_suite(suite, provider, out_dir=tmp_path / "runs")

    rows = [r for r in read_results(run.directory) if r.task_id != "__warmup__"]
    assert rows[0].meta["tool_calls"] == [
        {"name": "get_forecast", "arguments": {"location": "Perth"}}
    ]


def test_the_suites_tools_are_offered_to_the_model(tmp_path):
    suite = tool_suite(tmp_path / "s")
    provider = FakeProvider(lambda r: FakeReply(text=""))
    run_suite(suite, provider, out_dir=tmp_path / "runs")

    task_call = task_requests(provider)[0]
    assert [t.name for t in task_call.tools] == ["get_forecast"]


def test_the_warm_up_is_not_offered_tools(tmp_path):
    """It is a connection probe. A tool call there would cost and time
    something that is not part of the suite."""
    suite = tool_suite(tmp_path / "s")
    provider = FakeProvider(lambda r: FakeReply(text=""))
    run_suite(suite, provider, out_dir=tmp_path / "runs")

    assert provider.requests[0].user == "ping"
    assert provider.requests[0].tools == ()


def test_sampling_settings_follow_the_variant_onto_its_operating_point(tmp_path):
    """They live on the variant, not the rows, so the report can only flag them
    if the runner attaches them here."""
    (tmp_path / "s" / "prompts").mkdir(parents=True)
    (tmp_path / "s" / "prompts" / "p.md").write_text("x", encoding="utf-8")
    (tmp_path / "s" / "tasks.yaml").write_text(
        yaml.safe_dump({
            "suite": "t", "version": 1, "defaults": {"max_tokens": 64},
            "variants": [
                {"id": "warm", "model": "claude-haiku-4-5", "prompt": "prompts/p.md",
                 "params": {"temperature": 0.8}},
                {"id": "cold", "model": "claude-haiku-4-5", "prompt": "prompts/p.md"},
            ],
            "tasks": [{"id": "t1", "input": "2+2?", "scorer": "exact_match", "expected": "4"}],
        }),
        encoding="utf-8",
    )
    suite = load_suite(tmp_path / "s")
    run = run_suite(suite, correct_provider(), out_dir=tmp_path / "runs")

    by_id = {p.variant_id: p for p in run.points}
    assert by_id["warm"].meta["nondeterministic"] is True
    assert by_id["warm"].meta["params"] == "temperature=0.8"
    assert by_id["cold"].meta["nondeterministic"] is False

    manifest = json.loads((run.directory / "manifest.json").read_text())
    assert manifest["variants"][0]["params"] == {"temperature": 0.8}
