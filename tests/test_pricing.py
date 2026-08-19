from datetime import date

import pytest
import yaml

from pareto_eval.pricing import (
    default_price_table,
    default_price_tables,
    load_price_table,
    provider_for_model,
)

TABLE = default_price_table()


RATES = {"input": 1.0, "output": 2.0, "cache_read": 0.1, "cache_write": 1.25}


def write_table(tmp_path, models, *, as_of="2026-08-19", stale_after="2026-12-31"):
    """Write a throwaway table so validation is tested on structure, not on
    hand-indented YAML text."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "prices.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "provider": "test",
                "source": "https://example.invalid/pricing",
                "as_of": as_of,
                "stale_after": stale_after,
                "models": models,
            }
        ),
        encoding="utf-8",
    )
    return path


# --- the property the whole module exists for --------------------------------


def test_the_same_model_costs_different_amounts_in_different_months():
    """Sonnet 5's introductory rate reverts on 2026-09-01.

    An August run and a September run are priced differently and both are
    correct. A hardcoded constant would silently make one of them wrong.
    """
    august = TABLE.price_for("claude-sonnet-5", date(2026, 8, 19))
    september = TABLE.price_for("claude-sonnet-5", date(2026, 9, 1))

    assert august.input_per_mtok == 2.00
    assert september.input_per_mtok == 3.00
    assert august.output_per_mtok == 10.00
    assert september.output_per_mtok == 15.00


def test_a_period_runs_up_to_the_day_before_the_next_one_starts():
    assert TABLE.price_for("claude-sonnet-5", date(2026, 8, 31)).input_per_mtok == 2.00


def test_open_ended_first_period_prices_dates_before_the_table_was_written():
    """No effective_from means an open lower bound, not a launch date."""
    assert TABLE.price_for("claude-opus-5", date(2020, 1, 1)).input_per_mtok == 5.00


# --- refusing to guess -------------------------------------------------------


def test_unknown_model_raises_and_names_what_it_does_know():
    with pytest.raises(ValueError, match="no price recorded for model 'gpt-9'"):
        TABLE.price_for("gpt-9", date(2026, 8, 19))


def test_a_dated_model_id_is_not_silently_accepted():
    """Model ids are exact and undated.

    'claude-haiku-4-5-20251001' looks close enough to work and prices nothing;
    charging $0 for a whole variant is the failure mode worth being loud about.
    """
    with pytest.raises(ValueError, match="claude-haiku-4-5-20251001"):
        TABLE.price_for("claude-haiku-4-5-20251001", date(2026, 8, 19))


def test_an_expired_table_refuses_to_price_rather_than_using_old_rates():
    with pytest.raises(ValueError, match="expired 2026-12-31"):
        TABLE.price_for("claude-opus-5", date(2027, 1, 1))


def test_a_date_before_every_recorded_period_raises(tmp_path):
    table = load_price_table(
        write_table(tmp_path, {"m": [{"effective_from": "2026-06-01", **RATES}]})
    )
    assert table.price_for("m", date(2026, 6, 1)).input_per_mtok == 1.0
    with pytest.raises(ValueError, match="earliest period in this table begins 2026-06-01"):
        table.price_for("m", date(2026, 5, 31))


# --- arithmetic --------------------------------------------------------------


def test_rates_are_per_million_tokens():
    price = TABLE.price_for("claude-opus-5", date(2026, 8, 19))
    assert price.cost_usd(tokens_in=1_000_000, tokens_out=1_000_000) == pytest.approx(30.00)
    assert price.cost_usd(tokens_in=1_000, tokens_out=500) == pytest.approx(0.0175)


def test_cached_tokens_are_billed_at_their_own_rates():
    """The API reports cache counters separately from input_tokens, so they
    add rather than double-count."""
    price = TABLE.price_for("claude-opus-5", date(2026, 8, 19))
    cost = price.cost_usd(
        tokens_in=1_000_000,
        tokens_out=0,
        cache_read_tokens=1_000_000,
        cache_write_tokens=1_000_000,
    )
    assert cost == pytest.approx(5.00 + 0.50 + 6.25)


def test_zero_tokens_cost_nothing():
    price = TABLE.price_for("claude-haiku-4-5", date(2026, 8, 19))
    assert price.cost_usd(tokens_in=0, tokens_out=0) == 0.0


def test_negative_token_counts_are_rejected():
    price = TABLE.price_for("claude-opus-5", date(2026, 8, 19))
    with pytest.raises(ValueError, match="tokens_out cannot be negative: got -1"):
        price.cost_usd(tokens_in=10, tokens_out=-1)


# --- table validation --------------------------------------------------------


def test_a_missing_rate_is_rejected_rather_than_defaulting_to_free(tmp_path):
    incomplete = {k: v for k, v in RATES.items() if k != "cache_write"}
    with pytest.raises(ValueError, match="missing rate 'cache_write'"):
        load_price_table(write_table(tmp_path, {"m": [incomplete]}))


def test_periods_after_the_first_must_declare_when_they_start(tmp_path):
    with pytest.raises(ValueError, match="only the first period may omit it"):
        load_price_table(write_table(tmp_path, {"m": [dict(RATES), dict(RATES)]}))


def test_out_of_order_periods_are_rejected(tmp_path):
    models = {
        "m": [
            {"effective_from": "2026-07-01", **RATES},
            {"effective_from": "2026-06-01", **RATES},
        ]
    }
    with pytest.raises(ValueError, match="out of order"):
        load_price_table(write_table(tmp_path, models))


def test_a_table_cannot_expire_before_it_was_verified(tmp_path):
    with pytest.raises(ValueError, match="cannot expire before it was verified"):
        load_price_table(
            write_table(tmp_path, {"m": [dict(RATES)]}, stale_after="2026-01-01")
        )


def test_a_negative_rate_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="rate 'input' is negative"):
        load_price_table(write_table(tmp_path, {"m": [{**RATES, "input": -1.0}]}))


def test_an_empty_model_list_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="non-empty list of periods"):
        load_price_table(write_table(tmp_path, {"m": []}))


# --- the packaged table ------------------------------------------------------


def test_the_packaged_table_covers_every_model_the_example_suite_names():
    # suites/example/tasks.yaml, with the dated haiku id corrected.
    for model in ("claude-haiku-4-5", "claude-sonnet-5"):
        assert TABLE.price_for(model, TABLE.as_of).input_per_mtok > 0


def test_the_packaged_table_records_when_it_was_verified():
    assert TABLE.as_of == date(2026, 8, 19)
    assert TABLE.stale_after > TABLE.as_of
    assert TABLE.source.startswith("https://")


# --- routing a model to its vendor -------------------------------------------


def test_every_packaged_table_is_keyed_by_its_own_provider():
    assert sorted(default_price_tables()) == ["anthropic", "openai"]


@pytest.mark.parametrize(
    "model,vendor",
    [
        ("claude-sonnet-5", "anthropic"),
        ("claude-haiku-4-5", "anthropic"),
        ("gpt-5.6-luna", "openai"),
        ("o4-mini", "openai"),
    ],
)
def test_a_model_routes_to_whichever_table_prices_it(model, vendor):
    """Routing falls out of the price tables, so adding a provider means
    adding its priced models and nothing else."""
    assert provider_for_model(model) == vendor


def test_a_model_no_table_prices_is_refused():
    with pytest.raises(ValueError, match="no provider prices model 'gpt-9'"):
        provider_for_model("gpt-9")


def test_a_model_two_vendors_claim_is_refused_rather_than_guessed(tmp_path):
    """Picking one silently would bill the run at the wrong vendor's rates."""
    a = load_price_table(write_table(tmp_path / "a", {"shared": [dict(RATES)]}))
    b = load_price_table(write_table(tmp_path / "b", {"shared": [dict(RATES)]}))
    tables = {"one": a, "two": b}
    with pytest.raises(ValueError, match="priced by more than one provider"):
        provider_for_model("shared", tables)
