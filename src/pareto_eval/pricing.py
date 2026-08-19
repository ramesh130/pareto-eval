"""Versioned model prices.

WHY THIS IS A TABLE AND NOT A CONSTANT
--------------------------------------
A hardcoded price is correct exactly until the vendor changes it, and then it
is silently wrong forever. Every comparison recomputed against a stale constant
is corrupted in a way that leaves no trace: the numbers still look plausible,
the frontier still plots, and the cost axis is quietly a lie.

So prices are dated data. Each model carries a list of periods, and a run is
priced with the period in force on the day it ran. Re-pricing a run from March
at March's rates becomes a lookup rather than an archaeology exercise.

This is not hypothetical. Claude Sonnet 5 shipped at an introductory $2.00 /
$10.00 per million tokens and reverts to $3.00 / $15.00 on 2026-09-01. An
August run and a September run cost different amounts and both are correct.

STALENESS IS AN ERROR, NOT A WARNING
------------------------------------
`as_of` records when the table was last verified against the vendor; and
`stale_after` is when it must be verified again. Past that date every lookup
raises. An unverified price table is precisely the failure this module exists
to prevent, so it fails loudly rather than emitting a number nobody will think
to question.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml

_RATE_FIELDS = ("input", "output", "cache_read", "cache_write")

# The packaged tables, one per vendor. These double as the model -> provider
# map: a model is routed to whichever vendor's table prices it, so there is one
# source of truth rather than a second list of prefixes to keep in step.
PACKAGED_TABLES = ("anthropic.yaml", "openai.yaml")


@dataclass(frozen=True)
class Price:
    """One model's rates over one period, USD per million tokens.

    `effective_from` of None means "the earliest rate this table records" --
    an open lower bound, not a launch date. The table declines to assert a
    launch date it did not verify.
    """

    model: str
    effective_from: date | None
    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float
    cache_write_per_mtok: float

    def cost_usd(
        self,
        *,
        tokens_in: int,
        tokens_out: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> float:
        """Cost of one call.

        Cached tokens are billed at their own rates and are NOT a subset of
        `tokens_in` -- the API reports them as separate counters, so adding
        them here is correct rather than double-counting.
        """
        counts = {
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cache_read_tokens": cache_read_tokens,
            "cache_write_tokens": cache_write_tokens,
        }
        for name, value in counts.items():
            if value < 0:
                raise ValueError(f"{name} cannot be negative: got {value}")

        return (
            tokens_in * self.input_per_mtok
            + tokens_out * self.output_per_mtok
            + cache_read_tokens * self.cache_read_per_mtok
            + cache_write_tokens * self.cache_write_per_mtok
        ) / 1_000_000


@dataclass(frozen=True)
class PriceTable:
    provider: str
    source: str
    as_of: date
    stale_after: date
    periods: Mapping[str, tuple[Price, ...]]

    def known_models(self) -> list[str]:
        return sorted(self.periods)

    def price_for(self, model: str, at: date | None = None) -> Price:
        """The rate in force for `model` on `at` (default: today).

        Raises rather than guessing. An unknown model, a date the table does
        not cover, and a table past its re-verification date are all cases
        where any returned number would be fiction.
        """
        when = at or date.today()

        if when > self.stale_after:
            raise ValueError(
                f"price table for {self.provider!r} was last verified {self.as_of} and "
                f"expired {self.stale_after}; refusing to price a run dated {when}. "
                "Re-check the rates against "
                f"{self.source} and move both dates."
            )

        try:
            periods = self.periods[model]
        except KeyError as exc:
            raise ValueError(
                f"no price recorded for model {model!r} (as of {self.as_of}). "
                f"Known models: {self.known_models()}. Model ids are exact and "
                "undated -- 'claude-haiku-4-5', not 'claude-haiku-4-5-20251001'."
            ) from exc

        # Periods are sorted ascending, so the last one that has already
        # started is the one in force.
        in_force = [p for p in periods if p.effective_from is None or p.effective_from <= when]
        if not in_force:
            earliest = periods[0].effective_from
            raise ValueError(
                f"no price recorded for model {model!r} on {when}; the earliest "
                f"period in this table begins {earliest}."
            )
        return in_force[-1]


def load_price_table(path: str | Path | None = None) -> PriceTable:
    """Load and validate a price table. `path` defaults to the packaged one."""
    if path is None:
        resource = files("pareto_eval") / "prices" / "anthropic.yaml"
        return _parse(yaml.safe_load(resource.read_text(encoding="utf-8")), str(resource))

    p = Path(path)
    return _parse(yaml.safe_load(p.read_text(encoding="utf-8")), str(p))


@cache
def default_price_tables() -> Mapping[str, PriceTable]:
    """Every packaged table, keyed by provider. Parsed once; immutable."""
    tables: dict[str, PriceTable] = {}
    for filename in PACKAGED_TABLES:
        resource = files("pareto_eval") / "prices" / filename
        table = _parse(yaml.safe_load(resource.read_text(encoding="utf-8")), str(resource))
        if table.provider in tables:
            raise ValueError(f"two packaged tables claim provider {table.provider!r}")
        tables[table.provider] = table
    return tables


@cache
def default_price_table() -> PriceTable:
    """The Anthropic table. Kept for callers that want one specific vendor."""
    return load_price_table()


def provider_for_model(model: str, tables: Mapping[str, PriceTable] | None = None) -> str:
    """Which vendor prices `model`.

    Routing falls out of the price tables rather than a separate prefix map,
    so adding a provider means adding its priced models and nothing else. A
    model priced by two vendors is an error: silently picking one would bill a
    run at the wrong vendor's rates.
    """
    lookup = tables if tables is not None else default_price_tables()
    owners = [name for name, table in lookup.items() if model in table.periods]

    if not owners:
        known = sorted(m for table in lookup.values() for m in table.periods)
        raise ValueError(
            f"no provider prices model {model!r}. Known models: {known}. "
            "Model ids are exact and undated."
        )
    if len(owners) > 1:
        raise ValueError(
            f"model {model!r} is priced by more than one provider: {sorted(owners)}. "
            "Refusing to guess which rates apply."
        )
    return owners[0]


def _parse(raw: Any, origin: str) -> PriceTable:
    if not isinstance(raw, dict):
        raise ValueError(f"{origin}: price table must be a mapping, got {type(raw).__name__}")

    provider = _require_str(raw, "provider", origin)
    source = _require_str(raw, "source", origin)
    as_of = _as_date(raw.get("as_of"), "as_of", origin)
    stale_after = _as_date(raw.get("stale_after"), "stale_after", origin)
    if stale_after < as_of:
        raise ValueError(
            f"{origin}: stale_after ({stale_after}) is before as_of ({as_of}); "
            "a table cannot expire before it was verified."
        )

    models = raw.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError(f"{origin}: 'models' must be a non-empty mapping")

    periods = {
        model: _parse_periods(model, entries, origin) for model, entries in models.items()
    }
    return PriceTable(
        provider=provider,
        source=source,
        as_of=as_of,
        stale_after=stale_after,
        periods=periods,
    )


def _parse_periods(model: str, entries: Any, origin: str) -> tuple[Price, ...]:
    if not isinstance(entries, Sequence) or isinstance(entries, str) or not entries:
        raise ValueError(f"{origin}: model {model!r} must hold a non-empty list of periods")

    prices: list[Price] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(
                f"{origin}: model {model!r} period {index} must be a mapping, "
                f"got {type(entry).__name__}"
            )

        # Only the first period may leave its start open; a gap anywhere later
        # would make some dates unpriceable without saying so.
        raw_start = entry.get("effective_from")
        if raw_start is None and index > 0:
            raise ValueError(
                f"{origin}: model {model!r} period {index} is missing 'effective_from'; "
                "only the first period may omit it."
            )
        start = _as_date(raw_start, "effective_from", origin) if raw_start is not None else None

        rates = {field: _as_rate(model, entry, field, index, origin) for field in _RATE_FIELDS}
        prices.append(
            Price(
                model=model,
                effective_from=start,
                input_per_mtok=rates["input"],
                output_per_mtok=rates["output"],
                cache_read_per_mtok=rates["cache_read"],
                cache_write_per_mtok=rates["cache_write"],
            )
        )

    # Only the first period may be open-ended, so drop a leading None and
    # compare the rest -- slicing unconditionally would skip the first date
    # whenever it is present and let an out-of-order pair through.
    starts = [p.effective_from for p in prices]
    starts = starts[1:] if starts[0] is None else starts
    if starts != sorted(starts):
        raise ValueError(
            f"{origin}: model {model!r} periods are out of order: {starts}. "
            "List them chronologically -- lookup takes the last period in force."
        )
    if len(set(starts)) != len(starts):
        raise ValueError(
            f"{origin}: model {model!r} has two periods starting on the same date: {starts}"
        )
    return tuple(prices)


def _require_str(raw: dict[str, Any], key: str, origin: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{origin}: {key!r} must be a non-empty string, got {value!r}")
    return value


def _as_date(value: Any, key: str, origin: str) -> date:
    """Accept what YAML gives us for a date, reject anything ambiguous."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{origin}: {key!r} is not an ISO date: {value!r}") from exc
    raise ValueError(f"{origin}: {key!r} must be an ISO date, got {value!r}")


def _as_rate(model: str, entry: dict[str, Any], field: str, index: int, origin: str) -> float:
    if field not in entry:
        raise ValueError(
            f"{origin}: model {model!r} period {index} is missing rate {field!r}. "
            "Every rate is explicit; a missing one would default to free."
        )
    value = entry[field]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{origin}: model {model!r} period {index} rate {field!r} must be a number, "
            f"got {value!r}"
        )
    if value < 0:
        raise ValueError(
            f"{origin}: model {model!r} period {index} rate {field!r} is negative: {value}"
        )
    return float(value)
