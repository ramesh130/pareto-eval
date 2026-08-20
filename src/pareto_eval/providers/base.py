"""The provider seam.

WHY THIS BOUNDARY EXISTS
------------------------
Testability first, pluggability second. Every test in this project has to run
with no API key and no network, which is only possible if there is exactly one
place a model call happens. This is that place.

The seam is deliberately narrow: a `Request` in, a `Completion` out. Providers
know nothing about suites, scorers, or aggregation, and nothing above them
knows about SDKs.

LATENCY IS MEASURED HERE, ON PURPOSE
------------------------------------
Timing lives in `measured()` rather than in each provider so that every
provider measures the same span -- the model call and nothing else. A provider
that quietly included its own JSON parsing, or the scorer that runs afterwards,
would report a latency that is not the model's and no reader could tell.

`perf_counter` rather than wall-clock `time.time`: it is monotonic, so an NTP
step mid-run cannot produce a negative duration or a spurious tail.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Protocol, runtime_checkable

from ..types import ToolCall, ToolSpec


@dataclass(frozen=True)
class Request:
    """One model call, described without reference to any SDK."""

    model: str
    system: str
    user: str
    max_tokens: int
    effort: str | None = None
    thinking: bool = False
    tools: tuple[ToolSpec, ...] = ()
    params: Mapping[str, Any] = field(default_factory=dict)
    passthrough: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Completion:
    """What came back, plus everything needed to price and time it.

    Cache counters are carried separately because the API reports them
    separately and they are billed at their own rates. Recording them even
    when caching is off keeps the run rows re-pricable later.
    """

    text: str
    model: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    stop_reason: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    meta: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class Provider(Protocol):
    """What a second provider would have to implement."""

    name: str

    def complete(self, request: Request) -> Completion: ...


class ProviderError(RuntimeError):
    """A call that did not produce a usable completion.

    Raised rather than returned as an empty completion: a failed call is not a
    zero-quality answer, and the two must never be aggregated as if they were.
    """


@contextmanager
def measured() -> Iterator[list[float]]:
    """Time exactly the model call.

    Yields a one-element list that holds the elapsed milliseconds once the
    block exits -- including when it raises, so a timed-out call still reports
    how long it took to fail.
    """
    holder: list[float] = []
    start = perf_counter()
    try:
        yield holder
    finally:
        holder.append((perf_counter() - start) * 1000.0)
