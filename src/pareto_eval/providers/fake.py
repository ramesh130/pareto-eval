"""A provider that never leaves the process.

This lives in the package rather than in `tests/` for two reasons: it backs
`--dry-run`, so the seam is exercised by the demo path and not only by tests,
and a fake that ships with the thing it fakes cannot drift from the interface
it is standing in for.

DRY-RUN RESULTS ARE NOT RESULTS
-------------------------------
The default reply is an obvious marker string, so a dry run scores zero on
every task. That is the honest outcome: nothing was measured. Inventing
plausible-looking quality here would put fabricated numbers on a frontier, and
they would be indistinguishable from real ones the moment they were written to
disk. Tests that need a spread of scores supply their own replies.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ..types import ToolCall
from .base import Completion, ProviderError, Request, measured

DRY_RUN_TEXT = "[dry-run: no model was called]"


@dataclass(frozen=True)
class FakeReply:
    """What the fake should return for one request."""

    text: str
    tokens_in: int = 100
    tokens_out: int = 20
    latency_ms: float | None = None
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    tool_calls: tuple[ToolCall, ...] = ()
    error: str | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)


def dry_run_reply(request: Request) -> FakeReply:
    """Deterministic, and deliberately wrong on every task."""
    return FakeReply(
        text=DRY_RUN_TEXT,
        tokens_in=len(request.system) + len(request.user),
        tokens_out=len(DRY_RUN_TEXT),
        latency_ms=0.0,
    )


class FakeProvider:
    """Replies from a script instead of an API.

    `reply` may be a callable, or a mapping keyed by task text for the common
    case of scripting a whole suite.
    """

    name = "fake"

    def __init__(
        self,
        reply: Callable[[Request], FakeReply] | Mapping[str, FakeReply] | None = None,
    ) -> None:
        self._reply = dry_run_reply if reply is None else reply
        self.requests: list[Request] = []

    def complete(self, request: Request) -> Completion:
        self.requests.append(request)

        with measured() as elapsed:
            reply = self._lookup(request)
            if reply.error is not None:
                raise ProviderError(reply.error)

        return Completion(
            text=reply.text,
            model=request.model,
            tokens_in=reply.tokens_in,
            tokens_out=reply.tokens_out,
            # A scripted latency is the point of the fake -- p95 behaviour is
            # untestable if the numbers depend on how fast the test machine is.
            latency_ms=elapsed[0] if reply.latency_ms is None else reply.latency_ms,
            cache_read_tokens=reply.cache_read_tokens,
            cache_write_tokens=reply.cache_write_tokens,
            stop_reason="end_turn",
            tool_calls=reply.tool_calls,
            meta={**reply.meta, "fake": True},
        )

    def _lookup(self, request: Request) -> FakeReply:
        if callable(self._reply):
            return self._reply(request)
        try:
            return self._reply[request.user]
        except KeyError as exc:
            raise ProviderError(
                f"FakeProvider has no scripted reply for {request.user!r}"
            ) from exc
