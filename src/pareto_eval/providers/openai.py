"""The OpenAI provider -- the second implementation of the seam.

This is what `providers/base.py` was built for. Nothing above it changed to
accommodate a second vendor: the runner routes on the model, the price table
prices it, and the aggregation does not know either exists.

The same three measurement decisions as the Anthropic provider, for the same
reasons: retries off, so backoff cannot be timed as latency; no silent model
substitution; caching not enabled, though the counters are recorded.

ONE DECISION THIS PROVIDER MAKES ALONE
--------------------------------------
`store=False` on every call. The Responses API retains responses server-side
by default, which would quietly put an eval suite's prompts and every model
output into vendor-side storage. That may be fine for an application and it is
not the harness's call to make silently, so it is off and stated here.

REASONING IS THE SAME KNOB AS THINKING HERE
-------------------------------------------
Anthropic separates "is thinking on" from "how much effort". OpenAI expresses
both as `reasoning.effort`, so `thinking: false` maps to effort "none" and
`thinking: true` requires the suite to state an effort rather than have this
provider invent one.
"""

from __future__ import annotations

import json
from typing import Any

from ..params import reject_unsupported
from ..types import ToolCall
from .base import Completion, ProviderError, Request, measured

# Models accepting a `reasoning` parameter, checked against the pricing and
# reasoning docs on 2026-08-19. Per-model effort support is NOT encoded: the
# SDK's accepted levels are known but which model takes which was not verified
# against a primary source, so an unsupported level is left to fail loudly as
# an API error rather than be guessed at here.
REASONING_MODELS = frozenset(
    {
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "gpt-5.5",
        "gpt-5.4",
        "gpt-5.4-mini",
        "gpt-5.4-nano",
        "gpt-5.2",
        "gpt-5.1",
        "gpt-5",
        "gpt-5-mini",
        "gpt-5-nano",
        "o3",
        "o4-mini",
    }
)

# The effort values the SDK's own type accepts.
EFFORT_LEVELS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})

# Reasoning models do not take sampling parameters; the Responses API has no
# stop_sequences at all. Checked against the SDK's own types on 2026-08-20.
SAMPLING_PARAM_NAMES = ("temperature", "top_p")

DEFAULT_TIMEOUT_S = 600.0


class OpenAIProvider:
    """Live calls to the OpenAI Responses API."""

    name = "openai"

    def __init__(
        self,
        *,
        client: Any = None,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        self._client = client if client is not None else _build_client(api_key, timeout)

    def complete(self, request: Request) -> Completion:
        params = build_params(request)

        with measured() as elapsed:
            try:
                response = self._client.responses.create(**params)
            except Exception as exc:  # noqa: BLE001 - re-raised as ProviderError below
                raise _as_provider_error(exc, request) from exc

        return _to_completion(response, request, elapsed[0])


def build_params(request: Request) -> dict[str, Any]:
    """Translate a `Request` into Responses API parameters."""
    params: dict[str, Any] = {
        "model": request.model,
        "instructions": request.system,
        "input": request.user,
        "max_output_tokens": request.max_tokens,
        # See the module docstring: never retain an eval's prompts and outputs
        # server-side as a side effect of measuring something.
        "store": False,
    }

    reasoning = _reasoning_param(request)
    if reasoning is not None:
        params["reasoning"] = reasoning

    params.update(_sampling(request))
    params.update(request.passthrough)

    if request.tools:
        params["tools"] = [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": dict(tool.input_schema),
            }
            for tool in request.tools
        ]

    return params


def _sampling(request: Request) -> dict[str, Any]:
    if not request.params:
        return {}

    allowed = () if request.model in REASONING_MODELS else SAMPLING_PARAM_NAMES
    try:
        reject_unsupported(
            request.params,
            allowed,
            model=request.model,
            reason=(
                "Reasoning models do not take sampling parameters, and the Responses "
                "API has no stop_sequences."
                if request.model in REASONING_MODELS
                else "The Responses API has no stop_sequences."
            ),
        )
    except ValueError as exc:
        raise ProviderError(str(exc)) from exc
    return dict(request.params)


def _reasoning_param(request: Request) -> dict[str, str] | None:
    reasoning_capable = request.model in REASONING_MODELS

    if request.effort is not None and request.effort not in EFFORT_LEVELS:
        raise ProviderError(
            f"effort {request.effort!r} is not one of {sorted(EFFORT_LEVELS)} "
            f"(model {request.model!r})."
        )

    if not reasoning_capable:
        if request.thinking:
            raise ProviderError(
                f"model {request.model!r} takes no reasoning parameter; the variant sets "
                "thinking: true. Set thinking: false, or name a reasoning model."
            )
        if request.effort is not None:
            raise ProviderError(
                f"model {request.model!r} takes no reasoning parameter; the variant sets "
                f"effort={request.effort!r}. Remove it for this variant."
            )
        return None

    if not request.thinking:
        # Stated rather than omitted, matching the Anthropic provider: the
        # recorded configuration and the executed one must be the same thing.
        return {"effort": "none"}

    if request.effort is None:
        raise ProviderError(
            f"model {request.model!r} expresses thinking only as a reasoning effort, so "
            "thinking: true needs an explicit effort on the variant. This provider will "
            "not pick one for you -- it would change cost and latency invisibly."
        )
    return {"effort": request.effort}


def _tool_calls(response: Any) -> tuple[ToolCall, ...]:
    """Arguments arrive as a JSON string here, unlike Anthropic's dict.

    Malformed JSON is recorded as an empty argument set rather than crashing
    the run: the model did call the tool, and a scorer comparing arguments will
    fail it on the merits.
    """
    calls = []
    for item in getattr(response, "output", None) or []:
        if getattr(item, "type", None) != "function_call":
            continue
        try:
            arguments = json.loads(item.arguments or "{}")
        except (TypeError, ValueError):
            arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        calls.append(ToolCall(name=item.name, arguments=arguments))
    return tuple(calls)


def _to_completion(response: Any, request: Request, latency_ms: float) -> Completion:
    usage = response.usage
    input_details = getattr(usage, "input_tokens_details", None)
    output_details = getattr(usage, "output_tokens_details", None)
    served_by = getattr(response, "model", None) or request.model

    meta: dict[str, Any] = {
        "response_id": getattr(response, "id", None),
        "served_by_model": served_by,
        "reasoning_tokens": getattr(output_details, "reasoning_tokens", None) or 0,
    }
    if served_by != request.model:
        meta["model_substituted"] = True

    # A truncated answer scores like a wrong one, so record why it stopped.
    status = getattr(response, "status", None)
    incomplete = getattr(response, "incomplete_details", None)
    stop_reason = status
    if status == "incomplete" and incomplete is not None:
        stop_reason = f"incomplete:{getattr(incomplete, 'reason', None)}"

    return Completion(
        text=response.output_text,
        model=request.model,
        tokens_in=usage.input_tokens,
        tokens_out=usage.output_tokens,
        latency_ms=latency_ms,
        cache_read_tokens=getattr(input_details, "cached_tokens", None) or 0,
        cache_write_tokens=getattr(input_details, "cache_write_tokens", None) or 0,
        stop_reason=stop_reason,
        tool_calls=_tool_calls(response),
        meta=meta,
    )


def _build_client(api_key: str | None, timeout: float) -> Any:
    try:
        import openai
    except ImportError as exc:
        raise ProviderError(
            "the openai SDK is not installed. It is an optional extra so the test suite "
            "never needs it: run `uv sync --extra openai`."
        ) from exc

    kwargs: dict[str, Any] = {"timeout": timeout, "max_retries": 0}
    if api_key is not None:
        kwargs["api_key"] = api_key

    try:
        # Unlike the Anthropic client this one already refuses to construct
        # without credentials, so the failure is only reworded, not relocated.
        return openai.OpenAI(**kwargs)
    except openai.OpenAIError as exc:
        raise ProviderError(
            f"no OpenAI credentials resolved: set OPENAI_API_KEY. ({exc})"
        ) from exc


def _as_provider_error(exc: Exception, request: Request) -> ProviderError:
    """Duck-typed on `status_code`, so it works against an injected stub too."""
    status = getattr(exc, "status_code", None)
    request_id = getattr(exc, "request_id", None)
    suffix = f" (request_id={request_id})" if request_id else ""
    where = f"{request.model!r}"

    if status == 401:
        return ProviderError(f"authentication failed for {where}: check OPENAI_API_KEY{suffix}")
    if status == 404:
        return ProviderError(f"model {where} was not found or is not available to this key{suffix}")
    if status == 429:
        return ProviderError(
            f"rate limited on {where}. Retries are deliberately disabled so backoff cannot "
            f"be measured as latency; re-run when the limit clears.{suffix}"
        )
    if status is not None and status >= 500:
        return ProviderError(f"server error {status} from {where}{suffix}: {exc}")
    if status is not None:
        return ProviderError(f"API error {status} from {where}{suffix}: {exc}")
    return ProviderError(f"call to {where} failed: {type(exc).__name__}: {exc}{suffix}")
