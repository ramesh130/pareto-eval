"""The Anthropic provider -- the only part of the harness that spends money.

WHAT IS MEASURED, AND WHAT IS NOT
---------------------------------
Only the API call is timed, via `measured()` from the seam, so the number on
the latency axis is the model's and not ours.

Retries are OFF (`max_retries=0`). The SDK retries 429s and 5xx with
exponential backoff by default, and that backoff *sleeps inside the call* --
it would land in the measured latency and inflate p95 for a reason that has
nothing to do with the model. A failed call becomes a loud failure that aborts
the run instead of a slow success that quietly poisons the tail.

Server-side fallbacks are OFF for the same class of reason, and this one
matters more: a fallback silently answers with a different model than the
variant names. The run would attribute model B's quality, cost and latency to
model A, and nothing downstream could tell. For an application that is
resilience; for a measurement instrument it is fabrication.

Prompt caching is OFF in M1. A shared system prompt across tasks would make
cost depend on task order and on the wall-clock gap between calls -- a
reproducibility hazard in a tool whose entire output is numbers. The cache
counters are still read and recorded, so enabling it later re-prices cleanly.

WHY THE SDK IS IMPORTED LAZILY
------------------------------
`anthropic` is an optional extra and CI runs `uv sync --locked` without it.
Importing at module scope would break every test on a machine that never
intends to make a call. The import happens when a live client is actually
constructed, and tests inject a stub client instead.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..params import reject_unsupported
from ..types import ToolCall
from .base import Completion, ProviderError, Request, measured

# Model capability facts, checked against the API docs on 2026-08-19.
#
# These exist so an unsupported knob fails before the call with a message that
# names the model and the knob, rather than as a 400 from the wire. A stale
# entry here surfaces as a loud API error, never as a wrong number -- which is
# why this is a short table and not a versioned one like prices.
_ALL_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
_NO_XHIGH = frozenset({"low", "medium", "high", "max"})

EFFORT_SUPPORT: Mapping[str, frozenset[str]] = {
    "claude-fable-5": _ALL_EFFORTS,
    "claude-opus-5": _ALL_EFFORTS,
    "claude-opus-4-8": _ALL_EFFORTS,
    "claude-opus-4-7": _ALL_EFFORTS,
    "claude-sonnet-5": _ALL_EFFORTS,
    "claude-opus-4-6": _NO_XHIGH,
    "claude-sonnet-4-6": _NO_XHIGH,
    "claude-haiku-4-5": frozenset(),
}

# Models taking `thinking: {"type": "adaptive"}`. Everything else predates
# adaptive thinking and would need the deprecated `budget_tokens`, which this
# provider deliberately does not emit -- see _thinking_param.
ADAPTIVE_THINKING = frozenset(EFFORT_SUPPORT) - {"claude-haiku-4-5"}

# Thinking cannot be switched off on these; `{"type": "disabled"}` is a 400.
THINKING_ALWAYS_ON = frozenset({"claude-fable-5"})

# Disabling thinking is rejected above this effort on models that allow
# disabling at all.
_NO_DISABLE_ABOVE = frozenset({"xhigh", "max"})

# Sampling parameters were REMOVED on the current generation -- Fable 5,
# Opus 5, Opus 4.8/4.7 and Sonnet 5 return a 400 for temperature, top_p and
# top_k. Only 4.6 and older still accept them. Checked against the API docs on
# 2026-08-19; a stale entry here surfaces as a loud 400, never a wrong number.
SAMPLING_MODELS = frozenset({"claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5"})
SAMPLING_PARAM_NAMES = ("temperature", "top_p", "top_k")

# Anthropic's temperature tops out at 1.0, unlike OpenAI's 2.0.
MAX_TEMPERATURE = 1.0

# Above this the SDK wants streaming to avoid HTTP timeouts. Streaming is not
# implemented here, so the limit is stated rather than discovered.
MAX_NONSTREAMING_TOKENS = 16_000

DEFAULT_TIMEOUT_S = 600.0


class AnthropicProvider:
    """Live calls to the Anthropic Messages API.

    `client` exists for tests: injecting a stub keeps the whole suite free of
    the SDK, an API key, and the network.
    """

    name = "anthropic"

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
                response = self._client.messages.create(**params)
            except Exception as exc:  # noqa: BLE001 - re-raised as ProviderError below
                raise _as_provider_error(exc, request) from exc

        return _to_completion(response, request, elapsed[0])


def build_params(request: Request) -> dict[str, Any]:
    """Translate a `Request` into Messages API parameters.

    Every unsupported combination raises here, before the call, naming the
    variant knob that caused it.
    """
    if request.max_tokens > MAX_NONSTREAMING_TOKENS:
        raise ProviderError(
            f"max_tokens {request.max_tokens} exceeds {MAX_NONSTREAMING_TOKENS}; the SDK "
            "needs streaming above that and this provider does not stream yet."
        )

    params: dict[str, Any] = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        "system": request.system,
        "messages": [{"role": "user", "content": request.user}],
    }

    effort = _effort_param(request)
    if effort is not None:
        # effort lives inside output_config, never at the top level.
        params["output_config"] = {"effort": effort}

    thinking = _thinking_param(request)
    if thinking is not None:
        params["thinking"] = thinking

    params.update(_sampling(request))
    params.update(request.passthrough)

    if request.tools:
        params["tools"] = [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": dict(tool.input_schema),
            }
            for tool in request.tools
        ]

    return params


def _sampling(request: Request) -> dict[str, Any]:
    if not request.params:
        return {}

    allowed = SAMPLING_PARAM_NAMES + ("stop_sequences",) if request.model in SAMPLING_MODELS \
        else ("stop_sequences",)
    try:
        reject_unsupported(
            request.params,
            allowed,
            model=request.model,
            reason=(
                "Sampling parameters were removed on this generation of models and "
                "return a 400."
            ),
        )
    except ValueError as exc:
        raise ProviderError(str(exc)) from exc

    temperature = request.params.get("temperature")
    if temperature is not None and temperature > MAX_TEMPERATURE:
        raise ProviderError(
            f"temperature {temperature} exceeds Anthropic's maximum of {MAX_TEMPERATURE} "
            f"(model {request.model!r})."
        )
    return dict(request.params)


def _effort_param(request: Request) -> str | None:
    if request.effort is None:
        return None

    supported = EFFORT_SUPPORT.get(request.model)
    if supported is None:
        raise ProviderError(
            f"model {request.model!r} is not in this provider's capability table, so "
            f"effort {request.effort!r} cannot be validated. Known models: "
            f"{sorted(EFFORT_SUPPORT)}."
        )
    if not supported:
        raise ProviderError(
            f"model {request.model!r} does not accept an effort level; the variant sets "
            f"effort={request.effort!r}. Remove it for this variant."
        )
    if request.effort not in supported:
        raise ProviderError(
            f"model {request.model!r} does not accept effort {request.effort!r}; "
            f"it supports {sorted(supported)}."
        )
    return request.effort


def _thinking_param(request: Request) -> dict[str, str] | None:
    """Thinking is always stated explicitly, never left to the default.

    On current models omitting `thinking` runs adaptive thinking anyway, so a
    variant declaring `thinking: false` and sending nothing would measure a
    thinking run while the suite claimed otherwise. Sending the disable
    explicitly keeps the recorded configuration and the executed one identical.
    """
    adaptive = request.model in ADAPTIVE_THINKING

    if request.thinking:
        if not adaptive:
            raise ProviderError(
                f"model {request.model!r} predates adaptive thinking; the variant sets "
                "thinking: true. This provider will not emit the deprecated "
                "budget_tokens form -- set thinking: false for this variant, or name a "
                "model that supports adaptive thinking."
            )
        return {"type": "adaptive"}

    if not adaptive:
        return None

    if request.model in THINKING_ALWAYS_ON:
        raise ProviderError(
            f"thinking cannot be disabled on {request.model!r}; the variant sets "
            "thinking: false, which the API rejects. Set thinking: true."
        )
    if request.effort in _NO_DISABLE_ABOVE:
        raise ProviderError(
            f"thinking cannot be disabled at effort {request.effort!r} on "
            f"{request.model!r}. Either raise thinking to true or lower the effort."
        )
    return {"type": "disabled"}


def _to_completion(response: Any, request: Request, latency_ms: float) -> Completion:
    # Thinking blocks are reasoning, not the answer; scoring must never see
    # them. Only text blocks are joined.
    text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )

    tool_calls = tuple(
        ToolCall(name=block.name, arguments=dict(block.input or {}))
        for block in response.content
        if getattr(block, "type", None) == "tool_use"
    )

    usage = response.usage
    served_by = getattr(response, "model", None) or request.model

    meta: dict[str, Any] = {
        "request_id": getattr(response, "_request_id", None),
        "served_by_model": served_by,
    }
    # Fallbacks are off, so a different model answering means something the
    # run needs to say out loud rather than average into a number.
    if served_by != request.model:
        meta["model_substituted"] = True

    stop_details = getattr(response, "stop_details", None)
    if stop_details is not None:
        meta["stop_category"] = getattr(stop_details, "category", None)

    return Completion(
        text=text,
        model=request.model,
        tokens_in=usage.input_tokens,
        tokens_out=usage.output_tokens,
        latency_ms=latency_ms,
        cache_read_tokens=getattr(usage, "cache_read_input_tokens", None) or 0,
        cache_write_tokens=getattr(usage, "cache_creation_input_tokens", None) or 0,
        stop_reason=getattr(response, "stop_reason", None),
        tool_calls=tool_calls,
        meta=meta,
    )


def _build_client(api_key: str | None, timeout: float) -> Any:
    try:
        import anthropic
    except ImportError as exc:
        raise ProviderError(
            "the anthropic SDK is not installed. It is an optional extra so the test "
            "suite never needs it: run `uv sync --extra anthropic`."
        ) from exc

    kwargs: dict[str, Any] = {
        "timeout": timeout,
        # See the module docstring: retry backoff would be measured as latency.
        "max_retries": 0,
    }
    if api_key is not None:
        kwargs["api_key"] = api_key
    client = anthropic.Anthropic(**kwargs)

    # Resolved eagerly. Without this the SDK raises a bare TypeError from deep
    # inside header construction on the first task of the first variant, which
    # reads like a bug in the harness rather than a missing key. The SDK fills
    # these in from an env var, an `ant auth login` profile, or federation, so
    # all three being empty means there really is nothing to authenticate with.
    if not (client.api_key or client.auth_token or client.credentials):
        raise ProviderError(
            "no Anthropic credentials resolved: set ANTHROPIC_API_KEY or "
            "ANTHROPIC_AUTH_TOKEN, or run `ant auth login`. Checked when the provider is "
            "built so a run fails before it starts rather than on its first task."
        )
    return client


def _as_provider_error(exc: Exception, request: Request) -> ProviderError:
    """Map an SDK failure onto a message that says what to do about it.

    Duck-typed on `status_code` rather than on the SDK's exception classes, so
    error handling works identically against an injected stub.
    """
    status = getattr(exc, "status_code", None)
    request_id = getattr(exc, "request_id", None)
    if status is None and isinstance(exc, TypeError) and "authentication" in str(exc).lower():
        return ProviderError(
            f"no Anthropic credentials resolved when calling {request.model!r}: set "
            "ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN, or run `ant auth login`."
        )
    suffix = f" (request_id={request_id})" if request_id else ""
    where = f"{request.model!r}"

    if status == 401:
        return ProviderError(f"authentication failed for {where}: check ANTHROPIC_API_KEY{suffix}")
    if status == 404:
        return ProviderError(
            f"model {where} was not found. Model ids are exact and undated, e.g. "
            f"'claude-haiku-4-5', not 'claude-haiku-4-5-20251001'.{suffix}"
        )
    if status == 429:
        return ProviderError(
            f"rate limited on {where}. Retries are deliberately disabled so backoff "
            f"cannot be measured as latency; re-run when the limit clears.{suffix}"
        )
    if status is not None and status >= 500:
        return ProviderError(f"server error {status} from {where}{suffix}: {exc}")
    if status is not None:
        return ProviderError(f"API error {status} from {where}{suffix}: {exc}")
    return ProviderError(f"call to {where} failed: {type(exc).__name__}: {exc}{suffix}")
