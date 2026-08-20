"""Model parameters a variant may set.

WHY A DECLARED VOCABULARY AND NOT A PASSTHROUGH BAG
---------------------------------------------------
People really do set temperature and top_p rather than living on defaults, and
a harness that cannot express that measures something nobody runs. But a bag of
arbitrary keys posted straight to the API fights the rule the rest of this
project is built on: everything checkable is checked before anything is spent.

So parameters are declared here with their types and bounds, validated when the
suite loads, and validated again by the provider against the specific model --
because whether a model accepts a parameter is a fact about the model, not
about the parameter. Anything genuinely new goes in `passthrough:`, which is
opt-in, recorded in the run manifest, and explicitly not checked by us.

WHY DETERMINISM IS TRACKED HERE
-------------------------------
Sampling parameters make a run non-reproducible: the same variant on the same
suite gives a different frontier next time. That is a legitimate thing to
measure -- it is what production does -- but it is not something a reader
should have to infer from a config file, so `is_nondeterministic` drives a flag
that follows the numbers into the report.

Neither vendor SDK exposes a `seed`, so this cannot be mitigated away.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParamSpec:
    name: str
    kind: type | tuple[type, ...]
    summary: str
    minimum: float | None = None
    maximum: float | None = None

    def check(self, value: Any) -> None:
        if isinstance(value, bool) or not isinstance(value, self.kind):
            wanted = getattr(self.kind, "__name__", str(self.kind))
            raise ValueError(
                f"param {self.name!r} must be {wanted}, got {value!r}"
            )
        if self.minimum is not None and value < self.minimum:
            raise ValueError(f"param {self.name!r} must be >= {self.minimum}, got {value}")
        if self.maximum is not None and value > self.maximum:
            raise ValueError(f"param {self.name!r} must be <= {self.maximum}, got {value}")


# Bounds here are the widest any supported vendor allows; each provider narrows
# them for its own API and for the specific model.
PARAM_SPECS: Mapping[str, ParamSpec] = {
    "temperature": ParamSpec(
        "temperature", (int, float), "sampling temperature", minimum=0.0, maximum=2.0
    ),
    "top_p": ParamSpec("top_p", (int, float), "nucleus sampling", minimum=0.0, maximum=1.0),
    "top_k": ParamSpec("top_k", int, "top-k sampling", minimum=1),
    "stop_sequences": ParamSpec("stop_sequences", list, "strings that end generation"),
}

# The parameters that make a run non-reproducible.
SAMPLING_PARAMS = frozenset({"temperature", "top_p", "top_k"})


def known_params() -> list[str]:
    return sorted(PARAM_SPECS)


def validate_params(params: Mapping[str, Any], where: str) -> dict[str, Any]:
    """Check names, types and bounds. Model support is the provider's job."""
    if not isinstance(params, Mapping):
        raise ValueError(f"{where}: 'params' must be a mapping, got {type(params).__name__}")

    unknown = sorted(set(params) - set(PARAM_SPECS))
    if unknown:
        raise ValueError(
            f"{where}: unknown param(s) {unknown}. Known params: {known_params()}. "
            "A genuinely new vendor parameter goes in 'passthrough:', which this "
            "harness does not check."
        )

    for name, value in params.items():
        try:
            PARAM_SPECS[name].check(value)
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from exc

    if "stop_sequences" in params:
        bad = [s for s in params["stop_sequences"] if not isinstance(s, str) or not s]
        if bad:
            raise ValueError(f"{where}: 'stop_sequences' must be non-empty strings, got {bad}")

    return dict(params)


def is_nondeterministic(params: Mapping[str, Any]) -> bool:
    """True when these parameters make repeated runs disagree.

    Temperature 0 is treated as deterministic, which is the intent rather than
    a guarantee -- providers do not promise bit-identical output even there.
    A variant that sets nothing is deterministic by this test because it is
    using whatever the vendor defaults to, which is what the manifest records.
    """
    if params.get("temperature", 0) > 0:
        return True
    if "top_p" in params and params["top_p"] < 1.0:
        return True
    return "top_k" in params


def describe(params: Mapping[str, Any]) -> str:
    """A short, stable rendering for manifests and reports."""
    return ", ".join(f"{k}={params[k]!r}" for k in sorted(params)) or "vendor defaults"


def reject_unsupported(
    params: Mapping[str, Any],
    supported: Sequence[str],
    *,
    model: str,
    reason: str = "",
) -> None:
    """Refuse a parameter this model does not take, before the call is made."""
    unsupported = sorted(set(params) - set(supported))
    if unsupported:
        detail = f" {reason}" if reason else ""
        raise ValueError(
            f"model {model!r} does not accept param(s) {unsupported}.{detail} "
            f"It accepts {sorted(supported)}."
        )
