"""The CI gate: what a frontier comparison is allowed to block a merge over.

WHY THIS IS MOSTLY REFUSALS
---------------------------
Failing a build is a strong action. A gate that fires on an artefact is worse
than no gate, because it teaches people to ignore it — and every rule here
exists because we measured something that would otherwise make it fire wrongly.

So the gate does two jobs and is careful about both:

    1. Refuse to COMPARE two runs that are not comparable.
    2. Refuse to ACT on a difference this instrument cannot support.

The second is the unusual one. A domination can be real arithmetic and still be
an artefact of how the run was executed, and the honest response is to report it
and decline to block. `set_aside` records every such case with its reason, so a
gate that can act on nothing says so rather than passing quietly.

WHAT STILL BLOCKS
-----------------
A candidate beaten outright on axes the instrument can support. That is the
distinction the whole project exists for: dominated is a failure, a trade-off
is a decision for a human.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .pareto import dominates
from .pricing import provider_for_model
from .types import DEFAULT_AXES, LATENCY_P95_MS, QUALITY, Axis, OperatingPoint

BASELINE_VERSION = 1


@dataclass(frozen=True)
class Baseline:
    """A committed frontier, with enough provenance to refuse a bad comparison."""

    name: str
    points: tuple[OperatingPoint, ...]
    provenance: Mapping[str, Any]
    created_at: str = ""

    @property
    def by_id(self) -> dict[str, OperatingPoint]:
        return {p.variant_id: p for p in self.points}


@dataclass(frozen=True)
class Domination:
    """One baseline point beating one candidate point."""

    candidate: str
    beaten_by: str
    better_on: tuple[str, ...]
    equal_on: tuple[str, ...]
    set_aside: str | None = None

    @property
    def blocks(self) -> bool:
        return self.set_aside is None

    def describe(self) -> str:
        axes = ", ".join(self.better_on)
        line = f"`{self.candidate}` is beaten by baseline `{self.beaten_by}` — better on {axes}"
        if self.equal_on:
            line += f", equal on {', '.join(self.equal_on)}"
        return line


@dataclass(frozen=True)
class GateResult:
    blocked: tuple[Domination, ...]
    set_aside: tuple[Domination, ...]
    improved: tuple[str, ...]
    unchanged: tuple[str, ...]
    new_variants: tuple[str, ...]
    missing_variants: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.blocked

    @property
    def acted_on_nothing(self) -> bool:
        """Dominations existed and every one was set aside.

        Not a success. The gate looked, found something, and could not stand
        behind it -- which a reader needs to be told rather than left to infer
        from a green tick.
        """
        return not self.blocked and bool(self.set_aside)


class NotComparable(ValueError):
    """The two runs cannot be compared at all, so no verdict is possible."""


def gate(
    candidate: Sequence[OperatingPoint],
    baseline: Baseline,
    *,
    axes: Sequence[Axis] = DEFAULT_AXES,
) -> GateResult:
    """Compare a candidate frontier against a committed baseline."""
    if not candidate:
        raise NotComparable("the candidate run has no operating points to compare")

    base_ids = set(baseline.by_id)
    cand_ids = {p.variant_id for p in candidate}

    dominations: list[Domination] = []
    for point in candidate:
        for beater in baseline.points:
            if not dominates(beater, point, axes):
                continue
            better = tuple(ax.name for ax in axes if ax.better(beater.get(ax), point.get(ax)))
            equal = tuple(ax.name for ax in axes if beater.get(ax) == point.get(ax))
            dominations.append(
                Domination(
                    candidate=point.variant_id,
                    beaten_by=beater.variant_id,
                    better_on=better,
                    equal_on=equal,
                    set_aside=_set_aside_reason(better, point, beater),
                )
            )

    improved = tuple(
        sorted(
            p.variant_id
            for p in candidate
            if p.variant_id in base_ids
            and dominates(p, baseline.by_id[p.variant_id], axes)
        )
    )
    return GateResult(
        blocked=tuple(d for d in dominations if d.blocks),
        set_aside=tuple(d for d in dominations if not d.blocks),
        improved=improved,
        unchanged=tuple(
            sorted(
                p.variant_id
                for p in candidate
                if p.variant_id in base_ids
                and p.values == baseline.by_id[p.variant_id].values
            )
        ),
        new_variants=tuple(sorted(cand_ids - base_ids)),
        missing_variants=tuple(sorted(base_ids - cand_ids)),
    )


def _set_aside_reason(
    better_on: Sequence[str], candidate: OperatingPoint, beater: OperatingPoint
) -> str | None:
    """Why this domination must not fail a build, or None if it may.

    Each rule is a measurement, not a caution. See ROADMAP "Parked".
    """
    if tuple(better_on) == (LATENCY_P95_MS.name,):
        return (
            "it rests only on latency, and execution order biases that axis — "
            "reversing variant order flipped which point was called dominated, "
            "first slot 1396ms against 944ms pooled over three runs"
        )

    shifting = [
        p.variant_id for p in (candidate, beater) if p.meta.get("nondeterministic")
    ]
    if shifting:
        return (
            f"{', '.join(shifting)} sample non-deterministically, so this compares one "
            "draw against another rather than two configurations"
        )

    if QUALITY.name in better_on:
        conflicted = sorted(
            {p.variant_id for p in (candidate, beater) if _judge_shares_vendor(p)}
        )
        if conflicted:
            return (
                f"the quality difference may be the judge's rather than the variants' — "
                f"it shares a vendor with {', '.join(conflicted)}, and calibration cannot "
                "detect self-preference because calibrating never exercises it"
            )
    return None


def _judge_shares_vendor(point: OperatingPoint) -> bool:
    judge, model = point.meta.get("judged_by"), point.meta.get("model")
    if not judge or not model:
        return False
    try:
        return provider_for_model(judge) == provider_for_model(model)
    except ValueError:
        # An unpriced model cannot be routed, so no conflict can be shown.
        return False


# --- baselines on disk -------------------------------------------------------


def save_baseline(
    path: str | Path,
    name: str,
    points: Sequence[OperatingPoint],
    provenance: Mapping[str, Any],
    created_at: str = "",
) -> None:
    payload = {
        "version": BASELINE_VERSION,
        "name": name,
        "created_at": created_at,
        "provenance": dict(provenance),
        "points": [
            {
                "variant_id": p.variant_id,
                "values": dict(p.values),
                "n_tasks": p.n_tasks,
                "meta": dict(p.meta),
            }
            for p in points
        ],
    }
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", "utf-8")


def load_baseline(path: str | Path) -> Baseline:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    version = raw.get("version")
    if version != BASELINE_VERSION:
        raise ValueError(
            f"{path}: baseline format version {version!r}, expected {BASELINE_VERSION}. "
            "Regenerate it with `pareto-eval baseline`."
        )
    return Baseline(
        name=raw["name"],
        points=tuple(
            OperatingPoint(
                variant_id=p["variant_id"],
                values=p["values"],
                n_tasks=p.get("n_tasks", 0),
                meta=p.get("meta", {}),
            )
            for p in raw["points"]
        ),
        provenance=raw.get("provenance", {}),
        created_at=raw.get("created_at", ""),
    )


# --- comparability -----------------------------------------------------------


def provenance_of(
    manifest: Mapping[str, Any], points: Sequence[OperatingPoint]
) -> dict[str, Any]:
    """The facts two runs must share before their frontiers mean the same thing."""
    judged = sorted({p.meta["judged_by"] for p in points if p.meta.get("judged_by")})
    prompts = sorted({p.meta.get("judge_prompt", "") for p in points if p.meta.get("judged_by")})
    labelsets = sorted(
        {p.meta["judge_labelset"] for p in points if p.meta.get("judge_labelset")}
    )
    return {
        "suite": (manifest.get("suite") or {}).get("fingerprint"),
        "prices": {
            t["provider"]: t["as_of"] for t in manifest.get("price_tables", []) if "provider" in t
        },
        "judges": judged,
        "judge_prompts": [p for p in prompts if p],
        "judge_labelsets": labelsets,
    }


def assert_comparable(baseline: Baseline, candidate: Mapping[str, Any]) -> None:
    """Refuse a comparison whose two sides were not measured the same way.

    Every one of these would present as a quality or cost movement that no
    change to the system under test caused. A warning would be read exactly
    when it matters least, so this raises -- the same argument as
    `uv sync --locked` failing on a stale lockfile.
    """
    base = baseline.provenance

    _same(base, candidate, "suite", "Suites are versioned data and carry a content hash "
          "over their tasks and prompts; two frontiers from different suites are not "
          "comparable, and the hash is what catches the version nobody bumped.")
    _same(base, candidate, "judges", "Judge choice moves the quality axis, so a swap "
          "presents as a regression or masks one.")
    _same(base, candidate, "judge_prompts", "The grading instrument's wording changed, "
          "so every judgement shifted with it.")
    _same(base, candidate, "judge_labelsets", "The judge was calibrated against a "
          "different kind of work, so its licence to score does not carry across.")

    base_prices, cand_prices = base.get("prices") or {}, candidate.get("prices") or {}
    if base_prices != cand_prices:
        raise NotComparable(
            f"the cost axis was priced at different rates: baseline {base_prices}, "
            f"candidate {cand_prices}. Cost is only comparable at like rates — a price "
            "change alone moves a frontier."
        )


def _same(base: Mapping[str, Any], candidate: Mapping[str, Any], key: str, why: str) -> None:
    a, b = base.get(key), candidate.get(key)
    if a != b:
        raise NotComparable(f"{key} differs: baseline {a!r}, candidate {b!r}. {why}")
