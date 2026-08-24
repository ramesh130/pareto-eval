"""Deciding whether a judge's scores may be reported as quality.

WHY THE GATE IS NOT A CONSTANT
------------------------------
The obvious gate is "kappa >= 0.6", from Landis & Koch (1977). It is a
convention about a different domain with no connection to the task being
judged, and it answers the wrong question. What matters is not whether a judge
clears an arbitrary bar but whether it agrees with your annotators about as
well as they agree with each other.

So the reference is measured, not borrowed: take the pairwise kappas among the
human raters, and score the judge against that distribution.

    z = (kappa_judge - mu_human) / sigma_human

    z < -1     below baseline    refuse to report
    |z| < 1    human-like        report
    z > 1      super-consistent  report, with the flag attached

The z is what DECIDES the verdict; it is not what gets reported. sigma is the
spread of three pairwise human kappas, because three raters make three pairs,
and more items never add pairs. So the direction survives a poor sigma and the
magnitude does not: on agreement-filtered annotations sigma collapsed to 0.005
and every judge read as dozens of deviations from an unreachable standard,
while on 50 items the same sigma inflates with sampling noise. The verdict is
printed; the number is recorded and shown only on request.

WHY HIGHER IS NOT SIMPLY BETTER
-------------------------------
The third state is the one everybody gets wrong. A judge agreeing with humans
MORE than humans agree with each other has not necessarily got better; it may
be flattening ambiguity those humans legitimately disagree about, collapsing
onto the majority reading and erasing valid minority ones. The literature does
not resolve which it is, so neither does this module. Super-consistency is
reported as its own outcome and a human decides what it means.

`|z| < 1` rather than the conventional 1.96: the goal is judges that behave
like a typical annotator, not judges that merely avoid being outliers.

THE DEGRADED PATH
-----------------
`sigma_human` is the spread of the pairwise human-human kappas, so it needs at
least three raters. With two there is exactly one pair, sigma is 0, and the
statistic does not exist. Rather than pretend, the gate falls back to the
absolute 0.6 floor and marks the result degraded -- a convention, clearly
labelled as one, not a measurement.

See CLAUDE.md non-negotiable #3 and docs/related-work.md.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from pathlib import Path
from typing import Any

from .correlation import CorrelationResult
from .kappa import cohens_kappa

# At least three raters, or there is no spread to measure a judge against.
MIN_RATERS_FOR_BASELINE = 3

# Within one standard deviation of the human mean. Deliberately stricter than
# the 1.96 of statistical significance -- see the module docstring.
HUMAN_LIKE_Z = 1.0

# Only used when a baseline cannot be measured, and always reported as degraded.
ABSOLUTE_FLOOR = 0.6


class Unset:
    """Sentinel for a decision the caller has not made."""

    def __repr__(self) -> str:  # pragma: no cover - presentation only
        return "<unset>"


UNSET = Unset()

# Kept at this layer only. `cohens_kappa()` still defaults to unweighted,
# because for a nominal pass/fail comparison that is simply correct and
# demanding a decision there would be noise. It is calibration that forces the
# question, since that is where a rubric's scale becomes an assumption about
# how far apart its labels are.
_WEIGHTS_REQUIRED = (
    "{fn}() needs an explicit weights= decision.\n"
    "  weights=None            nominal labels, e.g. pass/fail, where every\n"
    "                          disagreement is equally wrong\n"
    "  weights='linear'        ordered labels, distance counts proportionally\n"
    "  weights='quadratic'     ordered labels, distant disagreements punished\n"
    "                          harder and near misses forgiven more\n"
    "It has no default because it is a judgement about your rubric, not a\n"
    "technical detail, and it moves the answer: on real 3-rater ordinal data\n"
    "the same labels give a baseline of 0.410 unweighted, 0.477 linear and\n"
    "0.523 quadratic, with correspondingly different decision bands."
)


def _require_weights(weights: str | None | Unset, fn: str) -> str | None:
    if isinstance(weights, Unset):
        raise ValueError(_WEIGHTS_REQUIRED.format(fn=fn))
    return weights


class Verdict(Enum):
    """The outcome of calibration. Three-valued, plus the degraded pair."""

    BELOW_BASELINE = "below_baseline"
    HUMAN_LIKE = "human_like"
    SUPER_CONSISTENT = "super_consistent"
    # Reachable only on the degraded path, where a baseline cannot be measured
    # and all that can be said is which side of a convention the judge fell.
    BELOW_FLOOR = "below_floor"
    MEETS_FLOOR = "meets_floor"


REPORTABLE = frozenset({Verdict.HUMAN_LIKE, Verdict.SUPER_CONSISTENT, Verdict.MEETS_FLOOR})


@dataclass(frozen=True)
class HumanBaseline:
    """How well the human raters agreed with each other."""

    mean: float
    stdev: float
    n_raters: int
    n_pairs: int
    pairwise: Mapping[str, float]

    def __str__(self) -> str:  # pragma: no cover - presentation only
        return (
            f"human baseline kappa={self.mean:.3f} +/- {self.stdev:.3f} "
            f"({self.n_raters} raters, {self.n_pairs} pairs)"
        )


@dataclass(frozen=True)
class CalibrationResult:
    verdict: Verdict
    judge_kappa: float
    n_items: int
    degraded: bool
    reason: str
    baseline: HumanBaseline | None = None
    z: float | None = None
    per_human_kappa: Mapping[str, float] = None  # type: ignore[assignment]

    @property
    def may_report_quality(self) -> bool:
        """Whether the judge's scores may go on the quality axis at all."""
        return self.verdict in REPORTABLE

    def __str__(self) -> str:  # pragma: no cover - presentation only
        flag = " [DEGRADED]" if self.degraded else ""
        return f"{self.verdict.value}{flag} kappa={self.judge_kappa:.3f} n={self.n_items}"


def human_baseline(
    ratings: Mapping[str, Sequence[str]],
    *,
    weights: str | None | Unset = UNSET,
    categories: Sequence[str] | None = None,
) -> HumanBaseline:
    """Pairwise agreement among the human raters.

    Raises below three raters rather than returning a zero spread: one pair has
    no dispersion, and a z-score divided by it would be infinite or undefined
    while looking like an ordinary number.
    """
    weights = _require_weights(weights, "human_baseline")
    if len(ratings) < MIN_RATERS_FOR_BASELINE:
        raise ValueError(
            f"a human baseline needs at least {MIN_RATERS_FOR_BASELINE} raters, got "
            f"{len(ratings)} ({sorted(ratings)}). With two there is one pair and no "
            "spread to compare a judge against. Use calibrate(), which falls back to "
            "the absolute floor and says it is degraded."
        )

    pairwise = {
        f"{a}|{b}": cohens_kappa(
            ratings[a], ratings[b], weights=weights, categories=categories
        ).kappa
        for a, b in combinations(sorted(ratings), 2)
    }
    values = list(pairwise.values())
    return HumanBaseline(
        mean=statistics.fmean(values),
        # Population, not sample: these are all the pairs there are, not a
        # sample drawn from a larger set of pairs.
        stdev=statistics.pstdev(values),
        n_raters=len(ratings),
        n_pairs=len(values),
        pairwise=pairwise,
    )


def calibrate(
    judge: Sequence[str],
    humans: Mapping[str, Sequence[str]],
    *,
    weights: str | None | Unset = UNSET,
    categories: Sequence[str] | None = None,
) -> CalibrationResult:
    """Classify a judge against the humans who labelled the same items."""
    weights = _require_weights(weights, "calibrate")
    if not humans:
        raise ValueError("calibration needs at least one human rater's labels")

    per_human = {
        name: cohens_kappa(judge, labels, weights=weights, categories=categories).kappa
        for name, labels in sorted(humans.items())
    }
    judge_kappa = statistics.fmean(per_human.values())
    n_items = len(judge)

    if len(humans) < MIN_RATERS_FOR_BASELINE:
        return _degraded(
            judge_kappa,
            n_items,
            per_human,
            reason=(
                f"only {len(humans)} human rater(s); a baseline needs "
                f"{MIN_RATERS_FOR_BASELINE}. Fell back to the absolute {ABSOLUTE_FLOOR} "
                "floor, which is a convention rather than a measurement."
            ),
        )

    baseline = human_baseline(humans, weights=weights, categories=categories)

    if baseline.stdev == 0.0:
        # Every pair agreed identically. Real, and it makes z undefined -- the
        # same 0/0 shape kappa.py already handles explicitly rather than hides.
        return _degraded(
            judge_kappa,
            n_items,
            per_human,
            baseline=baseline,
            reason=(
                "the human raters agreed with each other identically, so the baseline "
                "has zero spread and a z-score cannot be computed. Fell back to the "
                f"absolute {ABSOLUTE_FLOOR} floor."
            ),
        )

    z = (judge_kappa - baseline.mean) / baseline.stdev
    if z > HUMAN_LIKE_Z:
        verdict = Verdict.SUPER_CONSISTENT
        reason = (
            "the judge agrees with the humans more than they agree with each other. "
            "That may be sharper judgement or it may be flattening ambiguity they "
            "legitimately disagree about; this is reported, not resolved."
        )
    elif z < -HUMAN_LIKE_Z:
        verdict = Verdict.BELOW_BASELINE
        reason = (
            "the judge agrees with the humans measurably less than they agree with "
            "each other. Its scores must not be reported as quality."
        )
    else:
        verdict = Verdict.HUMAN_LIKE
        reason = "the judge agrees about as well as a typical annotator does."

    return CalibrationResult(
        verdict=verdict,
        judge_kappa=judge_kappa,
        n_items=n_items,
        degraded=False,
        reason=reason,
        baseline=baseline,
        z=z,
        per_human_kappa=per_human,
    )


def _degraded(
    judge_kappa: float,
    n_items: int,
    per_human: Mapping[str, float],
    *,
    reason: str,
    baseline: HumanBaseline | None = None,
) -> CalibrationResult:
    meets = judge_kappa >= ABSOLUTE_FLOOR
    return CalibrationResult(
        verdict=Verdict.MEETS_FLOOR if meets else Verdict.BELOW_FLOOR,
        judge_kappa=judge_kappa,
        n_items=n_items,
        degraded=True,
        reason=reason,
        baseline=baseline,
        z=None,
        per_human_kappa=per_human,
    )


# --- persistence -------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationRecord:
    """A calibration, plus what it was measured on.

    The bindings are the point. A verdict says "this judge, on this rubric,
    against these raters". Storing the judge model and the label set it came
    from is what stops it being reused to license a judge on work it was never
    measured against.
    """

    result: CalibrationResult
    judge_model: str
    labelset: str
    labelset_hash: str
    weights: str | None
    judge_spend_usd: float = 0.0
    correlation: CorrelationResult | None = None
    judge_prompt: str = ""

    @property
    def verdict(self) -> Verdict:
        return self.result.verdict

    @property
    def may_report_quality(self) -> bool:
        """Both stages, not just the agreement one.

        A judge that fails the correlation screen never earned the right to be
        measured on agreement, so a kappa verdict computed anyway does not
        license anything.
        """
        if self.correlation is not None and not self.correlation.passed:
            return False
        return self.result.may_report_quality

    @property
    def reason(self) -> str:
        if self.correlation is not None and not self.correlation.passed:
            return f"screened out on correlation: {self.correlation.reason}"
        return self.result.reason

    def to_dict(self) -> dict[str, Any]:
        r = self.result
        return {
            "verdict": r.verdict.value,
            "may_report_quality": r.may_report_quality,
            "degraded": r.degraded,
            "reason": r.reason,
            "judge_kappa": r.judge_kappa,
            "z": r.z,
            "n_items": r.n_items,
            "per_human_kappa": dict(r.per_human_kappa or {}),
            "baseline": (
                None
                if r.baseline is None
                else {
                    "mean": r.baseline.mean,
                    "stdev": r.baseline.stdev,
                    "n_raters": r.baseline.n_raters,
                    "n_pairs": r.baseline.n_pairs,
                    "pairwise": dict(r.baseline.pairwise),
                }
            ),
            "correlation": (
                None
                if self.correlation is None
                else {
                    "mean_r": self.correlation.mean_r,
                    "per_human": dict(self.correlation.per_human),
                    "human_pairwise": dict(self.correlation.human_pairwise),
                    "human_mean_r": self.correlation.human_mean_r,
                    "z": self.correlation.z,
                    "degraded": self.correlation.degraded,
                    "absolute_threshold": self.correlation.absolute_threshold,
                    "passed": self.correlation.passed,
                    "reason": self.correlation.reason,
                }
            ),
            "gate_passed": self.may_report_quality,
            "judge_model": self.judge_model,
            "judge_prompt": self.judge_prompt,
            "labelset": self.labelset,
            "labelset_hash": self.labelset_hash,
            "weights": self.weights,
            "judge_spend_usd": self.judge_spend_usd,
        }


def save_calibration(record: CalibrationRecord, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(record.to_dict(), indent=2, ensure_ascii=False) + "\n", "utf-8"
    )


def load_calibration(path: str | Path) -> CalibrationRecord:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    base = raw.get("baseline")
    result = CalibrationResult(
        verdict=Verdict(raw["verdict"]),
        judge_kappa=raw["judge_kappa"],
        n_items=raw["n_items"],
        degraded=raw["degraded"],
        reason=raw["reason"],
        baseline=(
            None
            if base is None
            else HumanBaseline(
                mean=base["mean"],
                stdev=base["stdev"],
                n_raters=base["n_raters"],
                n_pairs=base["n_pairs"],
                pairwise=base["pairwise"],
            )
        ),
        z=raw.get("z"),
        per_human_kappa=raw.get("per_human_kappa", {}),
    )
    corr = raw.get("correlation")
    return CalibrationRecord(
        result=result,
        correlation=(
            None
            if corr is None
            else CorrelationResult(
                mean_r=corr["mean_r"],
                per_human=corr["per_human"],
                human_pairwise=corr.get("human_pairwise", {}),
                z=corr.get("z"),
                degraded=corr.get("degraded", False),
                absolute_threshold=corr.get("absolute_threshold", 0.80),
                passed=corr["passed"],
                reason=corr.get("reason", ""),
            )
        ),
        judge_model=raw["judge_model"],
        judge_prompt=raw.get("judge_prompt", ""),
        labelset=raw["labelset"],
        labelset_hash=raw["labelset_hash"],
        weights=raw.get("weights"),
        judge_spend_usd=raw.get("judge_spend_usd", 0.0),
    )
