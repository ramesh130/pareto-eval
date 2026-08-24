"""The correlation screen: cheap, necessary, and nowhere near sufficient.

WHY SCREEN ON CORRELATION AT ALL
--------------------------------
Judge's Verdict filters judges on Pearson r before looking at agreement, and
the interesting result is the attrition: of 54 models, 36 cleared correlation
and only 27 then cleared kappa. A quarter of the judges that track human scores
closely still do not AGREE with humans.

That gap is the whole argument. Correlation asks "do these move together?" --
a judge that scores everything one step low correlates perfectly and agrees
with nobody. Kappa asks "do these say the same thing, beyond what chance would
produce anyway?" Reporting correlation alone is how a judge gets called
validated when it has only been called consistent.

THE SCREEN IS RELATIVE, FOR THE SAME REASON THE GATE IS
-------------------------------------------------------
The obvious screen is Akoglu's "very strong" band, r >= 0.80, which is what
Judge's Verdict uses. We implemented that first and it immediately rejected a
judge correlating with the humans at 0.652 -- on data where the humans manage
only 0.537 with each other. Every annotator would have failed their own screen.

That is the same failure that made an absolute kappa gate untenable: a borrowed
constant cannot know what agreement is achievable on your data, and applied to
a lower ceiling it rejects judges that are fine by the only standard available.

So the screen asks the same question the gate does -- how does the judge compare
to how the humans compare to each other?

    z = (r_judge - mu_r) / sigma_r      over the pairwise human correlations

and fails a judge only at z < -1, meaningfully worse than a typical pair of
annotators. It is one-sided on purpose: a judge correlating MORE than the
humans is not a screening concern, and whether that is good is exactly the
question the kappa stage's super-consistent flag exists to raise.

Like the gate, this needs three raters -- sigma over the pairwise correlations
does not exist at two -- and falls back to the absolute 0.80 below that,
labelled degraded. See docs/decisions.md.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# Akoglu (2018), "very strong" correlation. A convention, used only when there
# are too few raters to measure a baseline, and reported as degraded when it is.
CORRELATION_THRESHOLD = 0.80

# Same as the kappa gate: sigma over the pairwise human correlations does not
# exist with fewer than three raters.
MIN_RATERS_FOR_BASELINE = 3

# Within one standard deviation of the human mean, matching the gate.
SCREEN_Z = 1.0


@dataclass(frozen=True)
class CorrelationResult:
    mean_r: float
    per_human: Mapping[str, float]
    human_pairwise: Mapping[str, float]
    passed: bool
    reason: str
    z: float | None = None
    degraded: bool = False
    absolute_threshold: float = CORRELATION_THRESHOLD

    @property
    def human_mean_r(self) -> float:
        """How well the humans correlate with each other -- the achievable ceiling."""
        return statistics.fmean(self.human_pairwise.values()) if self.human_pairwise else 0.0

    @property
    def human_stdev_r(self) -> float:
        """Population, not sample: these are all the pairs there are."""
        return statistics.pstdev(self.human_pairwise.values()) if self.human_pairwise else 0.0

    def __str__(self) -> str:  # pragma: no cover - presentation only
        state = "passed" if self.passed else "FAILED"
        degraded = " [DEGRADED]" if self.degraded else ""
        return f"r={self.mean_r:.3f} vs humans {self.human_mean_r:.3f}{degraded} ({state})"


def pearson_r(a: Sequence[float], b: Sequence[float]) -> float:
    """Pearson correlation. Raises rather than returning a misleading number.

    Undefined when either side has no variance -- a rater who gave every item
    the same score has no pattern to correlate with, and reporting 0.0 there
    would look like "no relationship" rather than "not a question that can be
    asked".
    """
    if len(a) != len(b):
        raise ValueError(f"correlation needs paired values: got {len(a)} and {len(b)}")
    if len(a) < 2:
        raise ValueError("correlation needs at least two items")

    mean_a, mean_b = statistics.fmean(a), statistics.fmean(b)
    dev_a = [x - mean_a for x in a]
    dev_b = [y - mean_b for y in b]
    denom = (sum(x * x for x in dev_a) ** 0.5) * (sum(y * y for y in dev_b) ** 0.5)
    if denom == 0.0:
        raise ValueError(
            "correlation is undefined: at least one rater gave every item the same "
            "score, so there is no variation to correlate."
        )
    return sum(x * y for x, y in zip(dev_a, dev_b, strict=True)) / denom


def correlation_screen(
    judge: Sequence[str],
    humans: Mapping[str, Sequence[str]],
    scores: Mapping[str, float],
    *,
    absolute_threshold: float = CORRELATION_THRESHOLD,
) -> CorrelationResult:
    """Screen the judge against how well the humans correlate with each other.

    `scores` maps each label to its numeric value; correlation is a question
    about numbers, and the label strings do not carry them.
    """
    if not humans:
        raise ValueError("a correlation screen needs at least one human rater")

    missing = sorted({label for labels in [judge, *humans.values()] for label in labels}
                     - set(scores))
    if missing:
        raise ValueError(f"label(s) {missing} have no numeric score in {sorted(scores)}")

    numeric = {name: [scores[label] for label in labels] for name, labels in humans.items()}
    judge_numeric = [scores[label] for label in judge]

    per_human = {name: pearson_r(judge_numeric, values) for name, values in numeric.items()}
    names = sorted(numeric)
    pairwise = {
        f"{a}|{b}": pearson_r(numeric[a], numeric[b])
        for i, a in enumerate(names)
        for b in names[i + 1 :]
    }

    mean_r = statistics.fmean(per_human.values())
    common = {
        "mean_r": mean_r,
        "per_human": per_human,
        "human_pairwise": pairwise,
        "absolute_threshold": absolute_threshold,
    }

    baseline_mean = statistics.fmean(pairwise.values()) if pairwise else 0.0
    baseline_stdev = statistics.pstdev(pairwise.values()) if pairwise else 0.0

    if len(humans) < MIN_RATERS_FOR_BASELINE or baseline_stdev == 0.0:
        why = (
            f"only {len(humans)} rater(s)"
            if len(humans) < MIN_RATERS_FOR_BASELINE
            else "the human correlations have zero spread"
        )
        passed = mean_r >= absolute_threshold
        return CorrelationResult(
            **common,
            passed=passed,
            degraded=True,
            z=None,
            reason=(
                f"{why}, so there is no baseline to screen against. Fell back to the "
                f"absolute {absolute_threshold} convention, which is not a measurement: "
                f"the judge's r is {mean_r:.3f}."
            ),
        )

    z = (mean_r - baseline_mean) / baseline_stdev
    passed = z >= -SCREEN_Z
    return CorrelationResult(
        **common,
        passed=passed,
        degraded=False,
        z=z,
        reason=(
            f"the judge correlates with the humans at {mean_r:.3f}; they correlate with "
            f"each other at {baseline_mean:.3f} +/- {baseline_stdev:.3f}. "
            + (
                # One-sided: passing means "not meaningfully worse", which
                # includes correlating MORE than the humans do. Calling that
                # "within the range" would be wrong, and calling it good would
                # pre-empt the super-consistent flag at step two.
                "That is not meaningfully worse than a typical pair of annotators."
                if passed
                else "That is meaningfully worse than a typical pair of annotators, so "
                "agreement is not worth measuring."
            )
        ),
    )
