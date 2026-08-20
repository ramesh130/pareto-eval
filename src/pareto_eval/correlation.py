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

THE THRESHOLD IS A CONVENTION, AND IS LABELLED ONE
--------------------------------------------------
0.80 is Akoglu's "very strong" band, borrowed exactly as Landis & Koch's 0.6
was borrowed for kappa -- and this project rejected that constant as the gate
for good reasons, which apply here too. So the screen is not the verdict. It
eliminates judges that cannot even track the humans, and the verdict remains
the z-score against a measured human baseline. A judge passing this screen has
been told nothing except that it is worth measuring properly.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# Akoglu (2018), "very strong" correlation. A convention, not a measurement.
CORRELATION_THRESHOLD = 0.80


@dataclass(frozen=True)
class CorrelationResult:
    mean_r: float
    per_human: Mapping[str, float]
    human_pairwise: Mapping[str, float]
    threshold: float
    passed: bool

    @property
    def human_mean_r(self) -> float:
        """How well the humans correlate with each other -- the achievable ceiling."""
        return statistics.fmean(self.human_pairwise.values()) if self.human_pairwise else 0.0

    @property
    def threshold_exceeds_humans(self) -> bool:
        """True when the screen demands more of the judge than the humans manage.

        A borrowed constant applied to data whose achievable ceiling is lower
        rejects judges that are, by the only available standard, fine. This is
        the same failure that made an absolute kappa gate untenable, so it is
        surfaced rather than left to be discovered.
        """
        return self.threshold > self.human_mean_r

    def __str__(self) -> str:  # pragma: no cover - presentation only
        verdict = "passed" if self.passed else "FAILED"
        return f"r={self.mean_r:.3f} vs threshold {self.threshold} ({verdict})"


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
    threshold: float = CORRELATION_THRESHOLD,
) -> CorrelationResult:
    """Correlate the judge against each human, and the humans against each other.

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
    return CorrelationResult(
        mean_r=mean_r,
        per_human=per_human,
        human_pairwise=pairwise,
        threshold=threshold,
        passed=mean_r >= threshold,
    )
