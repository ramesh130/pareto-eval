"""Judge calibration via Cohen's kappa.

WHY THIS FILE EXISTS
--------------------
Most agent evaluations use an LLM as the judge and then report the resulting
scores as if they were ground truth. They are not. An uncalibrated judge is an
unvalidated instrument, and every number downstream of it inherits its bias.

Cohen's kappa measures agreement between two raters -- here, the LLM judge and
a human -- CORRECTED FOR AGREEMENT BY CHANCE. That correction is the whole
point. On a task where 90% of outputs are "pass", a judge that blindly answers
"pass" every time achieves 90% raw agreement and a kappa near zero, which
correctly identifies it as worthless.

Reporting kappa alongside eval results is the difference between "the judge
said 87%" and "the judge said 87%, and the judge agrees with me at kappa 0.71,
so 87% means something."

Interpretation (Landis & Koch, 1977) -- conventional, not authoritative:
    < 0.00  poor          0.41-0.60  moderate
    0.00-0.20  slight     0.61-0.80  substantial
    0.21-0.40  fair       0.81-1.00  almost perfect

These bands are a fallback, not the gate. A constant borrowed from a 1977
paper about a different domain has no connection to the task being judged, so
M2 classifies a judge against a human-human baseline measured from our own
labels instead -- below-baseline, human-like, or super-consistent. The 0.6
floor applies only when there are too few raters to measure a baseline, and is
labelled degraded when it does. See CLAUDE.md non-negotiable #3 and
docs/related-work.md.

Higher is therefore not automatically better: a judge agreeing with humans more
than they agree with each other may be flattening ambiguity they legitimately
disagree about. `interpret()` below reports a band, not a verdict.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class KappaResult:
    kappa: float
    observed_agreement: float
    expected_agreement: float
    n: int
    interpretation: str

    def __str__(self) -> str:  # pragma: no cover - presentation only
        return (
            f"kappa={self.kappa:.3f} ({self.interpretation}) "
            f"observed={self.observed_agreement:.3f} "
            f"expected={self.expected_agreement:.3f} n={self.n}"
        )


def interpret(kappa: float) -> str:
    if kappa < 0.0:
        return "poor"
    if kappa <= 0.20:
        return "slight"
    if kappa <= 0.40:
        return "fair"
    if kappa <= 0.60:
        return "moderate"
    if kappa <= 0.80:
        return "substantial"
    return "almost perfect"


def cohens_kappa(rater_a: Sequence[str], rater_b: Sequence[str]) -> KappaResult:
    """Cohen's kappa for two raters over the same items.

    Labels are compared as-is, so they must use the same vocabulary on both
    sides. Nominal categories only -- this is unweighted kappa, so it treats
    every disagreement as equally wrong. For ordered labels (e.g. 1-5 ratings)
    where "off by one" should count less than "off by four", weighted kappa is
    the right tool and is not implemented here.

    Raises ValueError on length mismatch or empty input rather than returning a
    misleading number.
    """
    if len(rater_a) != len(rater_b):
        raise ValueError(
            f"raters must label the same items: got {len(rater_a)} and {len(rater_b)}"
        )
    n = len(rater_a)
    if n == 0:
        raise ValueError("cohens_kappa() needs at least one labelled item")

    # strict=True is safe: lengths are validated above, and it keeps that
    # invariant enforced at the point of use rather than only at the guard.
    observed = sum(1 for a, b in zip(rater_a, rater_b, strict=True) if a == b) / n

    count_a, count_b = Counter(rater_a), Counter(rater_b)
    expected = sum(
        (count_a[label] / n) * (count_b[label] / n)
        for label in set(count_a) | set(count_b)
    )

    # Perfect expected agreement means one label was used exclusively by both
    # raters. Kappa is undefined (0/0) there; report 1.0 when they also agree
    # perfectly, which is the only way that state is reachable.
    if expected >= 1.0:
        kappa = 1.0 if observed >= 1.0 else 0.0
    else:
        kappa = (observed - expected) / (1.0 - expected)

    return KappaResult(
        kappa=kappa,
        observed_agreement=observed,
        expected_agreement=expected,
        n=n,
        interpretation=interpret(kappa),
    )
