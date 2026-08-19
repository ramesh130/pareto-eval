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

WEIGHTINGS = ("linear", "quadratic")


@dataclass(frozen=True)
class KappaResult:
    kappa: float
    observed_agreement: float
    expected_agreement: float
    n: int
    interpretation: str
    weights: str | None = None
    categories: tuple[str, ...] = ()

    def __str__(self) -> str:  # pragma: no cover - presentation only
        scheme = self.weights or "unweighted"
        return (
            f"kappa={self.kappa:.3f} ({self.interpretation}, {scheme}) "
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


def cohens_kappa(
    rater_a: Sequence[str],
    rater_b: Sequence[str],
    *,
    weights: str | None = None,
    categories: Sequence[str] | None = None,
) -> KappaResult:
    """Cohen's kappa for two raters over the same items.

    Labels are compared as-is, so both raters must use the same vocabulary.

    UNWEIGHTED (`weights=None`) is right for nominal categories such as
    pass/fail: every disagreement counts the same because there is no sense in
    which one is nearer than another.

    WEIGHTED (`linear` or `quadratic`) is right for ordered labels, where
    "off by one" should not count the same as "off by three". A judge scoring
    0 / 0.5 / 1 that says 0.5 where a human said 1 is closer to right than one
    that says 0, and unweighted kappa cannot see the difference.

    Weighting needs an ORDER, and label strings do not carry one, so
    `categories` must be given explicitly in ascending order. Inferring it from
    sorted order would silently rank "high" below "low".

    Raises ValueError on length mismatch, empty input, an unknown weighting, or
    a label outside `categories`, rather than returning a misleading number.
    """
    if len(rater_a) != len(rater_b):
        raise ValueError(
            f"raters must label the same items: got {len(rater_a)} and {len(rater_b)}"
        )
    n = len(rater_a)
    if n == 0:
        raise ValueError("cohens_kappa() needs at least one labelled item")

    cats = _resolve_categories(rater_a, rater_b, weights, categories)
    agreement = _agreement_weights(cats, weights)

    count_a, count_b = Counter(rater_a), Counter(rater_b)
    # strict=True is safe: lengths are validated above, and it keeps that
    # invariant enforced at the point of use rather than only at the guard.
    pairs = Counter(zip(rater_a, rater_b, strict=True))

    observed = sum(count / n * agreement[a][b] for (a, b), count in pairs.items())
    expected = sum(
        (count_a[a] / n) * (count_b[b] / n) * agreement[a][b] for a in cats for b in cats
    )

    # Perfect expected agreement means chance alone would already reproduce the
    # observed pattern -- with one label used exclusively by both raters, for
    # instance. Kappa is undefined (0/0) there; report 1.0 when they also agree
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
        weights=weights,
        categories=tuple(cats),
    )


def _resolve_categories(
    rater_a: Sequence[str],
    rater_b: Sequence[str],
    weights: str | None,
    categories: Sequence[str] | None,
) -> list[str]:
    seen = set(rater_a) | set(rater_b)

    if categories is None:
        if weights is not None:
            raise ValueError(
                f"weights={weights!r} needs `categories` in ascending order. Label "
                "strings carry no order, and guessing one from sorted() would rank "
                f"'high' below 'low'. Observed labels: {sorted(seen)}"
            )
        # Unweighted kappa does not care about order, so any stable list works.
        return sorted(seen)

    cats = list(categories)
    if len(set(cats)) != len(cats):
        raise ValueError(f"categories must not repeat: {cats}")
    unknown = sorted(seen - set(cats))
    if unknown:
        raise ValueError(
            f"label(s) {unknown} are not in categories {cats}. A label outside the "
            "declared order has no distance to anything, so it cannot be weighted."
        )
    return cats


def _agreement_weights(
    categories: Sequence[str], weights: str | None
) -> dict[str, dict[str, float]]:
    """Agreement weight for every label pair: 1.0 identical, 0.0 furthest apart.

    Expressed as agreement rather than the disagreement weights the textbooks
    use, so the unweighted case falls out as the identity matrix and both paths
    share one formula.
    """
    if weights is not None and weights not in WEIGHTINGS:
        raise ValueError(f"unknown weighting {weights!r}; use one of {list(WEIGHTINGS)} or None")

    k = len(categories)
    span = max(k - 1, 1)
    table: dict[str, dict[str, float]] = {}
    for i, a in enumerate(categories):
        row: dict[str, float] = {}
        for j, b in enumerate(categories):
            if weights is None:
                row[b] = 1.0 if a == b else 0.0
            elif weights == "linear":
                row[b] = 1.0 - abs(i - j) / span
            else:
                row[b] = 1.0 - (abs(i - j) / span) ** 2
        table[a] = row
    return table
