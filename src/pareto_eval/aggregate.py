"""Turning run rows into an operating point.

THE THREE RULES, STATED ONCE
----------------------------
    quality = mean task score   every task weighs equally
    cost    = SUM across tasks  the real bill for one full run
    latency = P95, never mean   means hide the tail that hurts

These are arguable, which is exactly why they are here, in one pure function,
rather than scattered through the runner. `AGGREGATION` names them in the run
manifest so a stored result says how it was computed and not merely what the
number was.

WHY THIS FILE IMPORTS NO PROVIDER
---------------------------------
Aggregation is where the interesting mistakes live -- summing what should be
averaged, averaging what should be a percentile -- and none of them need a
model to reproduce. Keeping this pure means every rule is tested against
hand-built rows.

TWO REFUSALS BEYOND THE OBVIOUS ONE
-----------------------------------
A row scored `None` has not been scored at all -- a deferred scorer owns it and
the judge pass has not run. Treating that as 0.0 would report "the model failed
this task" when what happened is "nobody has looked yet".

A row scored by a judge cannot become quality until that judge has been
calibrated. This is the point of `calibration.py`: an uncalibrated judge is an
unvalidated instrument, so the harness refuses to build an operating point from
its scores rather than printing a warning next to them. Pass a
`CalibrationResult` whose verdict permits reporting, or get no point at all.

WARM-UP ROWS ARE EXCLUDED
-------------------------
The first call of a run pays TLS and connection setup, and on a short suite
that single cold measurement can decide the whole latency axis -- it did, on
the first real run this harness ever made. The runner therefore discards a
warm-up call per provider. Those rows are still persisted, because money was
spent and no spend should be missing from the raw rows, but they are filtered
out here so re-aggregating from disk cannot silently fold them back in.

P95 ON A SHORT SUITE
--------------------
Nearest-rank, so the reported value is always a latency that actually
occurred rather than an interpolation between two that did. On a four-task
suite the 95th percentile IS the maximum; that is not a defect of the method
but a fact about four samples, and `p95_rank` records it ("rank 4 of 4") so a
reader can see what they are looking at instead of trusting a percentile that
three quarters of a percentile cannot support.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .calibration import CalibrationResult
from .types import COST_USD, LATENCY_P95_MS, QUALITY, OperatingPoint, RunResult

AGGREGATION: Mapping[str, str] = {
    QUALITY.name: "mean of task scores",
    COST_USD.name: "sum across tasks",
    LATENCY_P95_MS.name: "p95, nearest-rank",
}


def percentile_nearest_rank(values: Sequence[float], q: float) -> tuple[float, int]:
    """Return (value, 1-based rank) for the nearest-rank `q` percentile.

    Nearest-rank never interpolates, so the answer is always a measurement
    that really happened. The rank comes back too because on a short suite it
    is the only way to see how thin the tail actually is.
    """
    if not values:
        raise ValueError("percentile of an empty sequence is undefined")
    if not 0.0 < q <= 1.0:
        raise ValueError(f"percentile q must be in (0, 1], got {q}")

    ordered = sorted(values)
    rank = max(1, math.ceil(q * len(ordered)))
    return ordered[rank - 1], rank


def is_warmup(result: RunResult) -> bool:
    return bool(result.meta.get("warmup"))


def measured_rows(results: Sequence[RunResult]) -> list[RunResult]:
    """The rows an operating point is built from: everything but warm-ups."""
    return [r for r in results if not is_warmup(r)]


def aggregate(
    results: Sequence[RunResult],
    *,
    meta: Mapping[str, Any] | None = None,
    calibration: CalibrationResult | None = None,
) -> OperatingPoint:
    """Aggregate one variant's rows into its operating point."""
    warmups = len(results) - len(measured_rows(results))
    results = measured_rows(results)

    _reject_empty(results, warmups)
    variant_id = _single_variant(results)
    _reject_errors(results, variant_id)
    _reject_duplicate_tasks(results, variant_id)
    _reject_unscored(results, variant_id)
    _reject_uncalibrated_judge(results, variant_id, calibration)

    latencies = [r.latency_ms for r in results]
    p95, rank = percentile_nearest_rank(latencies, 0.95)
    p50, _ = percentile_nearest_rank(latencies, 0.50)

    return OperatingPoint(
        variant_id=variant_id,
        values={
            QUALITY.name: sum(r.score for r in results) / len(results),
            COST_USD.name: sum(r.cost_usd for r in results),
            LATENCY_P95_MS.name: p95,
        },
        n_tasks=len(results),
        meta={
            "aggregation": dict(AGGREGATION),
            "p95_rank": f"rank {rank} of {len(results)}",
            "latency_p50_ms": p50,
            "latency_max_ms": max(latencies),
            "tokens_in": sum(r.tokens_in for r in results),
            "tokens_out": sum(r.tokens_out for r in results),
            "warmup_rows_excluded": warmups,
            # The verdict travels with the numbers it licensed. Leaving it in
            # calibration.json meant a reader of a frontier could not tell a
            # judge that behaves like a typical annotator from one flagged as
            # possibly over-consistent -- which is the distinction the
            # three-valued verdict exists to preserve.
            **_calibration_meta(results, calibration),
            **(meta or {}),
        },
    )


def aggregate_all(
    results: Sequence[RunResult],
    *,
    meta: Mapping[str, Any] | None = None,
    calibration: CalibrationResult | None = None,
) -> list[OperatingPoint]:
    """One operating point per variant, in first-seen order."""
    grouped: dict[str, list[RunResult]] = {}
    for result in measured_rows(results):
        grouped.setdefault(result.variant_id, []).append(result)
    if not grouped:
        raise ValueError("cannot aggregate an empty run")

    task_counts = {vid: len(rows) for vid, rows in grouped.items()}
    if len(set(task_counts.values())) > 1:
        raise ValueError(
            f"variants ran different numbers of tasks: {task_counts}. "
            "Operating points aggregated over different task sets are not "
            "comparable, and the frontier would silently compare them anyway."
        )

    return [aggregate(rows, meta=meta, calibration=calibration) for rows in grouped.values()]


def _reject_empty(results: Sequence[RunResult], warmups: int = 0) -> None:
    if results:
        return
    if warmups:
        raise ValueError(
            f"every row was a warm-up ({warmups}); there is nothing measured to aggregate"
        )
    raise ValueError("cannot aggregate zero results into an operating point")


def _single_variant(results: Sequence[RunResult]) -> str:
    ids = {r.variant_id for r in results}
    if len(ids) > 1:
        raise ValueError(
            f"aggregate() takes one variant's rows, got {sorted(ids)}. "
            "Use aggregate_all() to group a whole run."
        )
    return next(iter(ids))


def _reject_errors(results: Sequence[RunResult], variant_id: str) -> None:
    """A failed task poisons the whole point, so say so and stop.

    Scoring an error as 0.0 would convert an infrastructure failure into a
    quality regression, and dropping it would build the point from a different
    task set than every other variant used. Neither is recoverable downstream,
    because by then the number looks ordinary.
    """
    failed = {r.task_id: r.error for r in results if r.error is not None}
    if failed:
        raise ValueError(
            f"variant {variant_id!r} has {len(failed)} failed task(s): {failed}. "
            "Refusing to aggregate -- an errored task is not a zero score, and the "
            "raw rows are already on disk, so re-run only what failed."
        )


def _calibration_meta(
    results: Sequence[RunResult], calibration: Any
) -> dict[str, Any]:
    """What licensed this point's quality, for the report to say out loud."""
    if calibration is None or not any(r.meta.get("judged_by") for r in results):
        return {}
    verdict = getattr(calibration, "verdict", None)
    return {
        "judge_verdict": getattr(verdict, "value", None),
        "judge_verdict_reason": getattr(calibration, "reason", ""),
        "judge_calibration_degraded": bool(
            getattr(getattr(calibration, "result", calibration), "degraded", False)
        ),
        "judge_labelset": getattr(calibration, "labelset", None),
    }


def _reject_unscored(results: Sequence[RunResult], variant_id: str) -> None:
    """An unscored row is not a zero. Nobody has looked at it yet."""
    pending: dict[str, str] = {
        r.task_id: r.meta.get("pending_scorer") or "unknown"
        for r in results
        if r.score is None
    }
    if pending:
        raise ValueError(
            f"variant {variant_id!r} has {len(pending)} unscored task(s): {pending}. "
            "A deferred scorer owns them and has not run; scoring them 0.0 would "
            "report a failure that has not been observed. Run "
            "`pareto-eval judge <run dir>` first."
        )


def _reject_uncalibrated_judge(
    results: Sequence[RunResult], variant_id: str, calibration: CalibrationResult | None
) -> None:
    """Judge scores are not quality until the judge has been calibrated.

    A warning here would be read by nobody, which is exactly the failure mode
    `kappa.py` was written against. The point simply does not get built.
    """
    judged = sorted({r.meta["judged_by"] for r in results if r.meta.get("judged_by")})
    if not judged:
        return

    if calibration is not None:
        _reject_foreign_calibration(judged, results, variant_id, calibration)

    if calibration is None:
        raise ValueError(
            f"variant {variant_id!r} has scores from judge(s) {judged} and no calibration "
            "was supplied. An uncalibrated judge is an unvalidated instrument, so its "
            "scores cannot be reported as quality. Calibrate it against human labels "
            "first -- see CLAUDE.md non-negotiable #3."
        )
    if not calibration.may_report_quality:
        raise ValueError(
            f"variant {variant_id!r} has scores from judge(s) {judged}, whose calibration "
            f"verdict is {calibration.verdict.value!r}: {calibration.reason} "
            "Refusing to report these scores as quality."
        )


def _reject_foreign_calibration(
    judged: Sequence[str],
    results: Sequence[RunResult],
    variant_id: str,
    calibration: Any,
) -> None:
    """A calibration licenses the judge it measured, and no other.

    Without this a calibration of one model silently vouches for scores another
    model produced -- not by anyone's bad faith, just by calibrating one judge
    and then judging with a different one. The gate would pass and the number
    would look ordinary.
    """
    measured = getattr(calibration, "judge_model", None)
    if measured is None:
        raise ValueError(
            f"variant {variant_id!r} has scores from judge(s) {list(judged)}, but the "
            "supplied calibration carries no judge provenance. Pass a CalibrationRecord "
            "-- a bare result cannot be shown to belong to these rows."
        )
    if sorted({measured}) != sorted(set(judged)):
        raise ValueError(
            f"variant {variant_id!r} was judged by {list(judged)} but the calibration "
            f"measured {measured!r}. A calibration licenses the judge it measured and no "
            "other; re-calibrate against the judge that actually scored these rows."
        )

    _reject_wrong_labelset(results, variant_id, calibration)

    pinned = getattr(calibration, "judge_prompt", "") or ""
    used = sorted({r.meta.get("judge_prompt", "") for r in results if r.meta.get("judged_by")})
    if pinned and used and used != [pinned]:
        raise ValueError(
            f"variant {variant_id!r} was judged with prompt {used} but the calibration "
            f"measured prompt {pinned!r}. The grading instrument's wording changed "
            "between calibrating and judging, so the calibration does not describe "
            "these scores."
        )


def _reject_wrong_labelset(
    results: Sequence[RunResult], variant_id: str, calibration: Any
) -> None:
    """A calibration measured on one domain does not license another.

    Matching the judge model proves the same instrument was used; it says
    nothing about whether that instrument was ever validated for THIS kind of
    work. A judge calibrated to choose between code answers has not been shown
    to grade a changelog summary for jargon, and until the suite says what it
    requires there is nothing to compare against -- so a suite whose quality
    depends on a judge has to declare it.
    """
    required = next(
        (r.meta["judge_requires"] for r in results if r.meta.get("judge_requires")), None
    )
    if required is None:
        raise ValueError(
            f"variant {variant_id!r} has judge-scored rows, but the suite declares no "
            "`judge:` requirement. Matching the judge model proves the same instrument "
            "was used and not that it was ever validated for this kind of task. Add:\n"
            "    judge:\n      labelset: <the label set its calibration was measured on>"
        )

    measured = getattr(calibration, "labelset", None)
    if measured != required["labelset"]:
        raise ValueError(
            f"variant {variant_id!r} needs a judge calibrated on "
            f"{required['labelset']!r}, but this calibration was measured on "
            f"{measured!r}. Agreement on one kind of task is not agreement on another."
        )

    wanted = required.get("weights")
    used = getattr(calibration, "weights", None)
    if wanted is not None and wanted != used:
        raise ValueError(
            f"variant {variant_id!r} requires the judge calibrated with weights "
            f"{wanted!r}, but this calibration used {used!r}. The weighting changes the "
            "verdict on identical data, so the two are not interchangeable."
        )


def _reject_duplicate_tasks(results: Sequence[RunResult], variant_id: str) -> None:
    seen: set[str] = set()
    dupes: set[str] = set()
    for result in results:
        (dupes if result.task_id in seen else seen).add(result.task_id)
    if dupes:
        raise ValueError(
            f"variant {variant_id!r} has duplicate rows for task(s) {sorted(dupes)}; "
            "cost would be double-counted and the mean skewed."
        )
