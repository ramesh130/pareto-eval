"""Command line entry point.

Output is plain text on purpose. The markdown report and the SVG chart are M3;
what this needs to do today is make a run's operating points readable enough to
check by eye, and to say clearly when the numbers are not real.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from .aggregate import AGGREGATION, aggregate_all
from .calibration import (
    CalibrationRecord,
    calibrate,
    load_calibration,
    save_calibration,
)
from .correlation import CORRELATION_THRESHOLD, correlation_screen
from .envfile import DEFAULT_ENV_FILE
from .envfile import apply as apply_env_file
from .gate import (
    NotComparable,
    assert_comparable,
    gate,
    load_baseline,
    provenance_of,
    save_baseline,
)
from .judge import (
    apply_judgements,
    judge_labelset,
    judge_run,
    judge_spend,
    position_bias,
    read_judgements,
)
from .labelset import load_labelset
from .pareto import dominated_by, frontier
from .pricing import provider_for_model
from .providers.base import Provider, ProviderError
from .providers.fake import FakeProvider
from .report import CHART_FILE, frontier_svg, render_report
from .runner import (
    MANIFEST_FILE,
    POINTS_FILE,
    Run,
    RunAborted,
    read_results,
    run_suite,
)
from .suite import load_suite
from .types import COST_USD, DEFAULT_AXES, LATENCY_P95_MS, QUALITY, OperatingPoint


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2

    try:
        if args.command == "judge":
            return _judge(args)
        if args.command == "calibrate":
            return _calibrate(args)
        if args.command == "report":
            return _report(args)
        if args.command == "baseline":
            return _baseline(args)
        if args.command == "gate":
            return _gate(args)
        return _run(args)
    except NotComparable as exc:
        print(f"cannot compare: {exc}", file=sys.stderr)
        return 2
    except RunAborted as exc:
        print(f"run aborted: {exc}", file=sys.stderr)
        return 1
    except (ValueError, KeyError, ProviderError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pareto-eval",
        description="Multi-axis evaluation: quality, cost and latency as a Pareto frontier.",
    )
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="execute a suite and report its operating points")
    run.add_argument("suite", help="path to a suite directory or its tasks.yaml")
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="exercise the pipeline with a fake provider; no API key, no network, no results",
    )
    run.add_argument("--out", default="runs", help="where run directories are written")
    run.add_argument(
        "--variant",
        action="append",
        dest="variants",
        help="run only this variant (repeatable)",
    )
    run.add_argument(
        "--date",
        type=date.fromisoformat,
        help="price the run as of this date instead of today (YYYY-MM-DD)",
    )
    base = sub.add_parser(
        "baseline", help="freeze a run's frontier as a committed baseline to gate against"
    )
    base.add_argument("run_dir", help="the run whose frontier becomes the baseline")
    base.add_argument("--name", help="baseline name (default: the suite's name)")
    base.add_argument("--calibration", help="required when quality came from a judge")
    base.add_argument("--out", required=True, help="where to write it, e.g. baselines/smoke.json")

    gt = sub.add_parser(
        "gate", help="compare a candidate run against a committed baseline; fail if dominated"
    )
    gt.add_argument("run_dir", help="the candidate run")
    gt.add_argument("--baseline", required=True, help="a baselines/*.json to compare against")
    gt.add_argument("--calibration", help="required when quality came from a judge")

    rep = sub.add_parser("report", help="write a markdown frontier report and its chart")
    rep.add_argument("run_dir", help="a run directory produced by `pareto-eval run`")
    rep.add_argument(
        "--calibration",
        help=(
            "a calibration.json, required when quality came from a judge -- without "
            "one the scores cannot be reported as quality at all"
        ),
    )
    rep.add_argument("--out", default=None, help="markdown path (default: <run dir>/report.md)")

    cal = sub.add_parser(
        "calibrate",
        help="measure a judge against human labels and decide whether it may report quality",
    )
    cal.add_argument("labelset", help="a label set: items with an output and human labels")
    cal.add_argument("--judge-model", required=True, help="the model being calibrated")
    cal.add_argument(
        "--weights",
        required=True,
        choices=["none", "linear", "quadratic"],
        help=(
            "ordinal distance for the label scale. Required: it is a judgement about "
            "your rubric, not a default, and it moves the answer."
        ),
    )
    cal.add_argument(
        "--absolute-correlation-threshold",
        type=float,
        default=CORRELATION_THRESHOLD,
        dest="absolute_correlation_threshold",
        help=(
            f"fallback used only when there are too few raters to measure a "
            f"correlation baseline (default {CORRELATION_THRESHOLD}, Akoglu's 'very "
            "strong' band -- a convention, not a measurement)"
        ),
    )
    cal.add_argument(
        "--position-bias",
        action="store_true",
        help=(
            "pairwise only: judge every item a second time with the responses "
            "swapped, and report how often the verdict follows the position rather "
            "than the response. Doubles the spend."
        ),
    )
    cal.add_argument(
        "--show-z",
        action="store_true",
        help=(
            "print the z-scores. Off by default: z is what decides the verdict, but "
            "sigma comes from only three pairwise human kappas however many items "
            "there are, so the direction survives a poor sigma and the magnitude does "
            "not. It is always recorded in the calibration record."
        ),
    )
    cal.add_argument("--out", default="calibration.json", help="where to write the record")
    cal.add_argument(
        "--judge-style",
        default="terse",
        choices=["terse", "reasoned"],
        help=(
            "terse asks for a bare label; reasoned asks the judge to compare first "
            "and names the position and length biases in the prompt"
        ),
    )
    cal.add_argument(
        "--judge-effort",
        help=(
            "reasoning effort for the judge. Omitted means thinking off, which "
            "some reasoning models reject -- gpt-5-mini wants minimal/low/medium/high"
        ),
    )
    cal.add_argument("--env-file", default=DEFAULT_ENV_FILE, help="see `run --env-file`")

    judge = sub.add_parser(
        "judge",
        help="score a run's deferred (llm_judge) rows in a second, separately-billed pass",
    )
    judge.add_argument("run_dir", help="a run directory produced by `pareto-eval run`")
    judge.add_argument(
        "--judge-model",
        required=True,
        help=(
            "the model that grades. Required and pinned: grading variants with "
            "different instruments would measure the instruments too."
        ),
    )
    judge.add_argument(
        "--env-file",
        default=DEFAULT_ENV_FILE,
        help="see `run --env-file`",
    )

    run.add_argument(
        "--env-file",
        default=DEFAULT_ENV_FILE,
        help=(
            "local file to read credentials from when it exists (default: .env). "
            "Only credential variables are applied, and never over one already set. "
            "In CI, pass secrets as environment variables instead."
        ),
    )
    return parser


def _run(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)

    # Before the provider is built, since that is what resolves credentials.
    # Announced rather than assumed: an env file is an input to the run.
    if not args.dry_run:
        loaded = apply_env_file(args.env_file)
        if loaded is not None:
            for line in loaded.describe():
                print(line)
            print(flush=True)

    providers = _providers_for(args, suite)

    run = run_suite(
        suite,
        providers,
        out_dir=args.out,
        variants=args.variants,
        run_date=args.date,
        dry_run=args.dry_run,
    )
    _print_run(run)
    return 0


def _baseline(args: argparse.Namespace) -> int:
    directory = Path(args.run_dir)
    manifest = json.loads((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
    points = _points_for(directory, args.calibration)

    name = args.name or (manifest.get("suite") or {}).get("name") or directory.name
    save_baseline(
        args.out,
        name=name,
        points=points,
        provenance=provenance_of(manifest, points),
        created_at=manifest.get("finished_at", ""),
    )
    print(f"baseline  {name}  ->  {args.out}")
    print(f"  {len(points)} operating point(s) from run {manifest.get('run_id')}")
    print("  commit it: the gate compares against what is in the repository, not a run")
    return 0


def _gate(args: argparse.Namespace) -> int:
    directory = Path(args.run_dir)
    manifest = json.loads((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
    points = _points_for(directory, args.calibration)
    baseline = load_baseline(args.baseline)

    assert_comparable(baseline, provenance_of(manifest, points))
    result = gate(points, baseline)

    print(f"baseline  {baseline.name}  ({len(baseline.points)} point(s))")
    print(f"candidate {manifest.get('run_id')}  ({len(points)} point(s))")
    print()

    if result.blocked:
        print(f"BLOCKED — {len(result.blocked)} variant(s) beaten outright:")
        for d in result.blocked:
            print(f"  {d.describe()}")
        print()

    if result.set_aside:
        print(f"set aside — {len(result.set_aside)} domination(s) this run cannot stand behind:")
        for d in result.set_aside:
            print(f"  {d.describe()}")
            print(f"    not acted on: {d.set_aside}")
        print()

    for label, names in (
        ("improved on the baseline", result.improved),
        ("new since the baseline", result.new_variants),
        ("in the baseline but not this run", result.missing_variants),
    ):
        if names:
            print(f"  {label}: {', '.join(names)}")

    print()
    if result.blocked:
        print("A dominated variant is beaten on every axis — there is no constraint under")
        print("which it is the right choice. A trade-off would not have failed this gate.")
        return 1
    if result.acted_on_nothing:
        print("PASSED, but the gate acted on nothing: every domination it found was set")
        print("aside above. That is a result, not a clean bill of health.")
        return 0
    print("PASSED — nothing on the baseline frontier beats this run outright.")
    return 0


def _report(args: argparse.Namespace) -> int:
    directory = Path(args.run_dir)
    manifest = json.loads((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
    points = _points_for(directory, args.calibration)

    out = Path(args.out) if args.out else directory / "report.md"
    chart = out.parent / CHART_FILE
    chart.write_text(
        frontier_svg(
            points,
            title="Quality against cost",
            # The legend already says what the mark size means; repeating it
            # here just crowds the header.
            subtitle=f"{manifest.get('suite', {}).get('fingerprint', '')}"
            f" · {points[0].n_tasks} tasks · {len(points)} variants",
        ),
        encoding="utf-8",
    )
    out.write_text(render_report(points, manifest=manifest), encoding="utf-8")

    print(f"report  {out}")
    print(f"chart   {chart}")
    print(f"  {len(points)} operating point(s)")
    return 0


def _points_for(directory: Path, calibration_path: str | None) -> list[OperatingPoint]:
    """Prefer the run's own points; otherwise re-aggregate from the raw rows.

    Re-aggregating is free and re-running is not, so a judged run -- which
    deliberately writes no points.json until its rows have been scored -- is
    reported from what is already on disk rather than by running it again.
    """
    stored = directory / POINTS_FILE
    if stored.is_file():
        return [
            OperatingPoint(
                variant_id=row["variant_id"],
                values=row["values"],
                n_tasks=row.get("n_tasks", 0),
                meta=row.get("meta", {}),
            )
            for row in json.loads(stored.read_text(encoding="utf-8"))
        ]

    calibration = load_calibration(calibration_path) if calibration_path else None
    merged = apply_judgements(read_results(directory), read_judgements(directory))
    return aggregate_all(merged, calibration=calibration)


def _calibrate(args: argparse.Namespace) -> int:
    labelset = load_labelset(args.labelset)

    loaded = apply_env_file(args.env_file)
    if loaded is not None:
        for line in loaded.describe():
            print(line)
        print(flush=True)

    labels_path = Path(args.out).with_suffix(".labels.jsonl")
    if not labelset.usable_as_baseline:
        raise ValueError(
            f"label set {labelset.name!r} declares annotations={labelset.annotations!r}, so a "
            "human baseline cannot be measured from it. Filtered or unattributed annotations "
            "look far more consistent than annotators are: sigma collapses and every judge "
            "reads as many deviations below a standard built to be unreachable. "
            "nvidia/HelpSteer3 releases 'only the three annotations that agree with one "
            "another the most', which is selection on the quantity the baseline measures."
        )

    graded = judge_labelset(
        labelset,
        _provider_for_model(args.judge_model),
        judge_model=args.judge_model,
        judge_effort=args.judge_effort,
        style=args.judge_style,
        record_path=labels_path,
    )
    screen = correlation_screen(
        list(graded.judge_labels),
        graded.ratings,
        dict(labelset.labels),
        absolute_threshold=args.absolute_correlation_threshold,
    )
    weights = None if args.weights == "none" else args.weights
    result = calibrate(
        list(graded.judge_labels),
        graded.ratings,
        weights=weights,
        categories=labelset.scale,
    )
    record = CalibrationRecord(
        result=result,
        correlation=screen,
        judge_model=args.judge_model,
        labelset=labelset.name,
        labelset_hash=labelset.content_hash,
        weights=weights,
        judge_spend_usd=graded.spend_usd,
    )
    save_calibration(record, args.out)

    print(f"labelset  {labelset.fingerprint}   {graded.n_items} item(s), "
          f"{len(labelset.raters)} rater(s), mode={labelset.mode}")
    print(f"judge     {args.judge_model}   weighting={args.weights}")
    if args.position_bias:
        if not labelset.is_pairwise:
            raise ValueError("--position-bias only means something for a pairwise label set")
        if not labelset.mirror:
            raise ValueError(
                f"label set {labelset.name!r} declares no 'mirror', so there is no saying "
                "what the judge should answer once the responses swap."
            )
        swapped = judge_labelset(
            labelset,
            _provider_for_model(args.judge_model),
            judge_model=args.judge_model,
            judge_effort=args.judge_effort,
            style=args.judge_style,
            record_path=Path(args.out).with_suffix(".swapped.jsonl"),
            swap=True,
        )
        bias = position_bias(graded, swapped, labelset.mirror)
        print(f"  position bias: verdict flipped on {bias['flip_rate']:.1%} of "
              f"{bias['n_compared']} item(s) when the responses swapped")
        print(f"  (+${swapped.spend_usd:.6f} for the second pass)")

    if graded.n_unparseable or graded.n_failed:
        print(f"  dropped {graded.n_unparseable} unparseable and {graded.n_failed} failed "
              "judgement(s); a judge that will not comply is itself a finding")
    print(f"  judge spend ${graded.spend_usd:.6f}")
    print()

    zed = _zed(screen.z, args.show_z, screen.degraded)
    print(f"step 1  correlation   judge r={screen.mean_r:.3f}{zed}  "
          f"-> {'pass' if screen.passed else 'FAIL'}")
    for name, value in sorted(screen.per_human.items()):
        print(f"    vs {name:25} {value:+.3f}")
    print(f"    human baseline r={screen.human_mean_r:.3f} "
          f"+/- {screen.human_stdev_r:.3f} over {len(screen.human_pairwise)} pair(s)")
    for pair, value in sorted(screen.human_pairwise.items()):
        print(f"    {pair:28} {value:+.3f}")
    print(f"    {screen.reason}")
    print()
    print("step 2  agreement")

    if result.baseline is not None:
        b = result.baseline
        print(f"human baseline  kappa={b.mean:.3f} +/- {b.stdev:.3f} over {b.n_pairs} pair(s)")
        for pair, value in sorted(b.pairwise.items()):
            print(f"    {pair:28} {value:+.3f}")
    print(f"judge kappa     {result.judge_kappa:.3f}{_zed(result.z, args.show_z, result.degraded)}")
    for name, value in sorted((result.per_human_kappa or {}).items()):
        print(f"    vs {name:25} {value:+.3f}")
    print()

    flag = " [DEGRADED]" if result.degraded else ""
    screened = "" if screen.passed else "  (screened out at step 1)"
    print(f"verdict   {result.verdict.value}{flag}{screened}")
    print(f"  {record.reason}")
    print(f"  quality reportable: {record.may_report_quality}")
    if not args.show_z:
        print("  (z-scores recorded but not shown; --show-z to print them)")
    print(f"  written to {args.out}")
    print(f"  per-item judge labels in {labels_path}")
    return 0 if record.may_report_quality else 1


def _judge(args: argparse.Namespace) -> int:
    directory = Path(args.run_dir)
    manifest = json.loads((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
    suite = load_suite(manifest["suite"]["path"])

    if suite.fingerprint != manifest["suite"]["fingerprint"]:
        raise ValueError(
            f"the suite has changed since this run: manifest says "
            f"{manifest['suite']['fingerprint']}, on disk it is {suite.fingerprint}. "
            "Judging rows against a different suite would grade them by a rubric they "
            "were never given."
        )

    loaded = apply_env_file(args.env_file)
    if loaded is not None:
        for line in loaded.describe():
            print(line)
        print(flush=True)

    provider = _provider_for_model(args.judge_model)
    results = read_results(directory)
    judgements = judge_run(
        directory, suite, results, provider, judge_model=args.judge_model,
        judge_effort=args.judge_effort,
        style=args.judge_style,
    )

    print(f"suite   {suite.fingerprint}")
    print(f"judge   {args.judge_model}   {len(judgements)} row(s)")
    failed = [j for j in judgements if j.error]
    if failed:
        print(f"  {len(failed)} judgement(s) failed: {failed[0].error}")
    print(f"  judge spend ${judge_spend(judgements):.6f} "
          "-- the instrument's cost, never charged to a variant")
    print()

    # The whole point of the gate: scored, and still refused.
    merged = apply_judgements(results, judgements)
    try:
        aggregate_all(merged, meta={"suite": suite.fingerprint})
    except ValueError as exc:
        print("no operating point produced:")
        print(f"  {exc}")
        return 1
    return 0


def _zed(z: float | None, show: bool, degraded: bool) -> str:
    """Render the z only when asked for, and say when there isn't one."""
    if degraded or z is None:
        return "  [DEGRADED]"
    return f"  z={z:+.2f}" if show else ""


def _provider_for_model(model: str) -> Provider:
    vendor = provider_for_model(model)
    if vendor == "anthropic":
        from .providers.anthropic import AnthropicProvider

        return AnthropicProvider()
    if vendor == "openai":
        from .providers.openai import OpenAIProvider

        return OpenAIProvider()
    raise ValueError(f"no provider implementation for vendor {vendor!r}")


def _providers_for(args: argparse.Namespace, suite) -> Provider | dict[str, Provider]:
    """One provider per vendor the selected variants actually need.

    Built lazily and only for vendors in play, so running an OpenAI-only suite
    never asks for an Anthropic key, and vice versa.
    """
    if args.dry_run:
        return FakeProvider()

    wanted = args.variants
    selected = [v for v in suite.variants if wanted is None or v.id in wanted]
    vendors = sorted({provider_for_model(v.model) for v in selected})

    # Imported here, not at module scope: each SDK is an optional extra and a
    # dry run must work on a machine that installed neither.
    built: dict[str, Provider] = {}
    for vendor in vendors:
        if vendor == "anthropic":
            from .providers.anthropic import AnthropicProvider

            built[vendor] = AnthropicProvider()
        elif vendor == "openai":
            from .providers.openai import OpenAIProvider

            built[vendor] = OpenAIProvider()
        else:
            raise ValueError(f"no provider implementation for vendor {vendor!r}")
    return built


def _print_run(run: Run) -> None:
    print(f"suite   {run.suite.fingerprint}   ({len(run.suite.tasks)} tasks)")
    print(f"run     {run.run_id}   ->  {run.directory}")

    if run.pending_scorers:
        print()
        print(f"  {len(run.results)} row(s) persisted, none aggregated yet.")
        print(f"  Scorer(s) {list(run.pending_scorers)} need a model, so they run as a")
        print("  separate pass. No operating point exists until they have:")
        print()
        print(f"    pareto-eval judge {run.directory} --judge-model <model>")
        return

    on_frontier = {p.variant_id for p in frontier(run.points, DEFAULT_AXES)}
    if run.dry_run:
        print()
        print("  DRY RUN -- no model was called. Quality is zero because nothing")
        print("  was answered, not because a model performed badly. These numbers")
        print("  are not a result and must not be compared against a real run.")
    print()

    header = f"{'variant':<20}{'quality':>9}{'cost $':>11}{'p95 ms':>10}{'':>4}"
    print(header)
    print("-" * len(header))
    for point in run.points:
        marker = "*" if point.variant_id in on_frontier else " "
        print(
            f"{point.variant_id:<20}"
            f"{point.get(QUALITY):>9.3f}"
            f"{point.get(COST_USD):>11.4f}"
            f"{point.get(LATENCY_P95_MS):>10.0f}"
            f"{marker:>4}"
        )

    print()
    print(f"  * on the frontier ({len(on_frontier)} of {len(run.points)})")
    for point in run.points:
        if point.variant_id not in on_frontier:
            beaten = _beaten_by(point, run.points)
            print(f"    {point.variant_id}: dominated by {beaten}")
    print()
    print("  " + ";  ".join(f"{axis} = {rule}" for axis, rule in AGGREGATION.items()))
    if run.points:
        print(f"  latency p95 taken at {run.points[0].meta['p95_rank']}")


def _beaten_by(point: OperatingPoint, points: Sequence[OperatingPoint]) -> str:
    return ", ".join(p.variant_id for p in dominated_by(point, points, DEFAULT_AXES))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
