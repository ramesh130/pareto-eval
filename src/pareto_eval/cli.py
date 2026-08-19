"""Command line entry point.

Output is plain text on purpose. The markdown report and the SVG chart are M3;
what this needs to do today is make a run's operating points readable enough to
check by eye, and to say clearly when the numbers are not real.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import date

from .aggregate import AGGREGATION
from .envfile import DEFAULT_ENV_FILE
from .envfile import apply as apply_env_file
from .pareto import dominated_by, frontier
from .pricing import provider_for_model
from .providers.base import Provider, ProviderError
from .providers.fake import FakeProvider
from .runner import Run, RunAborted, run_suite
from .suite import load_suite
from .types import COST_USD, DEFAULT_AXES, LATENCY_P95_MS, QUALITY, OperatingPoint


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2

    try:
        return _run(args)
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
    on_frontier = {p.variant_id for p in frontier(run.points, DEFAULT_AXES)}

    print(f"suite   {run.suite.fingerprint}   ({len(run.suite.tasks)} tasks)")
    print(f"run     {run.run_id}   ->  {run.directory}")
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
