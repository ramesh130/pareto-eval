"""Executing a suite.

WHAT HAPPENS BEFORE THE FIRST CALL
----------------------------------
Everything that can be checked is checked while it is still free: the suite
parses, every scorer it names is built, every model it names has a price on the
run date, and every variant filter matches something. A run that was going to
fail on task 31 fails before task 1, because by task 31 the first thirty have
already been paid for.

RAW ROWS ARE WRITTEN AS THEY LAND
---------------------------------
Each `RunResult` is appended to `results.jsonl` the moment it completes, not
batched at the end. Re-running costs money; re-aggregating is free. A crash at
task 40 of 50 must leave 39 rows on disk, and it does.

A FAILED CALL STOPS THE RUN
---------------------------
Aggregation refuses to build an operating point from a run containing an
errored task, so continuing past the first failure spends money on a result
that is already known to be unusable. The error row is persisted first, then
the run aborts naming the directory -- the completed rows keep their value for
a targeted re-run.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, NoReturn

from .aggregate import AGGREGATION, aggregate_all
from .pricing import PriceTable, default_price_tables, provider_for_model
from .providers.base import Provider, ProviderError, Request
from .scorers import score_with, spec_for
from .suite import Suite, Variant
from .types import OperatingPoint, Output, RunResult
from .version import __version__

# One discarded call per provider before measurement begins. The first call
# of a run pays TLS and connection setup, and on a short suite that lands in
# p95 and can decide the latency axis on its own -- which is exactly what
# happened on this harness's first real run, manufacturing a domination out of
# a cold socket. The warm-up doubles as a preflight: a request shape the API
# rejects fails here, before the measured tasks are paid for.
WARMUP_TASK_ID = "__warmup__"
WARMUP_MAX_TOKENS = 64

RESULTS_FILE = "results.jsonl"
MANIFEST_FILE = "manifest.json"
POINTS_FILE = "points.json"


class RunAborted(RuntimeError):
    """A call failed. The rows completed so far are on disk at `directory`."""

    def __init__(self, message: str, directory: Path) -> None:
        super().__init__(message)
        self.directory = directory


@dataclass(frozen=True)
class Run:
    run_id: str
    directory: Path
    suite: Suite
    results: tuple[RunResult, ...]
    points: tuple[OperatingPoint, ...]
    dry_run: bool
    pending_scorers: tuple[str, ...] = ()


def run_suite(
    suite: Suite,
    providers: Provider | Mapping[str, Provider],
    *,
    out_dir: str | Path = "runs",
    price_tables: Mapping[str, PriceTable] | None = None,
    variants: Sequence[str] | None = None,
    run_date: date | None = None,
    dry_run: bool = False,
) -> Run:
    """Execute `suite`.

    `providers` is either one provider used for every variant -- the fake, in
    tests and dry runs -- or a mapping keyed by vendor, in which case each
    variant is routed by whichever vendor's price table prices its model. A
    suite may therefore mix vendors on one frontier, which is rather the point.
    """
    tables = price_tables if price_tables is not None else default_price_tables()
    when = run_date or date.today()

    selected = _select_variants(suite, variants)
    _reject_unimplemented_scorers(suite)

    # Routed and priced up front, so an unknown model, an unpriceable one, or a
    # missing provider all cost nothing to discover.
    vendors = {v.model: provider_for_model(v.model, tables) for v in selected}
    rates = {
        v.model: tables[vendors[v.model]].price_for(v.model, when) for v in selected
    }
    routes = {v.id: _route(providers, vendors[v.model], v) for v in selected}

    directory = _make_run_dir(Path(out_dir))
    run_id = directory.name
    started = _utc_now()

    manifest = _build_manifest(
        run_id=run_id,
        suite=suite,
        variants=selected,
        vendors=vendors,
        tables=tables,
        when=when,
        started=started,
        dry_run=dry_run,
    )
    _write_json(directory / MANIFEST_FILE, manifest)

    results: list[RunResult] = []
    results_path = directory / RESULTS_FILE

    for vendor in sorted({vendors[v.model] for v in selected}):
        variant = next(v for v in selected if vendors[v.model] == vendor)
        request = Request(
            model=variant.model,
            system=variant.prompt,
            user="ping",
            # The variant's own knobs, so the warm-up exercises the same
            # request shape; only the ceiling is cut, to keep it near-free.
            max_tokens=min(variant.max_tokens, WARMUP_MAX_TOKENS),
            effort=variant.effort,
            thinking=variant.thinking,
            # No tools: this is a connection probe, and offering tools invites
            # a tool call whose latency and cost are not the suite's.
        )
        try:
            completion = routes[variant.id].complete(request)
        except ProviderError as exc:
            _abort(
                directory, manifest, results_path, variant.id, WARMUP_TASK_ID, exc, len(results)
            )

        price = rates[variant.model]
        # Persisted, not discarded: the call cost money, and no spend should be
        # missing from the raw rows. Aggregation filters it back out.
        _append_row(
            results_path,
            RunResult(
                variant_id=variant.id,
                task_id=WARMUP_TASK_ID,
                output=completion.text,
                score=0.0,
                cost_usd=price.cost_usd(
                    tokens_in=completion.tokens_in,
                    tokens_out=completion.tokens_out,
                    cache_read_tokens=completion.cache_read_tokens,
                    cache_write_tokens=completion.cache_write_tokens,
                ),
                latency_ms=completion.latency_ms,
                tokens_in=completion.tokens_in,
                tokens_out=completion.tokens_out,
                meta={"warmup": True, "provider": vendor, "model": variant.model},
            ),
        )

    for variant in selected:
        for task in suite.tasks:
            request = Request(
                model=variant.model,
                system=variant.prompt,
                user=task.input,
                max_tokens=variant.max_tokens,
                effort=variant.effort,
                thinking=variant.thinking,
                tools=suite.tools,
                params=variant.params,
                passthrough=variant.passthrough,
            )
            try:
                completion = routes[variant.id].complete(request)
            except ProviderError as exc:
                _abort(
                    directory, manifest, results_path, variant.id, task.id, exc, len(results)
                )

            price = rates[variant.model]
            scored = Output(text=completion.text, tool_calls=completion.tool_calls)
            # A deferred scorer needs a model, so the row is left unscored and
            # `pareto-eval judge` fills it in. Aggregation refuses until then.
            deferred = spec_for(task.scorer).deferred
            result = RunResult(
                variant_id=variant.id,
                task_id=task.id,
                output=completion.text,
                score=None if deferred else score_with(task.scorer, scored, task.expectation),
                cost_usd=price.cost_usd(
                    tokens_in=completion.tokens_in,
                    tokens_out=completion.tokens_out,
                    cache_read_tokens=completion.cache_read_tokens,
                    cache_write_tokens=completion.cache_write_tokens,
                ),
                latency_ms=completion.latency_ms,
                tokens_in=completion.tokens_in,
                tokens_out=completion.tokens_out,
                meta={
                    "model": variant.model,
                    "provider": vendors[variant.model],
                    "scorer": task.scorer,
                    "pending_scorer": task.scorer if deferred else None,
                    # Stamped on the row, not just the manifest, so
                    # re-aggregating from disk still knows what calibration
                    # this suite will accept.
                    "judge_requires": (
                        {
                            "labelset": suite.judge.labelset,
                            "weights": suite.judge.weights,
                        }
                        if deferred and suite.judge
                        else None
                    ),
                    "effort": variant.effort,
                    "thinking": variant.thinking,
                    "max_tokens": variant.max_tokens,
                    "params": dict(variant.params),
                    "passthrough": dict(variant.passthrough),
                    "nondeterministic": variant.nondeterministic,
                    "stop_reason": completion.stop_reason,
                    # Persisted so a failed tool_call task stays diagnosable --
                    # wrong tool and wrong arguments both score 0, and only the
                    # row shows which happened.
                    "tool_calls": [
                        {"name": c.name, "arguments": dict(c.arguments)}
                        for c in completion.tool_calls
                    ],
                    "cache_read_tokens": completion.cache_read_tokens,
                    "cache_write_tokens": completion.cache_write_tokens,
                    "price_effective_from": _isoformat(price.effective_from),
                    **dict(completion.meta),
                },
            )
            _append_row(results_path, result)
            results.append(result)

    # A suite with deferred scorers is not finished when the calls are: those
    # rows have no score yet, and aggregating would either invent one or refuse.
    # The run stops here with the raw rows on disk, which is the whole point of
    # the judge being a separate, separately-billed pass.
    pending = sorted({t.scorer for t in suite.tasks if spec_for(t.scorer).deferred})
    if pending:
        _write_json(
            directory / MANIFEST_FILE,
            {
                **manifest,
                "finished_at": _utc_now(),
                "status": "awaiting_judgement",
                "pending_scorers": pending,
            },
        )
        return Run(
            run_id=run_id,
            directory=directory,
            suite=suite,
            results=tuple(results),
            points=(),
            dry_run=dry_run,
            pending_scorers=tuple(pending),
        )

    points = aggregate_all(
        results,
        meta={"suite": suite.fingerprint, "run_id": run_id, "dry_run": dry_run},
    )
    # Sampling settings live on the variant, not the rows, so they are attached
    # here -- a reader of the frontier has to be able to see that a point will
    # move next run.
    by_id = {v.id: v for v in selected}
    points = [
        OperatingPoint(
            variant_id=p.variant_id,
            values=p.values,
            n_tasks=p.n_tasks,
            meta={
                **p.meta,
                "nondeterministic": by_id[p.variant_id].nondeterministic,
                "params": by_id[p.variant_id].describe_params(),
                "model": by_id[p.variant_id].model,
            },
        )
        for p in points
    ]
    _write_json(directory / POINTS_FILE, [asdict(p) for p in points])
    _write_json(
        directory / MANIFEST_FILE,
        {**manifest, "finished_at": _utc_now(), "status": "complete"},
    )

    return Run(
        run_id=run_id,
        directory=directory,
        suite=suite,
        results=tuple(results),
        points=tuple(points),
        dry_run=dry_run,
    )


def _select_variants(suite: Suite, wanted: Sequence[str] | None) -> tuple[Variant, ...]:
    if wanted is None:
        return suite.variants
    known = {v.id: v for v in suite.variants}
    unknown = sorted(set(wanted) - set(known))
    if unknown:
        raise ValueError(
            f"suite {suite.name!r} has no variant(s) {unknown}; it defines {sorted(known)}"
        )
    return tuple(known[v] for v in wanted)


def _reject_unimplemented_scorers(suite: Suite) -> None:
    missing = suite.unimplemented_scorers()
    if missing:
        raise ValueError(
            f"suite {suite.fingerprint} uses scorer(s) {missing}, which are declared but "
            "not built yet. Refusing to run: skipping those tasks would produce an "
            "operating point over a different task set than the suite describes."
        )


def _make_run_dir(root: Path) -> Path:
    """`runs/20260819T171000Z/` -- UTC, so it sorts chronologically anywhere."""
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    directory = root / stamp
    suffix = 1
    while directory.exists():
        directory = root / f"{stamp}-{suffix}"
        suffix += 1
    directory.mkdir()
    return directory


def _abort(
    directory: Path,
    manifest: dict[str, Any],
    results_path: Path,
    variant_id: str,
    task_id: str,
    exc: ProviderError,
    completed: int,
) -> NoReturn:
    """Persist the failed row, mark the manifest, and stop the run.

    Continuing would spend money on a result aggregation already refuses.
    """
    _append_row(
        results_path,
        RunResult(
            variant_id=variant_id,
            task_id=task_id,
            output="",
            score=0.0,
            cost_usd=0.0,
            latency_ms=0.0,
            error=str(exc),
        ),
    )
    _write_json(
        directory / MANIFEST_FILE,
        {**manifest, "finished_at": _utc_now(), "status": "aborted"},
    )
    raise RunAborted(
        f"variant {variant_id!r} task {task_id!r} failed: {exc}. "
        f"{completed} completed row(s) kept in {directory}.",
        directory,
    ) from exc


def _route(
    providers: Provider | Mapping[str, Provider], vendor: str, variant: Variant
) -> Provider:
    """Pick the provider for one variant, or say exactly which one is missing."""
    if not isinstance(providers, Mapping):
        return providers
    try:
        return providers[vendor]
    except KeyError as exc:
        raise ValueError(
            f"variant {variant.id!r} needs the {vendor!r} provider for model "
            f"{variant.model!r}, which was not supplied. Available: {sorted(providers)}."
        ) from exc


def _build_manifest(
    *,
    run_id: str,
    suite: Suite,
    variants: Sequence[Variant],
    vendors: Mapping[str, str],
    tables: Mapping[str, PriceTable],
    when: date,
    started: str,
    dry_run: bool,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "started_at": started,
        "finished_at": None,
        "status": "running",
        "dry_run": dry_run,
        "harness_version": __version__,
        "git_sha": _git_sha(),
        "providers": sorted({vendors[v.model] for v in variants}),
        "priced_as_of_run_date": when.isoformat(),
        "suite": {
            "name": suite.name,
            "version": suite.version,
            "content_hash": suite.content_hash,
            "fingerprint": suite.fingerprint,
            "path": str(suite.path),
            "n_tasks": len(suite.tasks),
        },
        "variants": [
            {
                "id": v.id,
                "model": v.model,
                "provider": vendors[v.model],
                "prompt": v.prompt_path.name,
                "max_tokens": v.max_tokens,
                "effort": v.effort,
                "thinking": v.thinking,
                "params": dict(v.params),
                "passthrough": dict(v.passthrough),
                "nondeterministic": v.nondeterministic,
            }
            for v in variants
        ],
        "price_tables": [
            {
                "provider": table.provider,
                "source": table.source,
                "as_of": table.as_of.isoformat(),
                "stale_after": table.stale_after.isoformat(),
            }
            for name, table in sorted(tables.items())
            if name in {vendors[v.model] for v in variants}
        ],
        "aggregation": dict(AGGREGATION),
        "judge_requires": (
            {"labelset": suite.judge.labelset, "weights": suite.judge.weights}
            if suite.judge
            else None
        ),
        "warmup": {
            "per_provider_calls": 1,
            "max_tokens": WARMUP_MAX_TOKENS,
            "task_id": WARMUP_TASK_ID,
            "note": "persisted as rows, excluded from the operating point",
        },
    }


def _append_row(path: Path, result: RunResult) -> None:
    """Append and flush. An unflushed row is a row that a crash loses."""
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
        handle.flush()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_results(directory: str | Path) -> list[RunResult]:
    """Re-read the raw rows. Re-aggregating is free; re-running is not."""
    path = Path(directory) / RESULTS_FILE
    if not path.is_file():
        raise ValueError(f"{path}: no results to read")
    return [RunResult(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _isoformat(value: date | None) -> str | None:
    return value.isoformat() if value else None


def _git_sha() -> str | None:
    """Best effort. Reproducibility is the goal; a missing repo is not an error."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() or None
