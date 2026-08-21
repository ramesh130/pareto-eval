"""The judging pass: a second, separately-billed run over the persisted rows.

WHY SEPARATE
------------
Judging needs a model, and the eval's raw rows already contain everything a
judge needs to see. Running it as its own pass keeps three things true:

- The deterministic scorers stay pure and network-free.
- The judge's cost and latency are the cost of the INSTRUMENT, not of the
  system under test. They are recorded in `judgements.jsonl` and never folded
  into a variant's cost axis, for the same reason the warm-up call is not: a
  variant must not be billed for something it did not spend.
- Re-judging does not require re-running. Re-running costs money.

THE JUDGE MODEL IS PINNED
-------------------------
One model judges every variant in a run. Grading two variants with two
different instruments and then comparing them measures the instruments as much
as the variants, so the model is recorded on every judgement and a run judged
by a different one is a different measurement.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

from .labelset import LabelSet
from .pricing import PriceTable, default_price_tables, provider_for_model
from .providers.base import Provider, ProviderError, Request
from .scorers.llm_judge import (
    MAX_TOKENS,
    TERSE,
    JudgeError,
    build_pairwise_prompt,
    build_prompt,
    judge_prompt,
    parse_label,
    prompt_fingerprint,
    score_for,
)
from .suite import Suite, Task
from .types import Output, RunResult, ToolCall

JUDGEMENTS_FILE = "judgements.jsonl"

# A label and nothing else. Generous enough for a model that adds a stray word
# before complying, tight enough that a rambling verdict is cut off and fails
# to parse -- which is the correct outcome, not a loss.
# Stop after this many calls in a row fail. A judge that cannot answer the
# first handful will not answer the next five hundred, and the failure is
# almost always one thing wrong with every request rather than bad luck --
# gpt-5-mini rejecting reasoning effort "none" cost 199 identical 400s before
# this existed.
CONSECUTIVE_FAILURE_LIMIT = 5


@dataclass(frozen=True)
class Judgement:
    """One judge verdict on one (variant, task) row."""

    variant_id: str
    task_id: str
    label: str | None
    score: float | None
    judge_model: str
    cost_usd: float
    latency_ms: float
    tokens_in: int
    tokens_out: int
    error: str | None = None
    judge_prompt: str = ""


def judge_run(
    directory: str | Path,
    suite: Suite,
    results: Sequence[RunResult],
    provider: Provider,
    *,
    judge_model: str,
    judge_effort: str | None = None,
    style: str = TERSE,
    price_tables: Mapping[str, PriceTable] | None = None,
    run_date: date | None = None,
) -> list[Judgement]:
    """Judge every row a deferred scorer left unscored.

    Writes `judgements.jsonl` as it goes, for the same reason the runner writes
    rows as they land: the calls cost money.
    """
    tables = price_tables if price_tables is not None else default_price_tables()
    price = tables[provider_for_model(judge_model, tables)].price_for(
        judge_model, run_date or date.today()
    )

    tasks = {task.id: task for task in suite.tasks}
    pending = [r for r in results if r.score is None and not r.meta.get("warmup")]
    path = Path(directory) / JUDGEMENTS_FILE

    judgements: list[Judgement] = []
    for row in pending:
        task = tasks.get(row.task_id)
        if task is None:
            raise ValueError(
                f"row for task {row.task_id!r} has no matching task in suite "
                f"{suite.fingerprint}. The run and the suite have diverged; re-run rather "
                "than judging rows the suite no longer describes."
            )
        judgement = _judge_one(
            row, task, provider, judge_model, price, judge_effort, style
        )
        _append(path, judgement)
        judgements.append(judgement)

    return judgements


def _judge_one(
    row: RunResult, task: Task, provider: Provider, model: str, price: Any,
    effort: str | None = None, style: str = TERSE,
) -> Judgement:
    prompt = build_prompt(_output_of(row), task.input, task.expectation, style)
    system, _ = judge_prompt("absolute", style)
    request = Request(
        model=model,
        system=system,
        user=prompt,
        max_tokens=MAX_TOKENS[style],
        **_thinking(effort),
    )

    try:
        completion = provider.complete(request)
    except ProviderError as exc:
        return _failed(row, model, f"judge call failed: {exc}")

    cost = price.cost_usd(
        tokens_in=completion.tokens_in,
        tokens_out=completion.tokens_out,
        cache_read_tokens=completion.cache_read_tokens,
        cache_write_tokens=completion.cache_write_tokens,
    )

    try:
        label = parse_label(completion.text, task.expectation)
    except JudgeError as exc:
        # Recorded, not raised: the call was made and billed, and a judge that
        # will not answer in the required form is a finding about the judge.
        return Judgement(
            variant_id=row.variant_id,
            task_id=row.task_id,
            label=None,
            score=None,
            judge_model=model,
            cost_usd=cost,
            latency_ms=completion.latency_ms,
            tokens_in=completion.tokens_in,
            tokens_out=completion.tokens_out,
            error=str(exc),
            judge_prompt=prompt_fingerprint("absolute", style),
        )

    return Judgement(
        variant_id=row.variant_id,
        task_id=row.task_id,
        label=label,
        score=score_for(label, task.expectation),
        judge_model=model,
        cost_usd=cost,
        latency_ms=completion.latency_ms,
        tokens_in=completion.tokens_in,
        tokens_out=completion.tokens_out,
        judge_prompt=prompt_fingerprint("absolute", style),
    )


def apply_judgements(
    results: Sequence[RunResult], judgements: Sequence[Judgement]
) -> list[RunResult]:
    """Merge judge scores onto the rows, leaving the raw rows on disk untouched.

    The judge's cost is deliberately NOT added to the row's `cost_usd`. That
    axis is what the variant spent; the judge is the instrument measuring it.
    """
    by_key = {(j.variant_id, j.task_id): j for j in judgements}

    merged: list[RunResult] = []
    for row in results:
        judgement = by_key.get((row.variant_id, row.task_id))
        if judgement is None or row.score is not None:
            merged.append(row)
            continue
        merged.append(
            RunResult(
                variant_id=row.variant_id,
                task_id=row.task_id,
                output=row.output,
                score=judgement.score,
                cost_usd=row.cost_usd,
                latency_ms=row.latency_ms,
                tokens_in=row.tokens_in,
                tokens_out=row.tokens_out,
                error=row.error or judgement.error,
                meta={
                    **row.meta,
                    "judged_by": judgement.judge_model,
                    "judge_prompt": judgement.judge_prompt,
                    "judge_label": judgement.label,
                    "judge_cost_usd": judgement.cost_usd,
                    "pending_scorer": None,
                },
            )
        )
    return merged


def read_judgements(directory: str | Path) -> list[Judgement]:
    path = Path(directory) / JUDGEMENTS_FILE
    if not path.is_file():
        return []
    return [
        Judgement(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def judge_spend(judgements: Sequence[Judgement]) -> float:
    """What the instrument cost. Reported, never charged to a variant."""
    return sum(j.cost_usd for j in judgements)


def _output_of(row: RunResult) -> Output:
    calls = tuple(
        ToolCall(name=c["name"], arguments=c.get("arguments") or {})
        for c in row.meta.get("tool_calls") or []
    )
    return Output(text=row.output, tool_calls=calls)


def _failed(row: RunResult, model: str, message: str) -> Judgement:
    return Judgement(
        variant_id=row.variant_id,
        task_id=row.task_id,
        label=None,
        score=None,
        judge_model=model,
        cost_usd=0.0,
        latency_ms=0.0,
        tokens_in=0,
        tokens_out=0,
        error=message,
    )


def _append(path: Path, judgement: Judgement) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(judgement), ensure_ascii=False) + "\n")
        handle.flush()


# --- judging a label set, for calibration ------------------------------------


@dataclass(frozen=True)
class ItemJudgement:
    """What the judge said about one item.

    Deliberately carries no human labels. Those belong to whoever published the
    label set -- NVIDIA's are CC BY-SA -- and this file is ours. The item_id
    joins the two back together at analysis time.
    """

    item_id: str
    label: str | None
    cost_usd: float
    latency_ms: float
    tokens_in: int
    tokens_out: int
    error: str | None = None


@dataclass(frozen=True)
class LabelSetJudgement:
    """The judge's labels over a label set, aligned with the humans'."""

    judge_labels: tuple[str, ...]
    ratings: Mapping[str, list[str]]
    spend_usd: float
    n_items: int
    n_unparseable: int
    n_failed: int
    per_item: tuple[ItemJudgement, ...] = ()
    judge_prompt: str = ""
    mode: str = "absolute"
    swapped: bool = False


def judge_labelset(
    labelset: LabelSet,
    provider: Provider,
    *,
    judge_model: str,
    judge_effort: str | None = None,
    style: str = TERSE,
    price_tables: Mapping[str, PriceTable] | None = None,
    run_date: date | None = None,
    record_path: str | Path | None = None,
    swap: bool = False,
) -> LabelSetJudgement:
    """Grade every item in a label set, then align with the human labels.

    Items the judge could not produce a label for are dropped from BOTH sides:
    a judge label and a human label have to describe the same item or the
    kappas are meaningless. How many were dropped is reported rather than
    absorbed, since a judge that often refuses to comply is itself a finding.

    `swap` presents pairwise responses in the opposite order. Models are known
    to favour a position rather than a response, and the annotators saw one
    fixed order, so agreement measured in a single order cannot separate "the
    judge agrees" from "the judge and the humans both preferred whatever came
    first". Running both orders and comparing is how that gets measured instead
    of assumed -- the same argument as reversing variant order to test whether
    a latency domination was real.
    """
    tables = price_tables if price_tables is not None else default_price_tables()
    price = tables[provider_for_model(judge_model, tables)].price_for(
        judge_model, run_date or date.today()
    )
    expectation = {"rubric": labelset.rubric, "labels": dict(labelset.labels)}

    kept: list[int] = []
    judge_labels: list[str] = []
    per_item: list[ItemJudgement] = []
    spend = 0.0
    unparseable = failed = consecutive = 0

    # Written as they land, for the same reason run rows are: the calls cost
    # money, and re-analysing what was already paid for should be free.
    record = Path(record_path) if record_path else None
    if record is not None and record.exists():
        record.unlink()

    def keep(entry: ItemJudgement) -> None:
        per_item.append(entry)
        if record is not None:
            with record.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
                handle.flush()

    for index, item in enumerate(labelset.items):
        if labelset.is_pairwise:
            outputs = tuple(reversed(item.outputs)) if swap else item.outputs
            prompt = build_pairwise_prompt(outputs, item.input, expectation, style)
        else:
            prompt = build_prompt(Output(text=item.output), item.input, expectation, style)

        system, _ = judge_prompt(labelset.mode, style)
        request = Request(
            model=judge_model,
            system=system,
            user=prompt,
            max_tokens=MAX_TOKENS[style],
            **_thinking(judge_effort),
        )
        try:
            completion = provider.complete(request)
        except ProviderError as exc:
            failed += 1
            consecutive += 1
            keep(ItemJudgement(item.item_id, None, 0.0, 0.0, 0, 0, error=str(exc)))
            if consecutive >= CONSECUTIVE_FAILURE_LIMIT:
                raise ValueError(
                    f"the judge failed {consecutive} calls in a row, so this is one thing "
                    f"wrong with every request rather than bad luck: {exc}"
                ) from exc
            continue
        consecutive = 0

        cost = price.cost_usd(
            tokens_in=completion.tokens_in,
            tokens_out=completion.tokens_out,
            cache_read_tokens=completion.cache_read_tokens,
            cache_write_tokens=completion.cache_write_tokens,
        )
        spend += cost

        try:
            label = parse_label(completion.text, expectation)
        except JudgeError as exc:
            unparseable += 1
            keep(ItemJudgement(item.item_id, None, cost, completion.latency_ms,
                               completion.tokens_in, completion.tokens_out, error=str(exc)))
            continue

        judge_labels.append(label)
        kept.append(index)
        keep(ItemJudgement(item.item_id, label, cost, completion.latency_ms,
                           completion.tokens_in, completion.tokens_out))

    if not kept:
        raise ValueError(
            f"the judge produced no usable label for any of {len(labelset.items)} items "
            f"({unparseable} unparseable, {failed} call failures). There is nothing to "
            "calibrate against."
        )

    ratings = {
        rater: [labelset.items[i].labels[rater] for i in kept] for rater in labelset.raters
    }
    return LabelSetJudgement(
        judge_labels=tuple(judge_labels),
        ratings=ratings,
        spend_usd=spend,
        n_items=len(kept),
        n_unparseable=unparseable,
        n_failed=failed,
        per_item=tuple(per_item),
        judge_prompt=prompt_fingerprint(labelset.mode, style),
        mode=labelset.mode,
        swapped=swap,
    )


def read_item_judgements(path: str | Path) -> list[ItemJudgement]:
    """Re-read a calibration's per-item labels. Re-analysing is free."""
    p = Path(path)
    if not p.is_file():
        return []
    return [
        ItemJudgement(**json.loads(line))
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def position_bias(
    forward: LabelSetJudgement, reversed_: LabelSetJudgement, mirror: Mapping[str, str]
) -> dict[str, Any]:
    """How often the verdict follows the position rather than the response.

    `mirror` maps each label to what it should become when the responses swap
    ("A" -> "B", a tie to itself). A judge with no position bias returns the
    mirrored label every time; the flip rate is how far from that it is.

    Reported, never corrected. Averaging the two orders would hide the bias
    inside a number that looks steadier than the judge actually is.
    """
    pairs = [
        (f.item_id, f.label, r.label)
        for f, r in zip(forward.per_item, reversed_.per_item, strict=False)
        if f.label is not None and r.label is not None and f.item_id == r.item_id
    ]
    if not pairs:
        raise ValueError("no item was judged usably in both orders")

    consistent = sum(1 for _, a, b in pairs if mirror.get(a) == b)
    return {
        "n_compared": len(pairs),
        "consistent": consistent,
        "flip_rate": 1.0 - consistent / len(pairs),
    }


def _thinking(effort: str | None) -> dict[str, Any]:
    """How the judge's reasoning is asked for.

    No effort means thinking off, which the OpenAI provider expresses as effort
    "none" -- and not every reasoning model accepts that value, so it is
    overridable rather than assumed. Substituting a different effort silently
    would change what the calibration measured.
    """
    return {"thinking": False} if effort is None else {"thinking": True, "effort": effort}
