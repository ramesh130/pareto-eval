# pareto-eval

Multi-axis evaluation for LLM agents. Quality, cost, and latency are reported
together as a **Pareto frontier** instead of collapsed into a single score.

> **Status: complete and honest about its limits.** The runner, two providers,
> three scorers, the judge-calibration gate, reporting and the CI gate are all
> implemented and tested. What it deliberately cannot do yet is written down in
> [`docs/writeup.md`](docs/writeup.md); the judgement calls behind the design
> are in [`docs/decisions.md`](docs/decisions.md).

## The problem

Agent evaluations are usually reported as one number: *"87% on the suite."*
That number hides the two axes that decide whether a system can actually ship.
A configuration scoring two points higher for five times the cost is not an
improvement, but a scalar score records it as one.

## The approach

This is a solved problem in video compression. A codec is never judged on
quality alone -- it is judged on a **rate-distortion curve**, quality plotted
against bitrate. One codec beats another when its curve sits above the other's.
The decision is made on the curve, never on a point.

`pareto-eval` applies that directly. Every configuration becomes an operating
point in (quality, cost, latency) space. A point is **dominated** when another
is at least as good on every axis and strictly better on at least one -- there
is no reason to ever choose it. What survives is the frontier: the set of
genuinely defensible configurations, each a real trade-off rather than a loss.

## A real result

Four models, fifteen exact-match tasks, under a cent of API spend:

| variant | quality | cost | p95 latency | frontier |
|---|---:|---:|---:|:--:|
| `nano` (gpt-5-nano) | 0.933 | $0.00078 | 4197 ms | no |
| `4o-mini` | 0.800 | $0.00023 | 2873 ms | **yes** |
| `luna` (gpt-5.6-luna) | **1.000** | $0.00071 | **1992 ms** | **yes** |
| `terra` (gpt-5.6-terra) | 1.000 | $0.00726 | 2814 ms | no |

`terra` costs **ten times** `luna`, scores the same and is slower — dominated,
so there is no budget under which it is the right pick. `4o-mini` has the worst
quality and survives anyway, because nothing beats it on price. A single score
would have called `luna` and `terra` equal winners and hidden the 10x.

Full write-up, including what went wrong: **[`docs/writeup.md`](docs/writeup.md)**.

## Two things most harnesses skip

**1. The regression question is wrong.** "Did quality drop?" misses the change
that raised quality while tripling cost. The right question is *"did this fall
behind the frontier we already had?"* -- which is what the CI gate asks.

**2. An uncalibrated judge is an unvalidated instrument.** Harnesses that use
an LLM judge and report its scores as ground truth inherit every bias it has.
`pareto-eval` measures judge-versus-human agreement with **Cohen's kappa**,
corrected for chance. On a suite that is 90% pass, a judge that blindly answers
"pass" scores 90% raw agreement and a kappa of 0.0 -- correctly identified as
worthless. Reporting kappa is the difference between "the judge said 87%" and
"the judge said 87%, and it agrees with me at kappa 0.71."

## Quickstart

Managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync          # creates .venv, installs the package and dev group from uv.lock
uv run pytest
uv run ruff check .

# The whole pipeline, offline: no API key, no network, nothing billed.
uv run pareto-eval run suites/smoke --dry-run
```

To run it for real:

```bash
uv sync --extra anthropic     # SDKs are optional extras; tests never need them
export ANTHROPIC_API_KEY=...  # or `ant auth login`
uv run pareto-eval run suites/smoke

uv sync --extra openai        # or the other vendor
export OPENAI_API_KEY=...
uv run pareto-eval run suites/smoke-openai
```

A suite names models; the harness routes each one to whichever vendor's price
table prices it, and builds only the providers the selected variants need. One
run can therefore put Claude and GPT variants on the **same frontier** — which
is the comparison a single quality score cannot express.

```bash
uv run pareto-eval report runs/<id>     # writes report.md + frontier.svg
```

A local `.env` works too (see `.env.example`): it is read when present, but
only credential variables and never over one already set, so an exported key
always wins over a stale file. What it did is printed at the top of the run.
**In CI, pass secrets as environment variables instead** — Actions injects them
directly, whereas a file on a runner outlives the step that wrote it and can be
swept into an artifact where log masking does not reach.

A dry run answers every task with a marker string, so quality is zero because
nothing was answered -- not because a model did badly. The output says so, and
the points carry `meta["dry_run"]`, because fake numbers become
indistinguishable from real ones the moment they are written to disk.

```python
from pareto_eval import OperatingPoint, frontier, cohens_kappa

points = [
    OperatingPoint("cheap",     {"quality": 0.70, "cost_usd": 0.10, "latency_p95_ms": 500}),
    OperatingPoint("balanced",  {"quality": 0.85, "cost_usd": 1.00, "latency_p95_ms": 800}),
    OperatingPoint("dominated", {"quality": 0.60, "cost_usd": 0.50, "latency_p95_ms": 900}),
]
[p.variant_id for p in frontier(points)]   # ['cheap', 'balanced']

cohens_kappa(["pass"] * 9 + ["fail"], ["pass"] * 10)
# kappa=0.000 (slight) observed=0.900 expected=0.900 n=10
```

## Layout

| Path | What |
|---|---|
| `src/pareto_eval/pareto.py` | Dominance and frontier. The core idea. |
| `src/pareto_eval/kappa.py` | Judge calibration. |
| `src/pareto_eval/types.py` | Axes, operating points, run results. |
| `src/pareto_eval/pricing.py` | Dated price table. Why cost is re-derivable. |
| `src/pareto_eval/envfile.py` | Local `.env` credentials, allowlisted. |
| `src/pareto_eval/suite.py` | Suite loading, validation, content hash. |
| `src/pareto_eval/aggregate.py` | mean / sum / p95. Pure, no provider. |
| `src/pareto_eval/runner.py` | Suite executor and run persistence. |
| `src/pareto_eval/scorers/` | exact_match, tool_call, and the deferred llm_judge. |
| `src/pareto_eval/providers/` | The seam, the fake, and the Anthropic + OpenAI adapters. |
| `src/pareto_eval/report/` | Markdown report + static SVG frontier chart. |
| `src/pareto_eval/gate.py` | The CI gate, and what it refuses to act on. |
| `src/pareto_eval/calibration.py` | The three-valued judge gate. |
| `src/pareto_eval/correlation.py` | The relative correlation screen. |
| `suites/smoke/` | Runs end to end today. What the demo and CI use. |
| `suites/smoke-openai/` | The same tasks against OpenAI, for comparison. |
| `suites/frontier/` | 15 tasks hard enough to separate models. The real result above. |
| `suites/example/tasks.yaml` | Suite format reference — every scorer, tools, a judge. |
| `src/pareto_eval/judge.py` | The separate, separately-billed judging pass. |
| `DESIGN.md` | Architecture and rationale. |
| `docs/writeup.md` | What was found, and what it still cannot do. |
| `docs/decisions.md` | Judgement calls, with what forced each one. |
| `docs/related-work.md` | How this differs from the papers and tools it borrows from. |

## Licence

MIT.
