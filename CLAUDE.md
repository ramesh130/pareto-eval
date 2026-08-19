# pareto-eval — working notes for AI sessions

Read this before writing code. `ROADMAP.md` says what to build next;
`DESIGN.md` says why the architecture is shaped this way.

## What this is

A multi-axis evaluation harness for LLM agents. Quality, cost, and latency are
reported together as a Pareto frontier instead of collapsed into one score.
The framing is borrowed from rate-distortion curves in video compression.

## Non-negotiables

These are the decisions that make the project worth building. Do not quietly
revise them; if one seems wrong, say so and argue it rather than changing it.

1. **Never collapse the three axes into a single scalar.** No weighted
   composite "overall score". The entire premise is that the trade-off is the
   result. A weighted sum is exactly the mistake this tool exists to correct.
2. **A dominated point and a trade-off are different outcomes.** Dominated
   (worse on every axis) fails CI. A trade (better on one, worse on another)
   gets reported, never auto-failed. Collapsing these makes the gate useless.
3. **Never report LLM-judge scores as quality without a kappa, and never
   treat a higher kappa as automatically better.** An uncalibrated judge is an
   unvalidated instrument. Calibration is three-valued, measured against a
   human-human baseline computed from our own labels rather than a borrowed
   constant — `z = (kappa_judge - mu_human) / sigma_human` over the pairwise
   human-human kappas:
   - `z < -1` **below baseline** — refuse to report. Not a warning nobody reads.
   - `|z| < 1` **human-like** — report.
   - `z > 1` **super-consistent** — report the scores *and* the flag. A judge
     that agrees with humans more than humans agree with each other may be
     flattening ambiguity those humans legitimately disagree about. Whether
     that is reliability or oversimplification is unresolved in the
     literature; do not resolve it on the user's behalf.

   This needs **at least 3 raters**: `sigma_human` is the spread of the
   pairwise human-human kappas, and at 2 raters there is one pair and it is
   zero. With fewer than 3, fall back to the absolute Landis & Koch floor of
   0.6 and label the result explicitly degraded — it is a convention, not a
   measurement. See `docs/related-work.md`.
4. **Latency is p95, never mean.** Means hide the tail that actually hurts.
5. **Model prices live in a versioned table with an `as_of` date, never
   inline.** A stale hardcoded price silently corrupts every historical
   comparison, and the corruption is invisible.
6. **Always persist raw `RunResult` rows before aggregating.** Re-running costs
   real money; re-aggregating is free. Never make the raw rows unrecoverable.
7. **Suites are versioned data.** Changing tasks changes what the numbers mean.
   Every run records the suite version.

## Style

- Python ≥3.11, standard library first. Current runtime deps: `pyyaml` only.
- Managed with uv. Add dependencies via `uv add`, never by editing the lockfile.
- Type hints everywhere; `from __future__ import annotations` at the top.
- Frozen dataclasses for value types.
- Comments explain **why**, not what. The existing modules set the bar — match
  their density, and skip the comment when the code already says it.
- Errors are loud and specific. `raise ValueError` with the offending value in
  the message; never return a misleading default.
- Tests are behavioural: name the property, not the function. Every bug fixed
  gets a regression test first.

## Testing

```bash
uv sync             # .venv from uv.lock; installs the package + dev group
uv run pytest       # 117 passing at M1
uv run ruff check .
```

**uv is the only supported workflow.** Do not add `pip install` steps, a
`requirements.txt`, or a hand-rolled venv. Dependencies change through
`uv add` / `uv add --dev`, which updates `pyproject.toml` and `uv.lock`
together -- never hand-edit the lockfile. `uv.lock` is committed on purpose:
this is a tool, and reproducing an exact eval environment matters when the
numbers are the deliverable.

No test may require an API key or network. Provider calls get faked at the
`providers/base.py` boundary — that boundary exists for testability as much as
for pluggability.

## Landmines

- **`frontier()` on a single point runs no comparison.** A malformed point once
  passed silently because nothing compared it; `_assert_axes_present` now
  validates up front. Keep validation independent of comparison count.
- **Equal points do not dominate each other** — both stay on the frontier. This
  is deliberate. Two configurations reaching the same operating point is a real
  result, not a tie to break arbitrarily.
- **Cohen's kappa is undefined when expected agreement is 1.0** (one label used
  exclusively by both raters). Handled explicitly in `kappa.py`; do not
  "simplify" that branch away.
- **Unweighted kappa treats every disagreement as equally wrong.** Fine for
  pass/fail. Wrong for ordered labels — that needs weighted kappa, not
  currently implemented.

- **Nearest-rank p95 excludes the single worst sample once n >= 20.** On a
  20-task suite p95 is rank 19, so one freak-slow task sits above the line.
  This is what a percentile is, not a bug -- `latency_max_ms` and `p95_rank`
  are recorded alongside it so nobody has to guess. Do not "fix" it by
  interpolating: an interpolated p95 reports a latency that never occurred.
- **The price table expires.** `stale_after` in `prices/anthropic.yaml` makes
  lookups raise once passed. That is deliberate -- extend it by re-verifying
  the rates against the source, never by editing the date alone.
- **Model ids are exact and undated.** `claude-haiku-4-5`, not
  `claude-haiku-4-5-20251001`. A dated id looks close enough to work and
  prices nothing, which would silently zero a whole variant's cost axis.
- **`aggregate()` refuses a run containing an errored task.** Scoring the
  error 0.0 would turn an infrastructure failure into a quality regression;
  dropping it would build the point from a different task set than the other
  variants used. Neither is detectable downstream.
- **A `--dry-run` point is not a result.** The fake provider answers with a
  marker string, so quality is 0 because nothing was answered. Points carry
  `meta["dry_run"]`; anything that compares runs must check it.

## Current state

M1 complete except the live provider. 117 tests passing, all offline.

Written: `types.py`, `pareto.py`, `kappa.py`, `pricing.py`, `suite.py`,
`aggregate.py`, `runner.py`, `cli.py`, `providers/{base,fake}.py`,
`scorers/{__init__,exact_match}.py`.

`pareto-eval run suites/smoke --dry-run` runs the whole pipeline with no API
key. Not written: `providers/anthropic.py` (ROADMAP M1, last item), the M2
scorers (`tool_call`, `llm_judge` are declared in the registry and refuse to
run), reporting, CI gate.

Start at `providers/anthropic.py`, then ROADMAP M2.
