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
3. **Never report LLM-judge scores as quality without a kappa.** An
   uncalibrated judge is an unvalidated instrument. Below kappa 0.6, refuse to
   report — do not emit a warning nobody reads.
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
uv run pytest       # 22 passing at M0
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

## Current state

M0 complete: `types.py`, `pareto.py`, `kappa.py`, 22 tests passing.
Not written: runner, suite loader, scorers, providers, reporting, CI gate.
Start at ROADMAP M1.
