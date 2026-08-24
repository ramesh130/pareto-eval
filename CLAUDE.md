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
uv run pytest       # 323 passing (M1-M4 done)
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
- **The provider's model-capability table is hand-maintained.** Haiku 4.5
  takes no `effort` and predates adaptive thinking; Fable 5 cannot disable
  thinking; only some models accept `xhigh`. Checked against the API docs on
  2026-08-19. A stale entry surfaces as a loud 400, never as a wrong number,
  which is why it is a short table and not a dated one like prices.
- **`thinking: false` is sent explicitly, never by omission.** Omitting
  `thinking` runs adaptive anyway on current models, so a variant declaring
  `thinking: false` would have measured a thinking run while the suite
  recorded otherwise.
- **Retries and server-side fallbacks are off, deliberately.** Retry backoff
  sleeps inside the measured call and would inflate p95; a fallback answers as
  a different model and the run would attribute its numbers to the one the
  variant named. Do not switch either on for "robustness".
- **No test may construct a live `AnthropicProvider`.** On a machine with
  credentials resolved it would make a real billed call. Provider tests inject
  a stub client; the CLI's live path is not covered end to end on purpose.
- **`calibrate()` and `human_baseline()` require an explicit `weights=`.**
  There is no default because ordinal distance is a judgement about the rubric,
  not a technical detail, and it moves the answer: the same real 3-rater data
  gives a baseline of 0.410 unweighted, 0.477 linear, 0.523 quadratic.
  `cohens_kappa()` still defaults to unweighted, which is correct for nominal
  pass/fail; the demand sits at the calibration layer where the scale becomes
  an assumption.
- **The chart encodes latency as mark AREA, not radius.** A circle twice as
  wide reads as four times as big, so putting the value on the radius silently
  quadruples the claim. `r = sqrt(latency)`, with a test pinning it.
- **Dominated points are greyed, never dropped from the chart.** Removing them
  hides the comparison that justifies the frontier. Grey is a de-emphasis role,
  which is why the chart carries one hue rather than two.
- **The report is the chart's accessibility channel.** The SVG is static, so it
  has no tooltips; every number it encodes is in the markdown table beside it,
  and every point is directly labelled so identity never rests on colour.
- **The correlation screen's 0.80 is a borrowed convention and is labelled
  one.** On our own data it rejects a judge whose correlation with the humans
  (0.652) beats the humans' correlation with each other (0.537) -- the same
  failure as an absolute kappa gate. `CorrelationResult.threshold_exceeds_humans`
  exists to make that visible; do not quietly treat the screen as authoritative.
- **A label set declares how its annotations were produced, and calibration
  refuses anything but `independent`.** HelpSteer3 releases only the three
  most-agreeing annotators of three-to-five, which is selection on the very
  quantity a baseline measures: its raters agree on the winner 98.8% of the
  time where the literature says ~80%, sigma collapses to 0.005, and every
  judge reads as dozens of deviations below an unreachable standard. `unknown`
  is the default and is NOT a synonym for fine.
- **Pairwise and absolute judging are separate modes.** Different prompt
  template, and the mode is part of a label set's content hash, so a
  calibration of one cannot license the other. Scoring one answer against a
  rubric and choosing between two are different skills.
- **Position bias is reported, never averaged away.** Models favour a position
  as well as a response. `--position-bias` re-judges with the responses swapped
  and reports the flip rate; averaging the two orders would hide the bias
  inside a steadier-looking number. A pairwise label set declares a `mirror`
  map for this, and mirroring twice must return the original.
- **A suite declares which calibration it accepts (`judge: labelset:`).**
  Matching the judge model only proves the same instrument was used; it says
  nothing about whether that instrument was validated for THIS kind of task.
  `aggregate()` refuses judge-scored rows from a suite that declares nothing,
  and refuses a calibration measured on another label set or with a different
  weighting. Running and judging to inspect labels still work without it --
  only turning judgements into an operating point needs the declaration.
- **A calibration licenses the judge it measured, and no other.**
  `aggregate()` refuses a calibration whose `judge_model` differs from the rows'
  `judged_by`, refuses one carrying no provenance at all, and refuses one whose
  `judge_prompt` fingerprint differs. Calibrating one judge and then judging
  with another used to pass silently.
- **The judge's prompt template is provenance.** The rubric belongs to the
  suite and is covered by its hash; `PROMPT_TEMPLATE` and `JUDGE_SYSTEM` belong
  to the harness, and editing them changes every judgement while changing
  nothing a run otherwise records. `prompt_fingerprint()` pins them.
- **A calibrated judge is not a neutral one.** Calibration shows agreement with
  humans on fixed outputs; it cannot show a judge is impartial between the
  candidates it is ranking, because calibrating never exercises that. The
  report declares a judge/candidate vendor overlap; see ROADMAP "Open: judge
  neutrality".
- **A calibration is bound to a judge model AND a label set.** Calibrating
  Haiku on TechQA rubrics licenses nothing for another model or another kind of
  task. `calibration.json` records both, and a label set's fingerprint hashes
  its CONTENT, not its file bytes -- byte hashing made reindentation look like
  a different data set.
- **Label sets are fetched, never vendored.** NVIDIA's data is CC BY-SA 4.0
  and this repo is MIT. A label set is an input to a run, not a test fixture,
  so `scripts/fetch_judges_verdict.py` downloads it into gitignored `labels/`.
  Tests use inline fixtures and still touch no network.
- **`llm_judge` is deferred: it cannot score inline.** A run whose suite
  uses it persists rows with `score=None`, writes no points.json, and reports
  `awaiting_judgement`. `pareto-eval judge <run dir>` fills the scores into a
  separate `judgements.jsonl`; the raw rows on disk are never rewritten.
- **The judge's cost is the instrument's, not the variant's.** It is recorded
  on the judgement and in `meta["judge_cost_usd"]`, and deliberately never
  added to the row's `cost_usd` -- charging a variant for the thing measuring
  it is the same error as charging it for the warm-up call.
- **The gate refuses to act on axes it cannot support.** A latency-only
  domination never fails a build (execution order biases that axis), nor does
  one involving a non-deterministic variant (one draw against another), nor a
  quality drop where the judge shares a vendor with what it graded. Each is a
  measurement, not a caution -- see ROADMAP "Parked". A gate that set
  everything aside reports `acted_on_nothing` rather than passing quietly.
- **The gate compares committed artifacts, never a live eval.** Fork pull
  requests get no secrets on a public repo, and `pull_request_target` runs
  untrusted code with them. `candidates/` and `baselines/` are committed;
  `runs/` is not.
- **z decides the verdict; it is not what gets reported.** sigma is the spread
  of three pairwise human kappas however many items there are, so the direction
  survives a poor sigma and the magnitude does not. Printed output carries the
  judge's kappa and the human baseline with its spread; z is recorded in
  `calibration.json` and shown only with `--show-z`. No verdict reason quotes
  one.
- **The judge's verdict travels onto the operating point and into the
  report.** Non-negotiable #3 requires super-consistency to be reported WITH
  the flag; the flag lived only in calibration.json, so a reader of a frontier
  could not tell a typical judge from one that may be flattening ambiguity.
  `aggregate()` stamps `judge_verdict` and the report says it.
- **`aggregate()` refuses judge-scored rows without a passing calibration**,
  and refuses `score=None` rows outright. An unscored row is not a zero: it
  means nobody has looked yet. This is what makes the kappa gate load-bearing
  rather than advisory.
- **Scorers take an `Output`, not a string.** `types.Output` carries text and
  tool calls, and is deliberately not the provider's `Completion` -- scorers
  must not depend on the provider layer, and `Output` is the serialisable
  subset that can be rebuilt from a persisted row, so re-scoring without
  re-running stays possible.
- **Weighted kappa needs an explicit `categories` order.** Label strings
  carry no order and `sorted()` would rank "high" below "low", so weighting
  without it raises. Note the non-obvious property pinned in the tests: with
  only two labels IN USE the weight cancels algebraically, so no declared
  scale, however wide, changes the answer.
- **Execution order still biases the latency axis. A latency-only domination
  may not be real.** Variants run variant-major, so the same one always takes
  the first slot and pays whatever ramp remains after the warm-up. Measured on
  three live runs of two identical configurations: pooled by position, first
  slot 1396ms vs second 944ms; reversing the variant order flipped which point
  the tool called dominated. Do not trust a domination that rests only on
  latency on a short suite until this is fixed -- see ROADMAP "Parked".
- **A warm-up call per provider is discarded before measuring**, persisted as
  a row with `meta["warmup"]` and filtered out by `aggregate()`. It is kept on
  disk because it cost money and no spend should be missing from the raw rows;
  it is filtered in `aggregate` rather than in the runner so re-aggregating
  from disk cannot fold it back in. It doubles as a preflight.
- **Model -> provider routing comes from the price tables, not a prefix
  map.** A model is routed to whichever vendor's table prices it, so adding a
  provider means adding its priced models and nothing else. A model priced by
  two vendors is an error rather than a guess.
- **OpenAI calls set `store=False`.** The Responses API retains responses
  server-side by default, which would put an eval's prompts and every model
  output into vendor-side storage as a side effect of measuring. Do not drop it.
- **OpenAI has no separate thinking switch.** Reasoning *is* the effort knob,
  so `thinking: false` maps to effort `none` and `thinking: true` requires an
  explicit effort rather than an invented default.
- **`.env` is allowlisted to credential variables, deliberately.** A file
  setting `ANTHROPIC_BASE_URL` would point every call at another endpoint, and
  `ANTHROPIC_PROFILE` could select a different organisation, while the run
  manifest still recorded `"provider": "anthropic"`. Both are ignored and
  named in the run output. Do not widen `CREDENTIAL_KEYS` for convenience.
- **`.env` never overrides an already-set variable**, or a forgotten file
  silently beats the key just exported and nothing explains why. An empty
  value is skipped too: an empty `ANTHROPIC_API_KEY` still outranks an
  `ant auth login` profile, so copying `.env.example` unfilled would otherwise
  disable working credentials.
- **A `--dry-run` point is not a result.** The fake provider answers with a
  marker string, so quality is 0 because nothing was answered. Points carry
  `meta["dry_run"]`; anything that compares runs must check it.

## Current state

M1 complete, two providers. 205 tests passing, none touching the network and none requiring
the `anthropic` extra to be installed.

Written: `types.py`, `pareto.py`, `kappa.py`, `pricing.py`, `suite.py`,
`aggregate.py`, `runner.py`, `cli.py`, `providers/{base,fake}.py`,
`scorers/{__init__,exact_match}.py`, `providers/anthropic.py`.

`pareto-eval run suites/smoke --dry-run` runs the whole pipeline with no API
key; `uv sync --extra anthropic` plus a key runs it live. `pareto-eval
baseline` freezes a frontier and `pareto-eval gate` compares against it. Not written: the M2
scorers (`tool_call` and `llm_judge` are declared in the registry and refuse
to run), reporting, CI gate.

Start at ROADMAP M2.
