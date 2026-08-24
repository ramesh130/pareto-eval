# Roadmap

Ordered by dependency. Each milestone ends with something demonstrable --
nothing here is worth building if it cannot be shown working.

## ✅ M0 — Core (done)

- [x] `types.py` — axes, operating points, run results
- [x] `pareto.py` — dominance, frontier, `dominated_by`
- [x] `kappa.py` — Cohen's kappa with chance correction
- [x] 22 tests, all passing

## ✅ M1 — Runner (done)

Goal: `pareto-eval run suites/smoke` produces real operating points.

- [x] `pricing.py` + `prices/anthropic.yaml` — dated price periods, `as_of`
      and `stale_after`. Sonnet 5's introductory rate reverting on 2026-09-01
      is the worked example: an August run and a September run cost different
      amounts and both are right
- [x] `suite.py` — load and validate `tasks.yaml`; fail loudly on a malformed
      suite rather than silently skipping tasks. Carries a content hash over
      the suite text *and* its prompts, because the failure that actually
      happens is editing a task and not bumping the version
- [x] `providers/base.py` — the interface a second provider would implement,
      with latency timed in one place so every provider measures the same span
- [x] `providers/fake.py` — in-package, so `--dry-run` exercises the same seam
      the tests do
- [x] `scorers/exact_match.py` — normalisation is declared per task, never
      assumed; the quiet lowercase is how an eval rewards a wrong answer
- [x] `scorers/__init__.py` — registry, so unknown scorers and missing
      expectation fields are caught before anything is spent
- [x] `aggregate.py` — pure, no provider. quality = mean task score; cost =
      **sum** across the suite; latency = **p95, nearest-rank** (means hide
      exactly the tail that hurts in production). Refuses to build a point
      from a run containing an errored task
- [x] `runner.py` — execute variants × tasks, persist raw `RunResult`s to
      `runs/{timestamp}/` **as they land**, then aggregate
- [x] `cli.py` — the entry point `pyproject.toml` already declared and that
      did not exist
- [x] `suites/smoke/` — exact-match only, so there is something that runs end
      to end before M2's scorers exist
- [x] `providers/anthropic.py` — token counts from `usage`, cost from the
      dated price table. Retries off, so backoff sleep cannot land inside the
      measured latency; server-side fallbacks off, so a run can never
      attribute one model's numbers to another. Unsupported knobs (effort on
      Haiku, adaptive thinking on a model that predates it) are refused before
      the call, and missing credentials are caught when the provider is built

**Demo:** `pareto-eval run suites/smoke --dry-run` runs the pipeline offline;
`uv sync --extra anthropic` plus a key runs it live. 146 tests, none of which
touch the network or need the SDK installed.

## M2 — Scorers and calibration

Design recorded in `docs/related-work.md`; see CLAUDE.md non-negotiable #3.

- [x] `scorers/tool_call.py` — correct tool, correct arguments. Binary: wrong
      tool and right-tool-wrong-arguments are different failures, so folding
      them into partial credit would be the very collapse this project exists
      to avoid. The calls the model actually made are persisted on the row, so
      the distinction survives. Suites declare `tools:` at suite level, and a
      task expecting an undeclared tool is rejected at load
- [x] `scorers/llm_judge.py` — rubric-driven, returns a label from a closed
      vocabulary. A reply outside it is an error, not a value to round off
- [x] `pareto-eval judge runs/{id}` — a separate, separately-billed pass over
      the persisted rows. The judge's cost is the instrument's, recorded in
      `judgements.jsonl` and never charged to a variant's cost axis. The judge
      model is pinned and recorded on every judgement
- [x] `labels/` — a label set is items with an output plus several humans'
      labels, independent of `runs/`, so a released dataset can stand in for
      labels nobody has time to produce. `scripts/fetch_judges_verdict.py`
      converts NVIDIA's 200 TechQA items (3 independent raters, ordinal
      0/0.5/1). Fetched, not vendored: the data is CC BY-SA 4.0 and this repo
      is MIT, and a label set is a run input rather than a test fixture
- [x] Pairwise judging mode — `llm_judge` compares two responses as well as
      scoring one. Separate prompt, separate label-set mode, and the mode is
      part of the set's content hash so a calibration of one cannot license the
      other. `--position-bias` re-judges with the responses swapped and reports
      the flip rate rather than averaging it away
- [x] `scripts/fetch_helpsteer3.py` — `nvidia/HelpSteer3` preference split:
      38,459 items, exactly 3 annotators each, ordinal, three domains,
      CC-BY-4.0. Sixty times the item count the sampling measurement asked for
- [ ] Our own rubrics' labels, **with at least 3 raters**. Tedious, and the
      entire credibility of the judge rests on it. Three is not a preference:
      `sigma_human` is the spread of the pairwise human-human kappas and is
      what the z-score divides by, so at 2 raters there is one pair, sigma is
      0, and the statistic does not exist. **How many items is now an open
      question, not ~50** — see "Parked", where the measurement says 50 leaves
      the noise three times wider than the decision band
- [ ] Weighted kappa in `kappa.py` — the judge scale is ordered (0, 0.5, 1.0)
      and unweighted kappa treats "off by one" as identically wrong to "off by
      two". Prerequisite for reproducing anyone's published baseline, since a
      variant mismatch would be our bug reported as a finding
- [ ] Human-human baseline and z-score classification: below-baseline /
      human-like / super-consistent
- [x] `pareto-eval calibrate` — grades a label set with the judge, reports
      the verdict, the baseline, the per-rater kappas and the rater count, and
      writes `calibration.json`. The record is bound to the judge model AND the
      label set, so a calibration cannot be quietly reused to license a judge
      on work it was never measured against
- [x] **Gate on the verdict, not on an absolute number.** `aggregate()`
      refuses to build an operating point from judge-scored rows unless a
      calibration permitting it is supplied. Not a warning beside the number —
      no number. Super-consistent still reports, with the flag attached
- [ ] Degraded path: with fewer than 3 raters there is no baseline to measure
      against, so fall back to the absolute 0.6 floor and say plainly that it
      is a convention rather than a measurement
- [x] Two-step filter: Pearson r before kappa. Shown with our own numbers, and
      the result went the other way from the paper's: on our data the borrowed
      0.80 threshold rejects a judge (r=0.652) that correlates with the humans
      better than they correlate with each other (0.537). The screen reports
      the human ceiling alongside and says so when the threshold exceeds it.
      Whether the screen should be relative rather than absolute is now an open
      question -- see docs/related-work.md
- [x] Validate the kappa implementation against **hand-derived** worked
      examples. Originally this was to reproduce NVIDIA's 0.801 baseline; that
      is not possible, because the annotations behind it were not released —
      only 200 of the 1,994 annotated items are public, all from one source
      dataset. Nothing to vendor, so the CC BY-SA licence question does not
      arise. See docs/related-work.md
- [ ] Domain calibration labels — our tasks, our rubrics, 3 raters. Generated
      by hand when needed. **Required before any judge score reaches the
      quality axis**; the gate refuses until it exists

**Demo:** a calibration report showing the verdict, the human baseline it was
measured against, and where judge and human diverge.

## ✅ M3 — Reporting (done)

- [x] `report/markdown.py` — frontier table, and every dominated variant named
      with what beat it AND on which axes. Trade-offs are listed without being
      ranked, since ranking them needs the weighted composite this refuses to
      compute. The table doubles as the chart's accessibility channel
- [x] `report/chart.py` — quality-vs-cost SVG, frontier joined, dominated points
      greyed rather than dropped. Latency rides in the mark AREA, not the radius,
      so the third axis is on the same chart without overstating itself. Static
      SVG with no script, so it survives a markdown file, a README or a PDF, and
      it carries both light and dark themes
- [x] `pareto-eval report runs/{id}` — reads points.json, or re-aggregates
      from the raw rows when a judged run has none yet

**Demo:** the chart. This is the artifact that goes in the write-up.

## ✅ M4 — CI gate (done)

Where the dominated-versus-trade-off distinction stops being an argument and
starts blocking a merge. This is the milestone the project exists for.

**Failing a build is a strong action.** Every rule below exists because we
measured something that would otherwise make the gate fail wrongly, and a gate
that fires on an artefact is worse than no gate — it teaches people to ignore
it. So the shape is: compare the frontiers, and refuse to act on any axis this
instrument cannot currently support.

### The core

- [x] `baselines/` — a committed frontier to compare against
- [x] `gate.py` and `pareto-eval gate` / `pareto-eval baseline` — fail when the candidate is dominated by a baseline point;
      exit non-zero naming **which** point beat it and **on which axes**.
      "Regression detected" is not actionable
- [x] Distinguish *dominated* (fail) from *trade-off* (report, never fail).
      A change that raises quality while tripling cost is a trade for a human
      to accept or refuse, not a regression — and a change that trades a point
      of quality for a tenfold cost cut must not be blocked

### What the gate must refuse to act on

Each of these is measured, not hypothetical; see "Parked" below for the numbers.

- [x] **Never fail on a latency-only domination.** Variants run variant-major,
      so the first slot pays whatever ramp survives the warm-up. Reversing the
      variant order flipped which point the tool called dominated; pooled over
      three runs the first slot measured 1396 ms against 944 ms. Until
      execution order is fixed, a domination resting only on latency is
      reported and never fails a build
- [x] **Never fail on a difference involving a non-deterministic variant.**
      A variant sampling at temperature > 0 moves between runs with no code
      change, so the gate would be comparing one draw against another. The
      proper fix is repetitions per variant and a comparison of distributions;
      until then such differences are reported. Proposed, not settled
- [x] **Never fail on a quality difference the judge may have caused.** When
      the judge shares a vendor with a variant under test, self-preference bias
      lands on the deciding axis and calibration cannot detect it, because
      calibrating never exercises it. The report already declares this; the
      gate has to decline to act on it
- [x] A gate that can act on nothing should say so plainly rather than passing
      quietly. "No axis this run can support" is a result, not a success

### What the gate must refuse to compare

- [x] **Refuse across a judge-provenance mismatch.** Judge choice moves the
      quality axis, so a candidate judged by one model is not comparable to a
      baseline judged by another — the swap presents as a regression or masks
      one. Refuse rather than warn, on the same argument as `uv sync --locked`
      failing on a stale lockfile. `aggregate()` already refuses a calibration
      that does not belong to the rows it is shown, including a changed judge
      prompt and a different label set; the gate needs the same check between
      two runs
- [x] **Refuse across a suite-version mismatch.** Suites are versioned data and
      carry a content hash over their tasks and prompts. Two frontiers built
      from different suites are not comparable, and the hash is what catches
      the version nobody bumped
- [x] **Refuse across a price-table mismatch.** The cost axis is only
      comparable at like rates; Sonnet 5's introductory price reverting on
      2026-09-01 is enough to move a frontier on its own

### Where it runs

- [x] `.github/workflows/eval.yml` — **gate on committed run artifacts, not on
      a live eval.** Fork pull requests receive no secrets on a public repo, so
      a gate that has to call the API cannot run on the main contribution path,
      and `pull_request_target` (which would get secrets) runs untrusted code
      with them. Raw `RunResult` rows are already persisted and re-aggregating
      is free, so the gate compares a committed candidate against the committed
      baseline with no credentials, no network and a deterministic result.
      Live runs stay deliberate: `workflow_dispatch`, push to `main`, or behind
      a label — never once per push, where the spend is unbounded

### Sequencing

~~**Settle the DeepEval question first.**~~ Settled — decisions.md entry 8. The gate reads `points.json`,
`results.jsonl` and the manifest. If scoring moves to DeepEval that shape
changes and the gate gets written twice. It is the cheapest open decision and
it gates the most expensive remaining work.

**Demo:** a PR that raises quality while tripling cost, correctly flagged as a
trade rather than merged as a win — on an `exact_match` or `tool_call` suite.
Not a judge suite: without three independent raters on our own rubrics there is
no calibration, so a judge-scored run produces no operating point and the gate
has nothing to compare. That is the gate working, and it means the headline
demo runs on quality and cost, with latency reported but never decisive.

## Settled: not building on DeepEval yet

Decided 2026-08-24 — `docs/decisions.md` entry 8. A "not now", not a "no".

Almost every DeepEval metric is an LLM judge, so under our gate they all become
deferred judges producing no operating point until calibrated. The integration
would deliver zero usable metrics while adding roughly 25 runtime dependencies
and default-on telemetry. It does not touch the binding constraint, which is
labels. Revisit when calibration labels exist.

**M4 is therefore unblocked**: the gate reads our own artifacts and gets
written once.

## ✅ M5 — Write-up (done)

- [x] Run a real frontier across 3-4 models on a real suite — `suites/frontier`,
      four OpenAI models over 15 exact-match tasks, under a cent
- [x] Post: `docs/writeup.md` — the codec analogy, the frontier, the kappa
      argument, real numbers, and eight findings that are mostly about the
      measurements rather than the models
- [x] README updated with actual results

## Open: judge neutrality

Pairwise judging now exists, which is where self-preference bias can actually
be measured -- an absolute judge scoring one output against a rubric never
chooses between candidates, so it cannot exhibit the bias at all. The remaining
work is to use it: run a judge over pairs where one response is from its own
family and one is not, and see whether the preference moves.

### Measured first: gpt-5.6-luna has a substantial POSITION bias

Before self-preference, the plainer bias. 597 HelpSteer3 items judged twice,
once in each order, $0.48 total:

| | picked whichever response was shown FIRST |
|---|---|
| original order | 60.6% |
| swapped order | 58.3% |

A position-neutral judge's two rates sum to about 100%. These sum to 118.9% --
an excess of roughly 19 points toward position. On **22.3% of items the judge
reversed which response it preferred purely because the two changed places**.

The verdict flipped outright on 53.1% once magnitude is counted, though that
overstates it: the judge picks the same WINNER as Annotator_1 on 79.9% of
items. It is fair at direction and poor at margin, which is what an ordinal
kappa punishes hardest, and it explains the r=0.633 against a human baseline of
0.899 better than "the judge is bad" does.

Two consequences:

- The single-order calibration number is contaminated. Some of that 0.633 is
  the judge and the annotators both favouring what came first, since the
  annotators saw one fixed order too. Agreement measured in one order cannot
  separate those.
- Using this judge to rank variants pairwise would make the ORDER OF THE
  VARIANTS affect which one wins. That is the same defect as the parked
  execution-order bias on the latency axis, arriving on the quality axis.

The gate already refuses this judge. What is unresolved is whether a
position-bias threshold should be part of the gate rather than a separate
diagnostic -- a judge could pass correlation and kappa while still flipping on
a fifth of items, and nothing currently stops it.



The report now DECLARES when the judge shares a vendor with a variant it is
grading, which is the cheap half. The rest is unresolved.

A calibrated judge has been shown to agree with humans about a fixed set of
outputs. It has not been shown to be **neutral between candidates** — and
Judge's Verdict cannot show that either, because it grades a fixed RAG system
where the judge has no stake in the outcome. We rank model variants against
each other, so same-family favouritism lands directly on the axis that decides
which variant wins. It also compounds with super-consistency: a judge that both
flattens ambiguity and mildly favours its own family produces a frontier that
looks clean and decisive and is neither.

Two mitigations worth weighing, neither built:

- Prefer a judge from outside the families under test, stated and checkable.
- Run two judges from different vendors and treat disagreement between them as
  evidence the quality gap is not real — which fits this project's habit of
  reporting uncertainty rather than resolving it.

Note also that the strongest model is the wrong default judge. The paper's top
performers ran 30B–72B and a small Gemini Flash Lite beat much larger open
models; the judge runs across the whole suite on every evaluation, so a
calibrated cheap judge beats an uncalibrated frontier one. The calibration gate
is what should decide, not model size.

## Parked

Known, measured, and deliberately not yet fixed -- these want a better answer
than the obvious one.

### Measured: a better judge does not rescue the gate

Four judges over the same 199 items, both orders, ~$1.25 all in. Human baseline
kappa 0.913 +/- 0.012 (quadratic), so human-like needs kappa in 0.901-0.925.

| judge | kappa | r | z | flip rate | position excess | verdict |
|---|---|---|---|---|---|---|
| gpt-5.6-terra | 0.677 | 0.695 | -19.6 | 47.7% | +9.0% | below baseline |
| gpt-5.6-luna | 0.661 | 0.673 | -20.9 | 49.7% | +21.1% | below baseline |
| gpt-5-mini | 0.645 | 0.645 | -22.3 | 50.3% | +14.6% | below baseline |
| gpt-5.4-mini | 0.430 | 0.466 | -40.1 | 53.8% | **-30.7%** | below baseline |

Three findings.

**Model quality barely moves kappa.** gpt-5.6-terra costs ten times luna and
buys 0.016 of kappa. The gap to the human band is 0.22, so no available model
closes it and the verdict never changes.

**Price does not predict judge quality.** gpt-5.4-mini is dearer than luna and
much worse, and its position bias runs the OTHER way -- it favours the second
response by 31 points where the others favour the first. The paper's finding
that its best judges were mid-sized reproduces here on our own numbers.

**Position bias survives better models.** The best judge still flips on 47.7%
of items and carries 9 points of positional excess. It is reduced, not solved.

### Weighting interacts with the number of labels

Worth knowing before reading any weighted kappa. Quadratic weighting counts
adjacent labels as near-agreement, and how near depends on how many labels
there are: on a 3-point scale adjacent counts 0.75, on a 6-point scale 0.96.
So "quadratic" is far more generous on HelpSteer3's six-point preference scale
than on TechQA's three-point one, and the same human annotators read as
kappa 0.585 unweighted and 0.899 quadratic on identical labels. Neither is
wrong; they answer different questions, and a baseline quoted without its
weighting and its scale length says less than it appears to.

### The z-score's magnitude is not interpretable, in either direction

**Partly resolved.** The HelpSteer3 half of this was the data, not the
statistic -- that set releases only the three most-agreeing annotators, so
sigma was collapsed by construction. Label sets now declare their annotation
provenance and calibration refuses a filtered baseline. What remains open is
the too-few-items half below, and whether z should be reported at all.


Two data sets, two opposite failures of the same statistic. `sigma_human` is
the spread of three pairwise human kappas, and three numbers do not make a
scale.

**Too few items and sigma is inflated by noise.** On 50 items a pairwise kappa
has a 90% range of 0.311 against a decision band 0.089 wide — see below.

**Consistent raters and sigma collapses.** HelpSteer3's three annotators agree
with each other at kappa 0.585 +/- 0.008 unweighted (0.899 +/- 0.005
quadratic). The human-like band is then about 0.016 wide, which no judge will
land inside except by accident, and every judge outside it reads as dozens of
sigmas away. Our first pairwise calibration returned z = -44 to -54. The
DIRECTION was right — that judge really is much worse than the humans — but
z = -51 and z = -5 mean the same thing, and "human-like" was effectively
unreachable before the judge was even run.

So the verdict remains usable as a three-way direction and its magnitude does
not. Options, none chosen:

- ~~Report the verdict without the z~~ **taken** — decisions.md entry 7. The
  verdict is printed, the magnitude is recorded and shown only on request
- Widen the human-like band by a floor on sigma, which is a convention
  re-entering by the back door and would need saying so
- Bootstrap a confidence interval on each pairwise kappa and use that spread
  rather than the between-pair spread — more honest, more work, and it
  measures a different thing (estimation error, not rater disagreement)

### The relative gate may need far more labels than planned

M2 planned "~50 outputs, 3 raters". Measured against the 200 real 3-rater
items NVIDIA released, that is not enough for the gate to mean anything.

Resampling one real rater pair, the 90% range of a single pairwise kappa:

| items | 90% range | width |
|---|---|---|
| 25 | 0.236 – 0.678 | 0.442 |
| 50 | 0.298 – 0.610 | **0.311** |
| 100 | 0.346 – 0.567 | 0.221 |
| 200 | 0.379 – 0.534 | 0.155 |

Clean 1/sqrt(n): the estimate is unbiased at every size, the spread is not.
On the same data the human-like band is mu +/- sigma = 0.410 +/- 0.044, so the
band is **0.089 wide** while the measurement noise at n=50 is **0.311** --
three and a half times wider than the decision it is supposed to inform. Which
of the three verdicts you get would be close to a coin toss.

It is also circular at small n: part of the observed spread between rater pairs
IS sampling noise, which inflates sigma, which widens the band, which makes the
gate look more permissive than it is.

Extrapolating the 1/sqrt(n) fit, noise falls to the band width at roughly
**600 items x 3 raters = 1,800 judgements**. That is a different order of
effort from what M2 assumed, and it needs deciding before labelling starts
rather than after:

- Label ~600 items and keep the relative gate
- Keep ~50 and accept the degraded absolute floor as the real gate, which at
  least states plainly that it is a convention
- Something in between with the verdict reported alongside its uncertainty

Note this is about ITEM count. Rater count is a separate axis: three raters
give three pairwise kappas however many items each covers, so sigma always
rests on three numbers. More items sharpen each kappa without making sigma
less fragile.

### Execution order biases the latency axis

Variants run variant-major, so the same variant always takes the first slot of
the run and pays whatever connection and server-side ramp survives the
warm-up. On a short suite, where p95 nearest-rank is the maximum, one slow
call decides the axis.

Measured on three live runs of two configurations that are provably identical
(same model, same tokens, same cost, zero reasoning tokens at either effort):

| run | ran 1st | median | ran 2nd | median |
|---|---|---|---|---|
| 1 | luna-low | 1582 ms | luna-high | 938 ms |
| 2 | luna-low | 1299 ms | luna-high | 987 ms |
| 3 | luna-high | 962 ms | luna-low | 928 ms |

Pooled by position: first 1396 ms, second 944 ms. Reversing the variant order
flipped which point the harness called dominated. The effect follows the slot,
not the variant, and the discarded warm-up call reduced it without removing it.

Round-robin rotation would balance the bias across variants rather than
concentrate it, which is the obvious fix and not obviously the right one -- it
spreads noise instead of removing it, and says nothing about how much latency
difference is real. Directions worth weighing:

- Repetitions per (variant, task) with a per-variant median, so the axis has a
  sampling distribution behind it rather than one draw
- Randomised order with the seed recorded, unbiased in expectation and
  reproducible
- Treat position as a covariate and report it alongside the axis
- **Refuse to report a domination resting solely on latency when the sample
  cannot support it** -- the same argument as the kappa gate: an unvalidated
  instrument should decline to answer rather than answer confidently

## Deliberately out of scope

- Distributed or parallel execution — n is tens of configurations, not millions
- A web UI — the SVG and markdown report are the interface
- Training or fine-tuning anything
- A judge leaderboard, or RAG-specific benchmark tasks. That is Judge's
  Verdict's contribution; duplicating it makes us a worse version of both a
  harness and a benchmark
