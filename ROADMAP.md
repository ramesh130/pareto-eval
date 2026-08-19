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

- [ ] `scorers/tool_call.py` — correct tool, correct arguments
- [ ] `scorers/llm_judge.py` — rubric-driven, returns a label not a vibe
- [ ] `labels/` — hand-label ~50 outputs **with at least 3 raters**. Tedious,
      and the entire credibility of the judge rests on it. Three is not a
      preference: `sigma_human` is the spread of the pairwise human-human
      kappas and is what the z-score divides by, so at 2 raters there is one
      pair, sigma is 0, and the statistic does not exist
- [ ] Weighted kappa in `kappa.py` — the judge scale is ordered (0, 0.5, 1.0)
      and unweighted kappa treats "off by one" as identically wrong to "off by
      two". Prerequisite for reproducing anyone's published baseline, since a
      variant mismatch would be our bug reported as a finding
- [ ] Human-human baseline and z-score classification: below-baseline /
      human-like / super-consistent
- [ ] `pareto-eval calibrate` — reports the verdict, the baseline it was
      measured against, and the rater count that produced it
- [ ] **Gate on the verdict, not on an absolute number.** Below baseline,
      refuse to report the judge's scores as quality. Super-consistent reports
      the scores with the flag attached — it is neither a pass nor a failure,
      and the harness does not decide which
- [ ] Degraded path: with fewer than 3 raters there is no baseline to measure
      against, so fall back to the absolute 0.6 floor and say plainly that it
      is a convention rather than a measurement
- [ ] Two-step filter: Pearson r >= 0.80 before kappa, so "correlation is not
      agreement" is shown with our own numbers instead of asserted in the
      README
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

## M3 — Reporting

- [ ] `report/markdown.py` — frontier table, dominated variants and what beat them
- [ ] `report/chart.py` — quality-vs-cost SVG, frontier joined, dominated points
      greyed. Inline SVG, no JS dependency
- [ ] `pareto-eval report runs/{id}`

**Demo:** the chart. This is the artifact that goes in the write-up.

## M4 — CI gate

- [ ] `baselines/` — a committed frontier to compare against
- [ ] `ci/gate.py` — fail when the candidate is dominated by a baseline point;
      exit non-zero naming **which** point beat it and on which axes
- [ ] Distinguish *dominated* (fail) from *trade-off* (report, do not fail) --
      this distinction is the whole reason the tool exists
- [ ] `.github/workflows/eval.yml` — **gate on committed run artifacts, not on
      a live eval.** Fork pull requests receive no secrets on a public repo, so
      a gate that has to call the API cannot run on the main contribution path,
      and `pull_request_target` (which would get secrets) runs untrusted code
      with them. Raw `RunResult` rows are already persisted and re-aggregating
      is free, so the gate compares a committed candidate against the committed
      baseline with no credentials, no network and a deterministic result.
      Live runs stay deliberate: `workflow_dispatch`, push to `main`, or behind
      a label — never once per push, where the spend is unbounded

**Demo:** a PR that raises quality while tripling cost, correctly flagged as a
trade rather than merged as a win.

## M5 — Write-up

- [ ] Run a real frontier across 3-4 models on a real suite
- [ ] Post: *"Rate-Distortion Curves for LLM Agents"* — the codec analogy,
      the frontier, the kappa argument, real numbers
- [ ] README updated with actual results

## Parked

Known, measured, and deliberately not yet fixed -- these want a better answer
than the obvious one.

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
