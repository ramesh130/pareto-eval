# Roadmap

Ordered by dependency. Each milestone ends with something demonstrable --
nothing here is worth building if it cannot be shown working.

## ✅ M0 — Core (done)

- [x] `types.py` — axes, operating points, run results
- [x] `pareto.py` — dominance, frontier, `dominated_by`
- [x] `kappa.py` — Cohen's kappa with chance correction
- [x] 22 tests, all passing

## M1 — Runner (all but the live provider)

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
- [ ] `providers/anthropic.py` — the only step that costs money. Token counts
      from `usage`, cost from the dated price table, SDK retries off so backoff
      sleep does not land inside the measured latency

**Demo:** `pareto-eval run suites/smoke --dry-run` works offline today. The
real frontier across two models waits on the provider.

## M2 — Scorers and calibration

- [ ] `scorers/tool_call.py` — correct tool, correct arguments
- [ ] `scorers/llm_judge.py` — rubric-driven, returns a label not a vibe
- [ ] `labels/` — hand-label ~50 outputs. Tedious, and the entire credibility
      of the judge rests on it
- [ ] `pareto-eval calibrate` — kappa of judge vs. those labels
- [ ] **Gate the judge on kappa ≥ 0.6.** Below that, refuse to report its
      scores as quality rather than printing a warning nobody reads

**Demo:** a calibration report showing kappa and where judge and human diverge.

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
- [ ] `.github/workflows/eval.yml`

**Demo:** a PR that raises quality while tripling cost, correctly flagged as a
trade rather than merged as a win.

## M5 — Write-up

- [ ] Run a real frontier across 3-4 models on a real suite
- [ ] Post: *"Rate-Distortion Curves for LLM Agents"* — the codec analogy,
      the frontier, the kappa argument, real numbers
- [ ] README updated with actual results

## Deliberately out of scope

- Distributed or parallel execution — n is tens of configurations, not millions
- A web UI — the SVG and markdown report are the interface
- Training or fine-tuning anything
- Weighted kappa — noted in `kappa.py`; only matters for ordered labels
