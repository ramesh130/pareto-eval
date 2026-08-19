# Roadmap

Ordered by dependency. Each milestone ends with something demonstrable --
nothing here is worth building if it cannot be shown working.

## ✅ M0 — Core (done)

- [x] `types.py` — axes, operating points, run results
- [x] `pareto.py` — dominance, frontier, `dominated_by`
- [x] `kappa.py` — Cohen's kappa with chance correction
- [x] 22 tests, all passing

## M1 — Runner (next)

Goal: `pareto-eval run suites/example` produces real operating points.

- [ ] `suite.py` — load and validate `tasks.yaml`; fail loudly on a malformed
      suite rather than silently skipping tasks
- [ ] `providers/anthropic.py` — one provider, measured properly: wall-clock
      latency per call, token counts from the response, cost from a versioned
      price table (**never hardcode prices inline** — they change, and a stale
      constant silently corrupts every historical comparison)
- [ ] `providers/base.py` — the interface a second provider would implement
- [ ] `scorers/exact_match.py` — the trivial one, first
- [ ] `runner.py` — execute variants × tasks, aggregate to `OperatingPoint`
- [ ] Aggregation decisions, made explicitly and written down:
      quality = mean task score; cost = **sum** across the suite; latency =
      **p95, not mean** (means hide exactly the tail that hurts in production)
- [ ] Persist raw `RunResult`s to `runs/{timestamp}/` — always keep the raw
      rows, since re-running costs money and re-aggregating is free

**Demo:** run the example suite across two models, print both operating points.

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
