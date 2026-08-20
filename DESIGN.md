# Design

## Why a frontier instead of a score

A single evaluation score answers "is this good?" It cannot answer "is this
worth it?" -- and in production the second question is the one that decides
whether a system ships.

Video compression settled this decades ago. No codec is evaluated on quality
alone; it is evaluated on a **rate-distortion curve**, quality against bitrate.
A codec is better only when its curve sits above another's across the operating
range. Where curves cross, neither is better -- they suit different operating
points, and the engineer picks based on the constraint that binds.

LLM agent evaluation is at the pre-curve stage: a scalar accuracy number, with
cost and latency mentioned separately if at all. This project moves it to the
curve.

## Dominance

A configuration is an operating point in (quality↑, cost↓, latency↓) space.
Point A **dominates** B when A is at least as good on every axis and strictly
better on at least one. A dominated configuration should never be chosen --
something else beats it outright. Removing all dominated points leaves the
Pareto frontier.

Two properties worth stating because they are easy to get wrong:

- **Equal points do not dominate each other.** Both stay. Two configurations
  landing on the same operating point is a genuine finding.
- **Dominance is defined over an arbitrary axis list.** Adding tokens or tool
  calls as a fourth axis needs no change to the algorithm.

The implementation is O(n²) and deliberately so. `n` is the number of
configurations under test -- tens, not millions. A dimension-sweep would be
faster and much harder to verify, and obvious correctness is worth more here.

## Aggregation

Per variant, across the suite:

| Axis | Aggregation | Why |
|---|---|---|
| quality | mean task score | Every task weighs equally unless the suite says otherwise |
| cost | **sum** | The real bill for one full run |
| latency | **p95** | Means hide the tail that hurts in production |

p95 is **nearest-rank**, so the number reported is always a latency that
actually occurred rather than an interpolation between two that did. The
consequence is worth stating: on a four-task suite the 95th percentile is the
maximum, and on a twenty-task suite it is the 19th value, so a lone freak-slow
task sits above the line. Each point therefore records `p95_rank` and
`latency_max_ms` alongside it. A percentile on a short suite is a weak
statistic; the fix is more tasks, not a smoother formula.

These choices are arguable, which is exactly why they are written down and
recorded per run rather than left implicit. `aggregate.AGGREGATION` names them
in every run manifest, so a stored result says how it was computed and not
merely what the number was.

## Judge calibration

Rubric-based LLM judging is the only practical scorer for open-ended output,
and it is an instrument with unknown bias until measured. `kappa.py` measures
judge-versus-human agreement corrected for chance.

The correction is the point. On a suite that is 90% pass, a judge that always
answers "pass" achieves 90% raw agreement and kappa 0.0. Raw agreement calls it
excellent; kappa calls it worthless. Kappa is right.

Below kappa 0.6 the harness refuses to report judge scores as quality. A
warning would be ignored; a refusal forces the judge prompt to be fixed.

## The CI gate

The naive gate -- "fail if quality dropped" -- misses the change that raised
quality while tripling cost, and blocks the change that traded a point of
quality for a 10x cost reduction. Both are wrong.

The gate asks instead: **is the candidate dominated by any point on the
committed baseline frontier?**

- **Dominated** → fail, naming which baseline point won and on which axes.
- **On the frontier but different** → report as a trade. Never auto-fail. A
  human decides whether that trade is wanted.

## Decisions

Judgement calls that changed behaviour someone could reasonably have
expected -- the relative kappa gate, required ordinal weighting, the
relative correlation screen -- are argued in `docs/decisions.md` rather
than left to be inferred from the code.

## Layout rationale

`src/` layout so tests import the installed package rather than accidentally
resolving against the source tree -- a packaging bug that hides until someone
else installs it.

`providers/base.py` exists so every test can run without an API key. That
boundary is for testability first, pluggability second.
