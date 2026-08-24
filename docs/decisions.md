# Design decisions

Decisions that were argued rather than assumed, with what forced them. Each one
changed behaviour someone could otherwise have reasonably expected, so the
reasoning is recorded where it can be disagreed with later.

`DESIGN.md` says how the architecture is shaped. This says why particular
judgement calls went the way they did.

---

## 1. The kappa gate is relative to a measured human baseline, not an absolute constant

**2026-08-19.** Prompted by Han et al., *Judge's Verdict* (arXiv:2510.09738).

The original gate was Cohen's kappa >= 0.6, from Landis & Koch (1977). That is
a convention about a different domain with no connection to the task being
judged, and it answers the wrong question. What matters is not whether a judge
clears an arbitrary bar but whether it agrees with your annotators about as
well as they agree with each other.

The gate became `z = (kappa_judge - mu_human) / sigma_human` over the pairwise
human-human kappas, three-valued: below-baseline refuses, human-like reports,
super-consistent reports with a flag. The third state exists because higher
kappa is not monotonically better -- a judge agreeing with humans more than
they agree with each other may be flattening ambiguity they legitimately
disagree about, and the literature does not resolve which it is.

**Consequence:** the gate needs three raters, since sigma over the pairwise
kappas does not exist at two. Below that it falls back to the absolute 0.6
floor and is labelled degraded, because a convention clearly marked as one is
honest in a way an unmarked convention is not.

## 2. Ordinal weighting is a required argument with no default

**2026-08-20.**

`calibrate()` and `human_baseline()` refuse to run without an explicit
`weights=`. Ordinal distance is a judgement about what a rubric's labels mean,
not a technical detail, and it moves the answer materially.

The argument was made from principle and a synthetic example. The live
calibration then settled it with real numbers: the same 200 items, the same
judge labels, the same annotators gave

| weighting | judge kappa | z | verdict |
|---|---|---|---|
| unweighted | 0.391 | -0.42 | human-like |
| linear | 0.509 | +0.58 | human-like |
| quadratic | 0.617 | +1.46 | **super-consistent** |

Whether that model is reported as ordinary or flagged depends entirely on how
far apart you decide 0 and 0.5 are. A default would have made that choice
silently.

**Consequence:** `cohens_kappa()` still defaults to unweighted, which is
correct for nominal pass/fail. The demand sits at the calibration layer, where
a rubric's scale becomes an assumption rather than a fact.

## 3. The correlation screen is relative too

**2026-08-20.** Supersedes the absolute r >= 0.80 implemented the same day.

*Judge's Verdict* screens judges on Pearson r >= 0.80 -- Akoglu's "very strong"
band -- before measuring agreement. We implemented that faithfully first, and
on our own data it immediately did something indefensible:

| | mean Pearson r |
|---|---|
| judge (`gpt-5.6-luna`) vs the humans | **0.652** |
| the humans vs each other | **0.537** (0.614, 0.458, 0.537) |

The judge tracks the annotators better than they track each other, and the
screen rejected it. Every annotator would have failed their own screen.

This is decision 1's argument arriving by a second route. A borrowed constant
cannot know what agreement is achievable on your data; applied to a lower
ceiling it rejects judges that are fine by the only standard available. Keeping
the absolute screen while insisting the kappa gate be relative would have been
incoherent.

The screen now asks the same question the gate does:

    z = (r_judge - mu_r) / sigma_r      over the pairwise human correlations

and fails a judge only at `z < -1`. It is **one-sided on purpose**: a judge
correlating more than the humans is not a screening concern, and whether that
is good is precisely the question the kappa stage's super-consistent flag
exists to raise. Answering it at step one would pre-empt step two.

**Consequences:**

- Same three-rater requirement, same degraded fallback to the absolute 0.80,
  labelled as a convention when it is used.
- The screen keeps its job. It still eliminates judges that cannot track the
  humans at all, and a judge passing it has been told nothing except that it is
  worth measuring properly.
- We now deviate from the published method. That is deliberate and recorded
  here; `docs/related-work.md` carries the measurement that forced it.


## 4. Pairwise judging is a separate mode, not a variation of the absolute one

**2026-08-20.**

`llm_judge` scored one output against a rubric. It now also compares two, and
the two are deliberately separate: separate prompt template, separate label set
mode, and the mode is part of a label set's content hash.

**Why a mode rather than a flag.** Scoring a single answer against a rubric and
choosing between two answers are different skills. A judge calibrated at one
has not been shown to do the other, and a calibration that could be applied
across them would be exactly the unearned licence that `aggregate()` already
refuses for a mismatched judge model. Making the mode part of the identity
makes the confusion impossible rather than merely discouraged.

**Why bother at all.** Three reasons, in increasing order of weight:

- This harness ranks variants against each other, so a comparative judgement is
  the closer analogue of what it actually does.
- Self-preference bias only exists when a judge is choosing between candidates.
  Pairwise is where it can be detected; absolute scoring cannot exercise it.
- The human data is here. Multi-annotator preference sets run to tens of
  thousands of items where multi-annotator absolute-rating sets run to
  hundreds. `nvidia/HelpSteer3` has 38,459 items with three annotators each, on
  an ordinal scale, CC-BY-4.0.

  **Amended 2026-08-21:** that last point held up as a reason to build pairwise
  judging and did not hold up as an endorsement of HelpSteer3 as a calibration
  baseline — its released annotations are filtered for agreement. See decision
  6. Pairwise judging stands on the first two reasons; the third bought us a
  judge-comparison set and a position-bias fixture, not a baseline.

**Position bias is measured, not averaged away.** Models favour a position as
well as a response, and the annotators saw one fixed order, so agreement
measured in a single order cannot separate "the judge agrees with the humans"
from "the judge and the humans both preferred whatever came first".
`--position-bias` judges every item a second time with the responses swapped
and reports how often the verdict flips. It is reported rather than corrected:
averaging the two orders would hide the bias inside a number that looks
steadier than the judge is. Same argument as reversing variant order to test
whether a latency domination was real.

A label set therefore declares a `mirror` map -- what each label becomes when
the responses swap -- and mirroring twice must return the original, which is
what makes it a swap rather than an arbitrary relabelling.


## 5. A suite declares which calibration it will accept

**2026-08-21.**

`aggregate()` already refused a calibration whose judge model or judge prompt
differed from the rows'. Both check that the same INSTRUMENT was used. Neither
checks that the instrument was ever validated for the work in hand: a judge
calibrated to choose between code answers could license scores on a suite
grading changelog summaries for jargon, and the gate would pass.

The reason it went unchecked was structural rather than an oversight -- a run
had nothing to compare against, because a suite never said what it needed. So
suites now say it:

    judge:
      labelset: our-rubrics-v1
      weights: quadratic

**Enforced at the gate, not at load.** A suite with judge tasks and no `judge:`
block still runs and still judges, so labels can be produced and inspected
before any calibration exists. Only turning judgements into an operating point
requires the declaration, which is where licensing actually happens.

**Weights are part of it** because the weighting flips the verdict on identical
data -- measured, not assumed: the same 200 items and judge labels gave
human-like under unweighted and linear, and super-consistent under quadratic.
Omitting `weights` accepts any; `weights: none` is a positive choice of
unweighted, which is correct for nominal pass/fail.

**Consequence:** the requirement is stamped on each judged row, not only in the
manifest, so re-aggregating from disk still knows what the suite would accept.


## 6. A label set declares how its annotations were produced, and a filtered one cannot be a baseline

**2026-08-21.** Found while testing whether prompt design explained a bad
calibration. It did not; the baseline did.

Every judge measured against `nvidia/HelpSteer3` failed by twenty to fifty
standard deviations, while agreeing with an annotator about **who won** roughly
80% of the time — which is the figure the LLM-as-a-judge literature reports for
good judges. Those two facts do not fit together, and the second is what sent us
to check the humans rather than the judge.

Across 597 items all three released annotators pick the same winner on **98.8%**
of them, a human-human kappa of 0.980. The dataset card explains it:

> Every sample was independently annotated by a minimum of three annotators and
> up to five annotators... **We release only the three annotations that agree
> with one another the most to remove outliers**

Selection on the dependent variable. The annotations were collected
independently; the released three were then chosen for agreeing. For training a
reward model — what the set is for — dropping outliers is reasonable. For
measuring how much annotators disagree it is fatal, because disagreement is
exactly what was removed.

**What it did.** `sigma_human` is the spread of the pairwise human-human
kappas, so filtering collapsed it to 0.005. The human-like band was then about
0.016 wide, unreachable before any judge ran, and everything outside it read as
dozens of deviations away.

**The decision.** A label set declares `annotations: independent |
agreement-filtered | unknown`, and `pareto-eval calibrate` refuses to build a
baseline from anything but `independent`. `unknown` is the default and is not
treated as a synonym for fine — an unattributed set is one whose provenance
nobody checked, which is the state this whole episode began in.

**Consequences:**

- HelpSteer3 keeps its other uses. Comparing judges against each other and
  measuring position bias both work on filtered data, because neither needs
  sigma. Only the baseline is refused.
- Judge's Verdict is marked `independent`: pairwise kappas of 0.458, 0.606 and
  0.515 look like real annotators disagreeing.
- The z-score problem parked earlier was half data and half statistic. That
  half is closed. What remains is the small-sample half, where too few items
  inflate the same sigma with noise.
- A correction worth keeping: the earlier record blamed the z-score's
  magnitude. Had the "80% on who won" figure not contradicted the verdict, the
  fix would have been to weaken a gate that was working correctly against a
  standard built to be unreachable.


## 7. The z-score decides the verdict and is not what gets reported

**2026-08-24.**

The gate places a judge against the human baseline with
`z = (kappa_judge - mu_human) / sigma_human`, and the calibration output quoted
that z. It no longer does, by default. The verdict is printed; the number is
recorded in `calibration.json` and shown only with `--show-z`.

**Why.** Each kappa is computed over hundreds of items and is a solid
measurement. `sigma_human` is not: it is the spread of the pairwise human
kappas, three raters make three pairs, and more items never add pairs. So z is
a fragile second-order statistic sitting on a robust first-order one, and it
fails in both directions.

- Agreement-filtered annotations collapsed sigma to 0.005. Every judge read as
  twenty to fifty deviations from a band 0.016 wide, which no judge could enter.
- At around 50 items the same sigma inflates with sampling noise instead, and
  the band grows wider than the decision it is meant to inform.

In both cases the kappas were fine and the z was nonsense. Printing "z = -53.55"
invites a precision the statistic does not have, and a reader has no way to
tell that from a well-founded -53.

**What is printed instead** is the pair of numbers a reader can act on: the
judge's kappa, and the human baseline with its spread. Those are honest at any
sample size, and if the baseline is fragile it is visible in the spread rather
than hidden inside a ratio.

**Not a retreat to the absolute floor.** The relative gate stands, and z still
decides which of the three verdicts applies. Only the magnitude is suppressed.
The alternative -- disabling the baseline comparison and falling back to the
Landis & Koch 0.6 floor -- was considered and rejected: it would undo decision
1, and the two failures above were bad data and small samples, not a bad
method. On sound annotations the relative gate worked and gave a sensible
answer.

**Consequence:** `--show-z` exists for anyone who wants it, and the reasons
attached to a verdict carry no z at all, so quoting one requires deliberately
asking.


## 8. Not building on DeepEval yet — a "not now", not a "no"

**2026-08-24.** Settled after checking the integration cost, which the
positioning analysis in `docs/related-work.md` had not.

That analysis established what DeepEval lacks — no kappa, calibration,
agreement, correlation, latency or cost anywhere in 2,542 files — and concluded
we should layer our frontier, price table and gate on top of its metrics. That
conclusion was wrong, and the reason is worth recording because it inverts the
argument that produced it.

**Almost every DeepEval metric is an LLM judge.** Model references per module:
`exact_match` 0, `pattern_match` 0, `json_correctness` 7, `tool_correctness` 6,
`hallucination` 7, `g_eval` 11. Under our gate every LLM-based metric is a
deferred judge producing **no operating point** until it is calibrated against
three independent raters on our own rubrics.

So the integration delivers zero immediately usable metrics. The two needing no
model duplicate what we already have, and our `tool_call` is deterministic
where theirs is not. "Every metric becomes a judge our gate can refuse" reads
as a feature and is in fact the whole problem: the breadth is blocked behind
exactly the constraint that is already blocking us.

**What it would cost meanwhile:**

- Runtime dependencies from `pyyaml` alone to roughly 25 packages, including
  `pytest` and four pytest plugins as RUNTIME dependencies, `openai`
  hard-pinned rather than an optional extra, `grpcio`, OpenTelemetry, `posthog`
  and `pyfiglet`. CLAUDE.md states the stdlib-first constraint explicitly.
- PostHog telemetry on by default. `deepeval/telemetry/client.py` sends events
  unless `DEEPEVAL_TELEMETRY_OPT_OUT` is set — opt-out, not opt-in.
- A different architecture. They are eval-as-pytest-tests; this is a CLI
  producing artifacts a gate reads later.

**The decision.** Not now. DeepEval does not touch the binding constraint:
whether the judge is ours or G-Eval, the blocker is labels. Revisit if
calibration labels ever exist, because then the breadth is real value rather
than blocked value.

To be fair to them, DeepEval is the right answer for anyone who wants many
metrics and accepts uncalibrated judge scores — which is most people, and
precisely what this project exists to argue against. The disagreement is about
what an eval is for, not about software quality.

**Consequence:** M4 is unblocked. The gate reads our own artifacts, so it gets
written once.
